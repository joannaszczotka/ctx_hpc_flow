"""Brain-wide firing around persistent endogenous events: when does each region's population rate rise, relative to onset?

For every session with event connections (outputs/persistent_events/<session>_trials.parquet: the onsets that entered
scripts/persistent_event_edges.py, endogenous events and as many matched random moments per state), the units of each region (unit labels of
scripts/fast_edges.py; the histology spellings of the subiculum and the collicular layers merged as in the atlas) are binned in BIN_MS bins
from PRE_S before to POST_S after every onset; per session, region, state and condition, the mean rate per unit (Hz) over onsets.
Output (git-ignored): outputs/event_onset_latency/psth.parquet (session, mouse, region, division, state, cond, n_units, n_onsets, rate per bin).
--stim: the same around every stimulus without a stimulus-locked arousal (trial table; condition = stimulus type), into
outputs/event_onset_latency/stim/ and psth_stim.parquet.
Run (process name ctxflow_evlat):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_evlat -B scripts/event_onset_latency.py --workers 6
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "event_onset_latency"))
BIN_MS, PRE_S, POST_S = 10, 1.0, 0.6
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB", "SCig": "SCm", "SCiw": "SCm", "SCdg": "SCm", "SCdw": "SCm", "SCzo": "SCs", "SCsg": "SCs", "SCop": "SCs"}


def one_session(stem, stim=False):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        from flowccg import data as D
        if stim:
            ti = D.trial_info(s, e); ti = ti[(ti.arousal == 0) & ti.state.isin(["W", "N", "R"]) & ti.stimulus.isin(["click", "flash", "puff"])]
            tr = pd.DataFrame(dict(state=ti.state.to_numpy(), cond=ti.stimulus.to_numpy(), onset=ti.ephys_time.to_numpy()))
        else:
            tr = pd.read_parquet(PE / f"{stem}_trials.parquet")
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [np.sort(np.asarray(SP[probes[u]][int(cids[u])], float)) for u in range(len(probes))]
        reg = U.region.astype(str).replace(ALIAS).to_numpy(); div = U.division.astype(str).to_numpy()
        edges = np.arange(-PRE_S, POST_S + 1e-9, BIN_MS / 1000); nb = len(edges) - 1; rows = []
        for (st, cond), g in tr.groupby(["state", "cond"]):
            on = np.sort(g.onset.to_numpy()); C = np.zeros((len(trains), nb))
            for u, spk in enumerate(trains):
                lo, hi = np.searchsorted(spk, on - PRE_S), np.searchsorted(spk, on + POST_S)
                if (hi > lo).any():
                    rel = np.concatenate([spk[a:b] - o for a, b, o in zip(lo, hi, on) if b > a]); C[u] = np.histogram(rel, edges)[0]
            for r in np.unique(reg):
                m = reg == r
                rows.append(dict(session=stem, mouse=s, region=r, division=div[m][0], state=st, cond=cond, n_units=int(m.sum()), n_onsets=len(on),
                                 rate=(C[m].sum(0) / (m.sum() * len(on) * BIN_MS / 1000)).astype(np.float32)))
        df = pd.DataFrame(rows); od = OUT / "stim" if stim else OUT; od.mkdir(parents=True, exist_ok=True)
        tmp = od / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(od / f"{stem}.parquet")
        return stem, f"ok ({len(trains)} units, {df.region.nunique()} regions, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--stim", action="store_true"); a = ap.parse_args()
    stems = [f.stem.replace("_trials", "") for f in sorted(PE.glob("*_trials.parquet"))]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists() and (RUN / f"{x}.npz").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x, a.stim): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)
    od = OUT / "stim" if a.stim else OUT; parts = [pd.read_parquet(f) for f in sorted(od.glob("ANPIX*.parquet"))]
    if parts: pd.concat(parts, ignore_index=True).to_parquet(OUT / ("psth_stim.parquet" if a.stim else "psth.parquet"), index=False)


if __name__ == "__main__":
    main()
