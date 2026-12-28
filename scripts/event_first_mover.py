"""Which region moves first, event by event? Single-event onsets of every region around persistent endogenous events.

For every session with event connections (outputs/persistent_events/<session>_trials.parquet: endogenous events and as many matched random
moments per state), every region with >= MIN_UNITS units (unit labels of scripts/fast_edges.py; at most MAX_UNITS drawn at random, seed per
session, so that regions are compared on similar unit counts) gets a single-trial population rate (spikes per unit, BIN_MS bins, Gaussian
smoothing SMOOTH_MS) from PRE_S before to POST_S after every onset, z-scored against the same region's smoothed rate at the state's matched
moments (mean and SD over their bins from -1000 to -200 ms). Onset of a region in one trial: the first time in [ONSET_LO, ONSET_HI] ms at which
z exceeds Z_ON for >= SUSTAIN_MS; it takes part when z exceeds Z_PART somewhere in [ONSET_LO, 400] ms. Cortex as a whole (its units pooled, the
same subsampling) is the reference for each trial.
Output (git-ignored): outputs/event_first_mover/<session>.parquet: one row per trial and region (state, cond, trial, region, division,
n_units, onset_ms, takes_part), with the pooled-cortex row as region "cortex".
Run (process name ctxflow_firstmover):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_firstmover -B scripts/event_first_mover.py --workers 6
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "event_first_mover"))
BIN_MS, SMOOTH_MS, PRE_S, POST_S = 5, 20, 1.0, 0.6
MIN_UNITS, MAX_UNITS = 5, 10
ONSET_LO, ONSET_HI, Z_ON, SUSTAIN_MS, Z_PART = -400, 200, 2.0, 30, 3.0
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB", "SCig": "SCm", "SCiw": "SCm", "SCdg": "SCm", "SCdw": "SCm", "SCzo": "SCs", "SCsg": "SCs", "SCop": "SCs"}
BG = {"CP", "GPe", "SNr", "SNc"}


def onset_of(z, t):
    """First sustained crossing of Z_ON in [ONSET_LO, ONSET_HI]; participation: z > Z_PART in [ONSET_LO, 400]."""
    win, part = (t >= ONSET_LO) & (t <= ONSET_HI), (t >= ONSET_LO) & (t <= 400)
    k = int(SUSTAIN_MS / BIN_MS); above = z > Z_ON
    run = np.convolve(above.astype(int), np.ones(k, int), "full")[k - 1:]      # run[i] = number of supra-threshold bins in [i, i + k)
    idx = np.flatnonzero(win & (run >= k))
    return (t[idx[0]] if len(idx) else np.nan), bool((z[part] > Z_PART).any())


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        tr = pd.read_parquet(PE / f"{stem}_trials.parquet"); U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [np.sort(np.asarray(SP[probes[u]][int(cids[u])], float)) for u in range(len(probes))]
        reg = U.region.astype(str).replace(ALIAS).to_numpy(); div = U.division.astype(str).to_numpy(); div = np.where(np.isin(reg, list(BG)), "BG", div)
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        groups = {}
        for r in np.unique(reg):
            m = np.flatnonzero(reg == r)
            if len(m) >= MIN_UNITS: groups[r] = (rng.choice(m, min(MAX_UNITS, len(m)), replace=False), div[m[0]])
        cx = np.flatnonzero(div == "Isocortex")
        if len(cx) >= MIN_UNITS: groups["cortex"] = (rng.choice(cx, min(MAX_UNITS, len(cx)), replace=False), "cortex")
        edges = np.arange(-PRE_S, POST_S + 1e-9, BIN_MS / 1000); t = (edges[:-1] + BIN_MS / 2000) * 1000; nb = len(t)
        sig = SMOOTH_MS / BIN_MS; base = (t >= -1000) & (t < -200); rows = []
        for st in ("W", "N", "R"):
            g = tr[tr.state == st]
            if g.empty: continue
            R = {}
            for cond in ("events", "events_ctrl"):
                on = np.sort(g[g.cond == cond].onset.to_numpy()); R[cond] = on
            for name, (units, dv) in groups.items():
                X = {}
                for cond, on in R.items():
                    C = np.zeros((len(on), nb))
                    for u in units:
                        spk = trains[u]; lo, hi = np.searchsorted(spk, on - PRE_S), np.searchsorted(spk, on + POST_S)
                        for i, (a, b, o) in enumerate(zip(lo, hi, on)):
                            if b > a: C[i] += np.histogram(spk[a:b] - o, edges)[0]
                    X[cond] = gaussian_filter1d(C / len(units) / (BIN_MS / 1000), sig, axis=1)
                mu, sd = X["events_ctrl"][:, base].mean(), X["events_ctrl"][:, base].std() + 1e-9
                for cond in ("events", "events_ctrl"):
                    Z = (X[cond] - mu) / sd
                    for i in range(Z.shape[0]):
                        on_ms, part = onset_of(Z[i], t)
                        rows.append((st, cond, i, name, dv, len(units), on_ms, part))
        df = pd.DataFrame(rows, columns=["state", "cond", "trial", "region", "division", "n_units", "onset_ms", "takes_part"]).assign(session=stem, mouse=s)
        OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(groups)} regions, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    stems = [f.stem.replace("_trials", "") for f in sorted(PE.glob("*_trials.parquet"))]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists() and (RUN / f"{x}.npz").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
