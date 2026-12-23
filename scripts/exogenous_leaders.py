"""Do the cells that lead endogenous events also lead the response to a stimulus?

For the held-out units of every population and fold of `scripts/detect_endogenous_events.py` (the units whose endogenous latency
`scripts/endogenous_origin.py` and `scripts/leader_cells.py` give), the latency of each unit's response to a stimulus: the centre
of mass of its firing above its own pre-stimulus baseline (BASE_MS) within COM_MS of onset, the same measure as for the
endogenous events. Click, flash and puff separately (never pooled); trials of W and R. Split-half reliability of the evoked
order (trials split into random halves N_SPLIT times, Spearman over units with >= MIN_SPK window spikes in both halves) gives the
ceiling against which the endogenous-exogenous agreement is read.
Output (git-ignored): outputs/exogenous_leaders/<session>.parquet, rows of kind "unit" and "split".
Process name ctxflow_exolead:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_exolead -B \\
        scripts/exogenous_leaders.py --workers 6 > outputs/exogenous_leaders/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from endogenous_origin import counts, com                                 # noqa: E402

RUN, EV = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "endogenous_events"
OUT = ROOT / "outputs" / "exogenous_leaders"
BIN_MS, PRE_MS, POST_MS = 5, 500, 200                                     # the grid of endogenous_origin.counts
BASE_MS, COM_MS = (-400, -200), (0, 150)
N_SPLIT, MIN_SPK, MIN_UNITS, MIN_TR = 20, 10, 5, 10
STIMS, SMAP = ("click", "flash", "puff"), {"W": "W", "R": "R"}


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        UT = pd.read_parquet(EV / f"{stem}_units.parquet")
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        ti = D.trial_info(s, e)
        nb = (PRE_MS + POST_MS) // BIN_MS; t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1]); wsel = (t_ms >= COM_MS[0]) & (t_ms < COM_MS[1])
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        for (rg, pr, fold), ut in UT.groupby(["region", "probe", "fold"]):
            held = ut[ut.role == "held"].unit.astype(int).to_numpy()
            pop = dict(session=stem, subject=s, region=rg, probe=pr, fold=int(fold))
            for stim in STIMS:
                for cond, lab in SMAP.items():
                    T = np.sort(ti[(ti.stimulus == stim) & (ti.state == lab)].ephys_time.to_numpy(float))
                    if len(T) < MIN_TR:
                        continue
                    M = {u: counts(train[u], T, nb) for u in held}
                    for u in held:
                        pf = M[u].sum(0)
                        rows.append(dict(pop, kind_row="unit", stimulus=stim, cond=cond, unit=int(u), n_trials=len(T),
                                         lat=com(pf, t_ms, bsel, wsel), n_spk=int(pf[wsel].sum()),
                                         resp=float((pf[wsel].mean() - pf[bsel].mean()) / max(np.sqrt(pf[bsel].mean()), 1e-6))))
                    if len(T) < 2 * MIN_TR:
                        continue
                    rhos = []
                    for _ in range(N_SPLIT):
                        o = rng.permutation(len(T)); h1, h2 = o[: len(T) // 2], o[len(T) // 2:]
                        l1, l2 = [], []
                        for u in held:
                            p1, p2 = M[u][h1].sum(0), M[u][h2].sum(0)
                            if p1[wsel].sum() < MIN_SPK or p2[wsel].sum() < MIN_SPK:
                                continue
                            a_, b_ = com(p1, t_ms, bsel, wsel), com(p2, t_ms, bsel, wsel)
                            if np.isfinite(a_) and np.isfinite(b_):
                                l1.append(a_); l2.append(b_)
                        if len(l1) >= MIN_UNITS:
                            rhos.append(spearmanr(l1, l2)[0])
                    if rhos:
                        rows.append(dict(pop, kind_row="split", stimulus=stim, cond=cond, n_trials=len(T), rho=float(np.nanmean(rhos))))
        if not rows:
            return stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({R[['region', 'probe', 'fold']].drop_duplicates().shape[0]} population-folds, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if (EV / f"{f.stem}_units.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
