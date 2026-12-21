"""Jia et al. modules and reproducible fast connections on the 0-200 ms response window of wake stimulus trials.

Input: outputs/response_window/all/<session>.npz (scripts/response_window_pairs.py --all). Per session and stimulus type (click,
flash, puff; never pooled), wake trials (>= MIN_TR), units >= MIN_HZ (Hz over the 200 ms trials), sessions with >= MIN_UNITS:
  modules      flowccg.modules.jia_clusters (k = 3, fast) on the directed weight matrix of all trials (row -> column unit,
               antisymmetric), named driver / weak / driven by mean outgoing weight, as scripts/brain_modules.py;
  connections  pairs among the strongest TOP_PCT % (|weight|) in both alternate halves of the trials (alternate stored blocks)
               with the same sign, leader = the unit that fires first (sign of the all-trial weight), as scripts/fast_edges.py;
               noise control = top TOP_PCT % of both halves with opposite signs.
Outputs (git-ignored) in outputs/window200_modules/: <session>_units.parquet, <session>_edges.parquet, <session>_counts.parquet.
Process name ctxflow_w200mod:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_w200mod -B \\
        scripts/window200_modules.py --workers 8 > outputs/window200_modules/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.modules import jia_clusters                                 # noqa: E402

IN, OUT = ROOT / "outputs" / "response_window" / "all", ROOT / "outputs" / "window200_modules"
STIMS, STATE, WIN, MIN_TR, MIN_HZ, MIN_UNITS, TOP_PCT, N_BOOT = ["click", "flash", "puff"], "W", 0.2, 5, 0.5, 30, 1.0, 100


def wts(d, spk, ntr, sel, ia, ib):
    fr = spk[sel].sum(0) / (ntr[sel].sum() * WIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        return d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / 13, fr   # Jia et al.: mean over the 13 lags


def one_session(f):
    t0 = time.time(); stem = f.stem
    try:
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        sd, ss, snt, sst, ssm = z["stim_d25"], z["stim_spk"], z["stim_ntr"], z["stim_state"], z["stim_stimulus"]
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        U, E, C = [], [], []
        for stim in STIMS:
            B = np.flatnonzero((sst == STATE) & (ssm == stim))
            if snt[B].sum() < MIN_TR or B.size < 2:
                continue
            w, fr = wts(sd, ss, snt, B, ia, ib)
            keep = np.flatnonzero(fr >= MIN_HZ)
            if keep.size < MIN_UNITS:
                continue
            M = np.zeros((n, n)); M[ia, ib] = np.nan_to_num(w); M[ib, ia] = -M[ia, ib]
            MK = M[np.ix_(keep, keep)]
            lab, names, _, _ = jia_clusters(MK, k=3, n_boot=N_BOOT, seed=int(rng.integers(1 << 31)), fast=True)
            U.append(pd.DataFrame({"stimulus": stim, "unit": keep, "module": [names[l] for l in lab], "out_w": MK.mean(1)}))
            wo, _ = wts(sd, ss, snt, B[1::2], ia, ib); we, _ = wts(sd, ss, snt, B[0::2], ia, ib)
            ok = (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(wo) & np.isfinite(we) & np.isfinite(w)
            to, te = np.percentile(np.abs(wo[ok]), 100 - TOP_PCT), np.percentile(np.abs(we[ok]), 100 - TOP_PCT)
            big = ok & (np.abs(wo) >= to) & (np.abs(we) >= te)
            same = np.flatnonzero(big & (np.sign(wo) == np.sign(we))); n_opp = int((big & (np.sign(wo) != np.sign(we))).sum())
            E.append(pd.DataFrame({"stimulus": stim, "leader": np.where(w[same] >= 0, ia[same], ib[same]), "follower": np.where(w[same] >= 0, ib[same], ia[same])}))
            C.append(dict(stimulus=stim, trials=int(snt[B].sum()), n_units=int(keep.size), n_tested=int(ok.sum()), n_edges=int(same.size), n_opp=n_opp))
        if not U:
            return stem, "no stimulus type with enough trials and units"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(U, ignore_index=True).assign(session=stem).to_parquet(OUT / f"{stem}_units.parquet")
        pd.concat(E, ignore_index=True).assign(session=stem).to_parquet(OUT / f"{stem}_edges.parquet")
        pd.DataFrame(C).assign(session=stem).to_parquet(OUT / f"{stem}_counts.parquet")
        return stem, f"ok ({[c['stimulus'] for c in C]}, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in IN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only:
        files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}_units.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {stem}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
