"""Jia et al.'s modules on stimulus trials, per modality, compared with spontaneous activity (fast timescale, 25 ms jitter).

Per session, state (W, N) and stimulus type (click, flash, puff; never pooled), units >= MIN_HZ both on that stimulus's trials
and in the state's stimulus-free windows. Directed weight matrices (row unit -> column unit) from the stored terms of
scripts/all_pairs.py. Outputs:
  full clustering   flowccg.modules.jia_clusters (k = 3, fast) on the matrix from all trials of the condition -> module of
                    every unit (driver / weak / driven) and its mean outgoing weight; used to order units in figures;
  cross-validation  modules from the odd trial blocks; their separation (mean outgoing weight of driver units minus driven
                    units) measured on the even trial blocks (evoked, held out) and on stimulus-free windows of the same
                    state with the same number of 1 s trials (spontaneous, matched); and, as spontaneous activity's own
                    baseline, modules from one random half of the matched spontaneous windows tested on the other half.
Outputs (git-ignored) in outputs/stim_modules/: <session>.parquet (units x condition) and <session>_cv.parquet.
Process name ctxflow_stimmod:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_stimmod -B \\
        scripts/stim_modules.py --workers 10 > outputs/stim_modules/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.modules import jia_clusters                                  # noqa: E402
from flowccg.jitter_ccg import WEIGHT_WIN                                 # noqa: E402

RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "stim_modules"
STATES, MODS, L, MIN_HZ, MIN_UNITS, MIN_BLOCKS = ["W", "N"], ["click", "flash", "puff"], 25, 0.5, 30, 8


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def matrix(d, spk, ntr, sel, ia, ib, n):
    fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]   # Jia et al.: mean over lags
    M = np.zeros((n, n)); M[ia, ib] = np.nan_to_num(w); M[ib, ia] = -M[ia, ib]
    return M, fr


def separation(M, labels, names):
    out = {nm: M[labels == lab].mean() if (labels == lab).any() else np.nan for lab, nm in names.items()}
    return out.get("driver", np.nan) - out.get("driven", np.nan)


def take_windows(ntr, sel, target, rng):
    o = rng.permutation(sel); c = np.cumsum(ntr[o])
    return np.sort(o[: int(np.searchsorted(c, target)) + 1])


def one_session(f):
    t0 = time.time(); stem = f.stem
    try:
        z = np.load(f)
        if "stim_state" not in z.files or not len(z["stim_state"]): return stem, "no stimulus trials"
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        dF, dS = z[f"free_d{L}"], z[f"stim_d{L}"]
        units, cv = [], []
        for st in STATES:
            fsel = np.flatnonzero(z["free_state"] == st)
            if fsel.size < 8: continue
            for m in MODS:
                ssel = np.flatnonzero((z["stim_state"] == st) & (z["stim_stimulus"] == m))
                if ssel.size < MIN_BLOCKS: continue
                Me, fre = matrix(dS, z["stim_spk"], z["stim_ntr"], ssel, ia, ib, n)
                Mf, frf = matrix(dF, z["free_spk"], z["free_ntr"], fsel, ia, ib, n)
                keep = np.flatnonzero((fre >= MIN_HZ) & (frf >= MIN_HZ))
                if keep.size < MIN_UNITS: continue
                K = np.ix_(keep, keep)
                lab, names, _, _ = jia_clusters(Me[K], k=3, seed=int(rng.integers(1 << 31)), fast=True)
                outw = Me[K].mean(1)
                units.append(pd.DataFrame({"state": st, "cond": m, "unit": keep, "module": [names[l] for l in lab], "out_w": outw,
                                           "out_w_spont": Mf[K].mean(1)}))
                # cross-validated separation
                odd, even = ssel[1::2], ssel[0::2]
                Mo, _ = matrix(dS, z["stim_spk"], z["stim_ntr"], odd, ia, ib, n); Mv, _ = matrix(dS, z["stim_spk"], z["stim_ntr"], even, ia, ib, n)
                lo, no, _, _ = jia_clusters(Mo[K], k=3, seed=int(rng.integers(1 << 31)), fast=True)
                target = int(z["stim_ntr"][even].sum())
                row = dict(state=st, cond=m, n_units=int(keep.size), trials_even=target,
                           sep_evoked_heldout=separation(Mv[K], lo, no))
                seps_sp, seps_base = [], []
                for _ in range(3):
                    wsel = take_windows(z["free_ntr"], fsel, target, rng)
                    Ms, _ = matrix(dF, z["free_spk"], z["free_ntr"], wsel, ia, ib, n)
                    seps_sp.append(separation(Ms[K], lo, no))
                    w2 = take_windows(z["free_ntr"], np.setdiff1d(fsel, wsel), target, rng) if np.setdiff1d(fsel, wsel).size >= 4 else None
                    if w2 is not None:
                        Ms2, _ = matrix(dF, z["free_spk"], z["free_ntr"], w2, ia, ib, n)
                        lb, nb_, _, _ = jia_clusters(Ms2[K], k=3, seed=int(rng.integers(1 << 31)), fast=True)
                        seps_base.append(separation(Ms[K], lb, nb_))
                row.update(sep_spont_matched=float(np.nanmean(seps_sp)), sep_spont_own=float(np.nanmean(seps_base)) if seps_base else np.nan)
                cv.append(row)
        if not units: return stem, "no condition with enough trials and units"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(units, ignore_index=True).assign(session=stem).to_parquet(OUT / f"{stem}.parquet")
        pd.DataFrame(cv).assign(session=stem).to_parquet(OUT / f"{stem}_cv.parquet")
        return stem, f"ok ({len(cv)} conditions, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only: files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}_cv.parquet").exists()]
    log(f"{len(files)} sessions to do")
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); log(f"[{k}/{len(files)}] {stem}: {status[:200]}")
    log("done")


if __name__ == "__main__":
    main()
