"""Example matrices for the evoked-vs-spontaneous module figures (fast timescale, 25 ms jitter; wake; three sessions).

Per session and stimulus type (click, flash, puff; never pooled): units >= MIN_HZ both on that stimulus's wake trials and
in the wake stimulus-free windows. The trials are split into two halves (alternate stored blocks); stimulus-free windows
are drawn at random, without overlap, to the same number of 1 s trials as each half. Jia et al.'s modules
(flowccg.modules.jia_clusters, k = 3) are found on half 1 of each condition; both halves are stored in that order
(driver, weak, driven; within a module by mean outgoing weight on half 1), with the module boundaries.
Writes outputs/stim_module_examples/examples.npz (git-ignored). Process name ctxflow_stimex:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=4 nice -n 19 ionice -c3 outputs/bin/ctxflow_stimex -B scripts/stim_module_examples.py
"""
import sys, time, zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg.modules import jia_clusters                                  # noqa: E402
from stim_modules import matrix, take_windows                             # noqa: E402

SESSIONS = ["ANPIX39-Roland_discoflow-day1", "ANPIX38-Marcus_discoflow-day1", "ANPIX44-Bert_discoflow-day1"]
MODS, MIN_HZ, L = ["click", "flash", "puff"], 0.5, 25
ORDER = {"driver": 0, "weak": 1, "driven": 2}
OUT = ROOT / "outputs" / "stim_module_examples"


def sort_by_modules(M, seed):
    lab, names, _, _ = jia_clusters(M, k=3, seed=seed, fast=True)
    mod = np.array([ORDER[names[l]] for l in lab]); o = np.lexsort((-M.mean(1), mod))
    return o, np.flatnonzero(np.diff(mod[o])) + 1


def main():
    res = {}
    for si, sess in enumerate(SESSIONS):
        t0 = time.time()
        z = np.load(ROOT / "outputs" / "all_pairs" / f"{sess}.npz"); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        dF, dS = z[f"free_d{L}"], z[f"stim_d{L}"]; fsp, fnt, ssp, snt = z["free_spk"], z["free_ntr"], z["stim_spk"], z["stim_ntr"]
        rng = np.random.default_rng(zlib.crc32(sess.encode()))
        fsel = np.flatnonzero(z["free_state"] == "W"); _, frf = matrix(dF, fsp, fnt, fsel, ia, ib, n)
        for m in MODS:
            ssel = np.flatnonzero((z["stim_state"] == "W") & (z["stim_stimulus"] == m)); _, fre = matrix(dS, ssp, snt, ssel, ia, ib, n)
            keep = np.flatnonzero((fre >= MIN_HZ) & (frf >= MIN_HZ)); K = np.ix_(keep, keep); iu = np.triu_indices(keep.size, 1)
            h1, h2 = ssel[1::2], ssel[0::2]; t1, t2 = int(snt[h1].sum()), int(snt[h2].sum())
            E1 = matrix(dS, ssp, snt, h1, ia, ib, n)[0][K]; E2 = matrix(dS, ssp, snt, h2, ia, ib, n)[0][K]
            w1 = take_windows(fnt, fsel, t1, rng); w2 = take_windows(fnt, np.setdiff1d(fsel, w1), t2, rng)
            S1 = matrix(dF, fsp, fnt, w1, ia, ib, n)[0][K]; S2 = matrix(dF, fsp, fnt, w2, ia, ib, n)[0][K]
            oE, bE = sort_by_modules(E1, int(rng.integers(1 << 31))); oS, bS = sort_by_modules(S1, int(rng.integers(1 << 31)))
            k = f"{si}_{m}_"
            for nm, M, o in (("E1", E1, oE), ("E2", E2, oE), ("S1", S1, oS), ("S2", S2, oS)): res[k + nm] = M[np.ix_(o, o)].astype(np.float32)
            res[k + "bE"], res[k + "bS"] = bE, bS
            res[k + "trials"] = np.array([t1, t2, int(fnt[w1].sum()), int(fnt[w2].sum())])
            res[k + "units"] = keep
            res[k + "pair_r"] = np.array([np.corrcoef(E1[iu], E2[iu])[0, 1], np.corrcoef(S1[iu], S2[iu])[0, 1]])
            print(f"{sess} {m}: {keep.size} units, trials {res[k + 'trials'].tolist()}", flush=True)
        del z, dF, dS
        print(f"{sess} done in {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "examples.npz", sessions=np.array(SESSIONS), **res)


if __name__ == "__main__":
    main()
