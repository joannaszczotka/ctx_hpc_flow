"""Directed flow on stimulus trials that wake the mouse from NREM, against NREM and wake trials of the same stimulus.

Per session and stimulus type (never pooled): stimulus trials labelled "Arousal from N" (1 s after onset; from the --supp pass
of scripts/all_pairs.py, outputs/all_pairs/arousal_is_d/), NREM trials of the same stimulus that did not wake the mouse and
wake trials of the same stimulus (main pass, outputs/all_pairs/). All three are matched to the same number of trials (the
smallest of the three; whole stored blocks of consecutive trials drawn at random, total closest to it); when the NREM trials allow it, a second,
disjoint NREM set of the same size serves as the noise baseline (NREM vs NREM). Each condition keeps its own PSTH-jitter
and rate normalisation (as stored). Units >= MIN_HZ in every compared set.
Outputs per session (git-ignored, outputs/arousal_pairs/):
  <session>_paths.parquet   mean directed weight between major divisions (A -> B, positive = A leads), per condition,
                            stimulus type and timescale (25 ms and 200 ms jitter)
  <session>_sim.parquet     Spearman correlation across region pairs (regions with >= MIN_REG_UNITS units; region-pair mean
                            weights) between conditions: arousal vs NREM, arousal vs wake, NREM vs NREM, NREM vs wake
Process name ctxflow_arousalflow:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_arousalflow -B \\
        scripts/arousal_pairs.py --workers 8 > outputs/arousal_pairs/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from theta_pairs import atlas_division                                   # noqa: E402

MAIN, SUPP, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "all_pairs" / "arousal_is_d", ROOT / "outputs" / "arousal_pairs"
STIMS, LS, MIN_HZ, MIN_TR, MIN_REG_UNITS = ["click", "flash", "puff"], (25, 200), 0.5, 5, 5
DIV = ["Isocortex", "HPF", "TH", "MB", "STR", "OLF", "CTXsp", "PAL", "HY", "P", "MY", "CB"]


def pick(blocks, ntr, target, rng):
    """Random whole blocks whose trial total is closest to `target` (sorted block indices)."""
    o = rng.permutation(blocks); c = np.cumsum(ntr[o])
    j = min(int(np.searchsorted(c, target)), len(c) - 1)
    if j > 0 and abs(c[j - 1] - target) < abs(c[j] - target):
        j -= 1
    return np.sort(o[: j + 1])


def weights(d, spk, ntr, sel, ia, ib, L):
    fr = spk[sel].sum(0) / ntr[sel].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / {25: 13, 200: 100}[L]   # Jia et al.: mean over lags
    return w, fr


def one_session(stem):
    t0 = time.time()
    try:
        division = atlas_division()
        zm, zs = np.load(MAIN / f"{stem}.npz"), np.load(SUPP / f"{stem}.npz")
        reg = zm["units_region_base"].astype(str); n = len(reg); ia, ib = np.triu_indices(n, 1)
        div = np.array([division(r) for r in reg]); oi = np.array([DIV.index(d) if d in DIV else 99 for d in div])
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        ms, mst, mnt = zm["stim_state"], zm["stim_stimulus"], zm["stim_ntr"]
        ss, sst, snt = zs["stim_state"], zs["stim_stimulus"], zs["stim_ntr"]
        prow, srow = [], []
        for stim in STIMS:
            A = np.flatnonzero((ss == "Arousal from N") & (sst == stim)); Nb = np.flatnonzero((ms == "N") & (mst == stim)); Wb = np.flatnonzero((ms == "W") & (mst == stim))
            nA, nN, nW = snt[A].sum(), mnt[Nb].sum(), mnt[Wb].sum()
            k = int(min(nA, nN, nW))
            if k < MIN_TR:
                continue
            sel = {"arousal": ("s", pick(A, snt, k, rng)), "NREM": ("m", pick(Nb, mnt, k, rng)), "wake": ("m", pick(Wb, mnt, k, rng))}
            rest = np.setdiff1d(Nb, sel["NREM"][1])
            if mnt[rest].sum() >= k:
                sel["NREM2"] = ("m", pick(rest, mnt, k, rng))
            for L in LS:
                W_, FR = {}, {}
                for c, (src, b) in sel.items():
                    z = zs if src == "s" else zm
                    W_[c], FR[c] = weights(z[f"stim_d{L}"], z["stim_spk"], z["stim_ntr"], b, ia, ib, L)
                ok_u = np.all([FR[c] >= MIN_HZ for c in sel], axis=0)
                okp = ok_u[ia] & ok_u[ib] & np.all([np.isfinite(W_[c]) for c in sel], axis=0)
                # division pathways, oriented by DIV order (A earlier in DIV -> positive = A leads)
                sw = oi[ia] > oi[ib]; da = np.where(sw, div[ib], div[ia]); db = np.where(sw, div[ia], div[ib]); sg = np.where(sw, -1.0, 1.0)
                for c in sel:
                    g = pd.DataFrame({"A": da[okp], "B": db[okp], "w": (W_[c] * sg)[okp]}).groupby(["A", "B"]).w.agg(["mean", "size"]).reset_index()
                    prow.append(g[g["size"] >= 20].assign(cond=c, stimulus=stim, L=L, n_trials=int(sum((zs if sel[c][0] == "s" else zm)["stim_ntr"][sel[c][1]]))))
                # region-pair similarity between conditions
                cnt = pd.Series(reg[ok_u]).value_counts(); good = set(cnt.index[cnt >= MIN_REG_UNITS])
                fr_ = reg[ia] > reg[ib]; RA = np.where(fr_, reg[ib], reg[ia]); RB = np.where(fr_, reg[ia], reg[ib]); sgr = np.where(fr_, -1.0, 1.0)
                m_ = okp & (RA != RB) & np.isin(RA, list(good)) & np.isin(RB, list(good))
                if m_.sum() < 100:
                    continue
                key = pd.Series(np.char.add(np.char.add(RA[m_], "|"), RB[m_]))
                V = {c: pd.Series((W_[c] * sgr)[m_]).groupby(key.values).mean() for c in sel}
                for a_, b_ in [("arousal", "NREM"), ("arousal", "wake"), ("NREM2", "NREM"), ("NREM", "wake"), ("arousal", "NREM2")]:
                    if a_ in V and b_ in V:
                        srow.append(dict(stimulus=stim, L=L, a=a_, b=b_, r=stats.spearmanr(V[a_], V[b_])[0], n_region_pairs=len(V[a_]), n_trials=k))
        if not prow:
            return stem, "no stimulus type with enough arousal, NREM and wake trials"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(prow, ignore_index=True).assign(session=stem, subject=stem.split("_")[0]).to_parquet(OUT / f"{stem}_paths.parquet")
        pd.DataFrame(srow).assign(session=stem, subject=stem.split("_")[0]).to_parquet(OUT / f"{stem}_sim.parquet")
        return stem, f"ok ({n} units, {sorted(set(r.stimulus.iloc[0] for r in prow))}, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    stems = sorted(f.stem for f in SUPP.glob("*.npz") if not f.name.endswith(".tmp.npz") and (MAIN / f.name).exists())
    if a.only:
        stems = [s for s in stems if s in a.only]
    stems = [s for s in stems if not (OUT / f"{s}_paths.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(stems)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, s) for s in stems]), 1):
            s, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(stems)}] {s}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
