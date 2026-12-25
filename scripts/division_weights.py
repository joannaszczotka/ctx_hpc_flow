"""Division-pair directed weights per session, condition and state: every unit pair, no connection rule (Jia et al.'s module-level use
of the weights), for the stimulus-free windows and each stimulus type.

From the stored block terms: outputs/all_pairs/ (25 and 200 ms jitter) and outputs/all_pairs_j100/ (100 ms). Per condition (stimulus-free
windows of a state; or the 1 s after each stimulus of one type in a state) and timescale, units >= MIN_HZ in that condition, each pair's
weight (Jia et al.'s normalisation, mean over lags) from all blocks, averaged over the unit pairs of each division pair. Orientation:
divisions in DIV order, > 0 = the first-named division fires first.
Output (git-ignored): outputs/division_weights/<session>.parquet (cond, state, L, A, B, mean, n_pairs).
Process name ctxflow_divw:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_divw -B \\
        scripts/division_weights.py --workers 4 > outputs/division_weights/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                 # noqa: E402

OUT, FE = ROOT / "outputs" / "division_weights", ROOT / "outputs" / "fast_edges"
SRC = {25: "all_pairs", 100: "all_pairs_j100", 200: "all_pairs"}
DIV = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]
MIN_HZ, MIN_BLOCKS = 0.5, 2


def one_session(stem):
    t0 = time.time()
    try:
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        div = U.division.to_numpy(); n = len(U); ia, ib = np.triu_indices(n, 1)
        rank = {d: i for i, d in enumerate(DIV)}; ra = np.array([rank.get(d, -1) for d in div[ia]]); rb = np.array([rank.get(d, -1) for d in div[ib]])
        ok_div = (ra >= 0) & (rb >= 0) & (ra != rb)
        A = np.where(ra <= rb, div[ia], div[ib]); B = np.where(ra <= rb, div[ib], div[ia]); sgn = np.where(ra <= rb, 1.0, -1.0)
        rows = []
        for L, src in SRC.items():
            z = np.load(ROOT / "outputs" / src / f"{stem}.npz")
            sets = [("free", st, np.flatnonzero(z["free_state"].astype(str) == st), "free") for st in ("W", "N", "R")]
            if "stim_state" in z.files and len(z["stim_state"]):
                for m in ("flash", "click", "puff"):
                    for st in ("W", "N", "R"):
                        sets.append((m, st, np.flatnonzero((z["stim_state"].astype(str) == st) & (z["stim_stimulus"].astype(str) == m)), "stim"))
            arr = {part: (z[f"{part}_d{L}"], z[f"{part}_spk"], z[f"{part}_ntr"]) for part in {x[3] for x in sets}}   # each array read once
            for cond, st, sel, part in sets:
                if sel.size < MIN_BLOCKS:
                    continue
                d, spk, ntr = arr[part]
                fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
                ok = ok_div & (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(w)
                g = pd.DataFrame(dict(A=A[ok], B=B[ok], w=w[ok] * sgn[ok])).groupby(["A", "B"]).w.agg(["mean", "size"]).reset_index()
                rows.append(g.rename(columns={"size": "n_pairs"}).assign(cond=cond, state=st, L=L, n_blocks=int(sel.size)))
        OUT.mkdir(parents=True, exist_ok=True); df = pd.concat(rows, ignore_index=True).assign(session=stem, mouse=stem.split("_")[0])
        tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(df)} rows, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.name.replace("_units.parquet", "") for f in sorted(FE.glob("*_units.parquet")) if a.only in f.name]
    stems = [x for x in stems if all((ROOT / "outputs" / s / f"{x}.npz").exists() for s in set(SRC.values())) and not (OUT / f"{x}.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
