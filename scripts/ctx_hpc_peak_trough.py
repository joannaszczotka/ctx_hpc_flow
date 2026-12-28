"""Cortex-hippocampus directed weights split into their two sides: is a cortex-first weight a peak after zero or a trough before it?

From the per-block terms of scripts/all_pairs.py (stimulus-free windows) and the same terms with positive lags only
(CTXFLOW_ALLPAIRS_SIDE=pos, outputs/all_pairs_pos/): for every pair of a cortical and a hippocampal unit (unit labels of
scripts/fast_edges.py, both units >= 0.5 Hz), oriented cortex -> hippocampus,
    after  = the jitter-corrected correlogram summed over positive lags (hippocampal spikes after cortical spikes),
    before = the same over negative lags (hippocampal spikes before cortical spikes; equivalently, cortical spikes after hippocampal ones),
each normalized like Jia et al.'s weight (per trial, by the geometric mean rate and the number of lags), so that weight = after - before; per
state, at 25 and 200 ms. A cortex-first weight is peak-led when the excess after zero exceeds the deficit before it (max(after, 0) >
max(-before, 0)), trough-led otherwise; a hippocampus-first weight is peak-led from an excess before zero, trough-led from a deficit after it.
top1 marks the pairs that are top 1 % connections (scripts/fast_edges.py) in that state and timescale.
Output (git-ignored): outputs/ctx_hpc_peak_trough/<session>.parquet (one row per pair, state and timescale).
Run (process name ctxflow_peaktrough):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_peaktrough -B scripts/ctx_hpc_peak_trough.py --workers 4
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                # noqa: E402

RUN, POS, FE, OUT = (ROOT / "outputs" / x for x in ("all_pairs", "all_pairs_pos", "fast_edges", "ctx_hpc_peak_trough"))
EDGES = {25: ROOT / "outputs" / "fast_edges", 200: ROOT / "outputs" / "slow_edges"}
MIN_HZ = 0.5


def one_session(stem):
    t0 = time.time()
    try:
        z, zp = np.load(RUN / f"{stem}.npz"), np.load(POS / f"{stem}.npz")
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True); n = len(U)
        ctx, hpc = np.flatnonzero(U.division.to_numpy() == "Isocortex"), np.flatnonzero(U.division.to_numpy() == "HPF")
        if not len(ctx) or not len(hpc): return stem, "no cortex-hippocampus pairs"
        C, H = np.meshgrid(ctx, hpc, indexing="ij"); C, H = C.ravel(), H.ravel()
        lo, hi = np.minimum(C, H), np.maximum(C, H); flip = C > H                  # pair (lo, hi); flip: the hippocampal unit has the lower index
        k = lo * n - lo * (lo + 1) // 2 + (hi - lo - 1)                            # np.triu_indices(n, 1) order
        fs, spk, ntr = z["free_state"].astype(str), z["free_spk"].astype(np.float64), z["free_ntr"].astype(np.float64)
        rows = []
        for L in (25, 200):
            D = z[f"free_d{L}"][:, k].astype(np.float64); Pp = zp[f"free_d{L}"][:, k].astype(np.float64)
            E = pd.read_parquet(EDGES[L] / f"{stem}_edges.parquet", columns=["cond", "state", "leader", "follower"]) if (EDGES[L] / f"{stem}_edges.parquet").exists() else pd.DataFrame()
            for st in ("W", "N", "R"):
                sel = np.flatnonzero(fs == st)
                if sel.size < 4: continue
                nt = ntr[sel].sum(); fr = spk[sel].sum(0) / nt
                ok = (fr[C] >= MIN_HZ) & (fr[H] >= MIN_HZ)
                norm = nt * np.sqrt(fr[C] * fr[H]) * WEIGHT_WIN[L]
                d, pos = D[sel].sum(0), Pp[sel].sum(0); neg = pos - d                 # pair (lo, hi): pos = hi after lo, neg = hi before lo
                after = np.where(flip, neg, pos) / norm; before = np.where(flip, pos, neg) / norm   # oriented cortex -> hippocampus
                top = np.zeros(len(C), dtype=bool)
                if len(E):
                    e = E[(E.cond == "free") & (E.state == st)]
                    key = set(zip(np.minimum(e.leader, e.follower), np.maximum(e.leader, e.follower)))
                    top = np.array([(a, b) in key for a, b in zip(lo, hi)])
                m = ok & np.isfinite(after) & np.isfinite(before)
                rows.append(pd.DataFrame(dict(session=stem, mouse=stem.split("_")[0], state=st, L=L, ctx_region=U.region.to_numpy()[C[m]],
                                              hpc_region=U.region.to_numpy()[H[m]], after=after[m].astype(np.float32), before=before[m].astype(np.float32), top1=top[m])))
            del D, Pp
        df = pd.concat(rows, ignore_index=True); OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(ctx)} cortical x {len(hpc)} hippocampal units, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    stems = [f.stem for f in sorted(POS.glob("*.npz")) if (RUN / f.name).exists() and (FE / f"{f.stem}_units.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
