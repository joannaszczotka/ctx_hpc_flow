"""All pair weights placed by the two neurons' weight-derived positions (held-out): rank x rank and theta-position matrices.

Per session: positions from half A of the stimulus-free windows (outputs/sequence_raster/: NREM and wake rank percentiles, REM plane
angle oriented to half-A theta phase as in notebooks/brain_sequence.ipynb, upper half of participation); weights from half B
(the other alternate windows) for every unit pair with both units >= MIN_HZ in half B, per state (W, N, R) and timescale (200 and
50 ms jitter; 50 ms from outputs/all_pairs_j50/). Each pair enters both (i, j) with w and (j, i) with -w. Accumulated per session:
sum and count of weights in NB x NB bins of (position of row neuron, position of column neuron), for three orderings (NREM rank,
wake rank, REM theta position), and 1-D sums over the position difference (rank difference; circular angle difference).
Outputs (git-ignored): outputs/sequence_matrix/<session>.npz.
Process name ctxflow_seqmatrix:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_seqmatrix -B \\
        scripts/sequence_matrix.py --workers 8 > outputs/sequence_matrix/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, RUN50, SR, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "all_pairs_j50", "sequence_raster", "sequence_matrix"))
MIN_HZ, NB, ND = 0.5, 60, 61
PH = np.linspace(-np.pi, np.pi, 25)[:-1] + np.pi / 24


def rem_position(U, thA):
    cA = (thA * np.exp(1j * PH)).mean(1); phA, modA = np.angle(cA), np.abs(cA)
    ang, rad = U.angle_R.to_numpy(float), U.radius_R.to_numpy(float); out = np.full(len(U), np.nan)
    ok = np.isfinite(ang) & np.isfinite(phA); ref = ok & (modA > 0.1)
    if ref.sum() < 15: return out
    Rf = lambda v: np.abs(np.mean(np.exp(1j * v)))
    sg = 1 if Rf(ang[ref] - phA[ref]) >= Rf(ang[ref] + phA[ref]) else -1
    off = np.angle(np.mean(np.exp(1j * (sg * ang[ref] - phA[ref])))); keep = ok & (rad >= np.nanmedian(rad[ok]))
    out[keep] = np.angle(np.exp(1j * (sg * ang[keep] - off)))
    return out


def one_session(f):
    t0 = time.time()
    try:
        U = pd.read_parquet(SR / f"{f.stem}_units.parquet"); S = np.load(SR / f"{f.stem}.npz")
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1); st_, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        pos = {"rankN": U.pct200_N.to_numpy(float) if "pct200_N" in U else np.full(n, np.nan),
               "rankW": U.pct200_W.to_numpy(float) if "pct200_W" in U else np.full(n, np.nan),
               "theta": rem_position(U, S["theta_hist_A"]) if "angle_R" in U else np.full(n, np.nan)}
        edges = {"rankN": np.linspace(0, 1, NB + 1), "rankW": np.linspace(0, 1, NB + 1), "theta": np.linspace(-np.pi, np.pi, NB + 1)}
        z50 = np.load(RUN50 / f.name) if (RUN50 / f.name).exists() else None
        out = {}
        for st in ("W", "N", "R"):
            blk = np.flatnonzero(st_ == st)
            if len(blk) < 10: continue
            B = blk[1::2]; fr = spk[B].sum(0) / ntr[B].sum()
            for L, src in ((200, z), (50, z50)):
                if src is None: continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = src[f"free_d{L}"][B].sum(0, dtype=np.float64) / ntr[B].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
                ok = (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(w)
                for oname, p in pos.items():
                    m = ok & np.isfinite(p[ia]) & np.isfinite(p[ib])
                    if m.sum() < 100: continue
                    pa, pb, ww = p[ia[m]], p[ib[m]], w[m]
                    x = np.r_[pa, pb]; y = np.r_[pb, pa]; v = np.r_[ww, -ww]
                    H, _, _ = np.histogram2d(x, y, bins=[edges[oname], edges[oname]], weights=v)
                    C, _, _ = np.histogram2d(x, y, bins=[edges[oname], edges[oname]])
                    if oname == "theta":
                        d = np.angle(np.exp(1j * (y - x))); de = np.linspace(-np.pi, np.pi, ND + 1)
                    else:
                        d = y - x; de = np.linspace(-1, 1, ND + 1)
                    h1 = np.histogram(d, de, weights=v)[0]; c1 = np.histogram(d, de)[0]
                    key = f"{st}_{L}_{oname}"; out[key + "_sum"] = H.astype(np.float32); out[key + "_n"] = C.astype(np.int32)
                    out[key + "_dsum"] = h1.astype(np.float32); out[key + "_dn"] = c1.astype(np.int32)
        OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / f"{f.stem}.npz", **out)
        return f.stem, f"ok, {len(out) // 4} matrices ({time.time() - t0:.0f} s)"
    except Exception:
        return f.stem, "ERROR " + traceback.format_exc()[-500:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
