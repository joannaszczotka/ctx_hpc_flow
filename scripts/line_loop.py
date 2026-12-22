"""Line and loop scored fairly: share of reproducible directed-weight structure explained by the NREM ranking and by the REM theta loop.

Per session, positions from half A of the stimulus-free windows (outputs/sequence_raster/): NREM rank percentile s (the line) and REM
plane angle theta oriented to half-A theta phase, upper half of participation (the loop; as in notebooks/brain_sequence.ipynb).
Predictors for a pair (i, j), > 0 = i fires first: line G = s_i - s_j; loop P = sin(theta_j - theta_i).
Test weights from data independent of the positions: NREM and REM half B (alternate windows; split again into alternate quarters),
wake all windows (split into alternate halves); wake and NREM windows drawn at random to REM's half-B trial count. Share explained by a
predictor p = (<p, a><p, b> / <p, p>) / <a, b> over pairs, a and b = the two independent test halves (the projection's reproducible
covariance over the weights' reproducible covariance). Pair subsets: all; both units broad-spiking (waveform, outputs/cell_types/);
far = different probes or > 1 mm apart; broad and far. Also mean weight against the theta-position difference (24 bins) and the rank
difference (24 bins) per subset. 200 and 50 ms jitter (50 ms from outputs/all_pairs_j50/).
Outputs (git-ignored) in outputs/line_loop/: <session>_shares.parquet, <session>_profiles.parquet.
Process name ctxflow_lineloop:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_lineloop -B \\
        scripts/line_loop.py --workers 8 > outputs/line_loop/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, RUN50, SR, CT, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "all_pairs_j50", "sequence_raster", "cell_types", "line_loop"))
MIN_HZ, FAR_UM, NBIN = 0.5, 1000, 24


def weights(d, spk, ntr, sel, fr, ia, ib, L):
    with np.errstate(divide="ignore", invalid="ignore"):
        return d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]


def share(p, a, b):
    ab = a @ b
    return float(((p @ a) * (p @ b) / max(p @ p, 1e-300)) / ab) if ab > 0 else np.nan, float(ab / len(a))


def one_session(f):
    t0 = time.time()
    try:
        import sequence_matrix as SM
        U = pd.read_parquet(SR / f"{f.stem}_units.parquet"); S = np.load(SR / f"{f.stem}.npz")
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1); st_, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        if not all((st_ == s).any() for s in "WNR") or "pct200_N" not in U or "angle_R" not in U: return f.stem, "missing a state or positions"
        s_ = U.pct200_N.to_numpy(float); th = SM.rem_position(U, S["theta_hist_A"])
        ctf = CT / f"{f.stem}_units.parquet"
        broad = np.zeros(n, bool)
        if ctf.exists():
            c = pd.read_parquet(ctf).set_index("unit").type; broad[c.index[c == "broad"].to_numpy()] = True
        probe, depth = z["units_probe"].astype(str), z["units_depth"].astype(float)
        far = (probe[ia] != probe[ib]) | (np.abs(depth[ia] - depth[ib]) > FAR_UM); bb = broad[ia] & broad[ib]
        subsets = {"all": np.ones(len(ia), bool), "broad": bb, "far": far, "broad & far": bb & far}
        G = s_[ia] - s_[ib]; P = np.sin(th[ib] - th[ia])
        rng = np.random.default_rng(zlib.crc32(f.stem.encode()))
        blkR = np.flatnonzero(st_ == "R"); nR = int(ntr[blkR[1::2]].sum())
        def pick(sel):
            o = rng.permutation(sel); return np.sort(o[: int(np.searchsorted(np.cumsum(ntr[o]), nR)) + 1])
        halves = {}
        for s in "WNR":
            blk = np.flatnonzero(st_ == s)
            pool = blk[1::2] if s in "NR" else blk
            if s != "R": pool = pick(pool)
            halves[s] = (pool[0::2], pool[1::2], pool)
        z50 = np.load(RUN50 / f.name) if (RUN50 / f.name).exists() else None
        rows, prof = [], []
        for L, src in ((200, z), (50, z50)):
            if src is None: continue
            d = src[f"free_d{L}"]
            for s in "WNR":
                A, B, pool = halves[s]; fr = spk[pool].sum(0) / ntr[pool].sum()
                a, b = weights(d, spk, ntr, A, fr, ia, ib, L), weights(d, spk, ntr, B, fr, ia, ib, L); w = weights(d, spk, ntr, pool, fr, ia, ib, L)
                ok = (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(a) & np.isfinite(b)
                for sub, m0 in subsets.items():
                    for name, p in (("line", G), ("loop", P)):
                        m = ok & m0 & np.isfinite(p)
                        if m.sum() < 200: continue
                        e, cov = share(p[m], a[m], b[m])
                        rows.append(dict(session=f.stem, L=L, state=s, subset=sub, predictor=name, pairs=int(m.sum()), share=e, cov_total=cov,
                                         r_halves=float(np.corrcoef(a[m], b[m])[0, 1])))
                    for name, x, edges in (("theta", np.angle(np.exp(1j * (th[ib] - th[ia]))), np.linspace(-np.pi, np.pi, NBIN + 1)),
                                           ("rank", s_[ib] - s_[ia], np.linspace(-1, 1, NBIN + 1))):
                        m = ok & m0 & np.isfinite(x)
                        if m.sum() < 200: continue
                        hs = np.histogram(x[m], edges, weights=w[m])[0]; hc = np.histogram(x[m], edges)[0]
                        prof += [dict(session=f.stem, L=L, state=s, subset=sub, axis=name, bin=k, sum=float(hs[k]), n=int(hc[k])) for k in range(NBIN)]
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(OUT / f"{f.stem}_shares.parquet"); pd.DataFrame(prof).to_parquet(OUT / f"{f.stem}_profiles.parquet")
        return f.stem, f"ok, {len(rows)} rows ({time.time() - t0:.0f} s)"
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
