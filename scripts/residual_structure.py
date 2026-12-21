"""How much of the reproducible directed-weight structure the population sequence explains, and what is left.

Per session, state (N, R) and timescale (200 and 50 ms jitter), stimulus-free windows split into alternate halves A and B (as in
scripts/sequence_raster.py); units >= MIN_HZ in both halves. Pair weights W_A, W_B (Jia et al.'s normalisation, mean over lags).
Predictions of every pair's weight from single-unit timing only (scripts/sequence_raster.py outputs, both halves averaged):
  NREM  UP-locked profiles r_i(t) (-150..+400 ms, 5 ms bins) minus their L-ms running mean (the jitter correction), cross-correlated;
        predicted weight = mean over lags (0, W] minus mean over [-W, 0) of sum_t r_i(t) r_j(t + lag), divided by sqrt(rate_i rate_j);
  REM   theta tuning: |c_i| |c_j| sin(arg c_j - arg c_i), c = first circular moment of the unit's theta-phase histogram.
  low-rank (benchmark, internal): the k strongest planes (k = 1, 3) of a third fold's weight matrix (eigenvectors of iW).
Windows are dealt to three folds; the low-rank prediction comes from one fold and the residuals (each fold's weights minus the
scaled prediction) are compared between the other two, rotated over the three folds and averaged; the timing prediction is removed
the same way. Per pair class (all; same probe < 0.4 mm; same probe >= 0.4 mm; different probes): reproducible covariance of the
weights between two folds, of the residuals, share explained = 1 - cov(res, res) / cov(W, W), and fold-to-fold correlations. Region-pair means of weights and of residuals (timing prediction removed, per half;
three planes from fold 0 removed, residuals in folds 1 and 2) are stored for the cross-mouse test of region-specific structure.
Outputs (git-ignored) in outputs/residual_structure/: <session>_summary.parquet, <session>_regpairs.parquet.
Process name ctxflow_residual:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_residual -B \\
        scripts/residual_structure.py --workers 8 > outputs/residual_structure/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, RUN50, SR, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "all_pairs_j50", "sequence_raster", "residual_structure"))
MIN_HZ, MIN_ONSETS, BIN_MS, NEAR_UM = 0.5, 200, 5, 400


def half_weights(d, spk, ntr, sel, ia, ib, n, L):
    fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
    return w, fr


def up_prediction(R, L):
    """R: (units, T) UP-locked rates. Predicted directed weight for every (i, j), i leading j when > 0."""
    nb = max(int(round(L / BIN_MS)), 1); k = np.ones(nb) / nb
    pad = np.pad(R, ((0, 0), (nb, nb)), mode="edge")
    sm = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, pad)[:, nb:-nb]
    Rt = R - sm; T = R.shape[1]; K = max(int(round(WEIGHT_WIN[L] / BIN_MS)), 1); P = np.zeros((len(R), len(R)))
    for tau in range(1, K + 1):
        C = Rt[:, :T - tau] @ Rt[:, tau:].T; P += C - C.T
    rate = np.maximum(R.mean(1), 1e-6)
    return P / K / np.sqrt(np.outer(rate, rate))


def theta_prediction(H):
    PH = np.linspace(-np.pi, np.pi, H.shape[1] + 1)[:-1] + np.pi / H.shape[1]
    c = (H * np.exp(1j * PH)).mean(1); a, ph = np.abs(c), np.angle(c)
    return np.outer(a, a) * np.sin(ph[None, :] - ph[:, None])


def lowrank(M, k):
    lam, V = np.linalg.eigh(1j * M); o = np.argsort(lam)[::-1][:k]
    return sum(2 * lam[i] * np.imag(np.outer(V[:, i], V[:, i].conj())) for i in o)


def one_session(f):
    t0 = time.time()
    try:
        import region_pairs as RPm
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        st_, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        U = pd.read_parquet(SR / f"{f.stem}_units.parquet"); S = np.load(SR / f"{f.stem}.npz")
        probe, depth = z["units_probe"].astype(str), z["units_depth"].astype(float)
        reg, hist = z["units_region_base"].astype(str), z["units_histology"].astype(str)
        div = np.array([RPm.division(r) for r in reg])
        reg = np.array([(RPm.subfield(h) or "HPF, other") if d == "HPF" else r for r, h, d in zip(reg, hist, div)])
        cls = np.where(probe[ia] != probe[ib], "different probes", np.where(np.abs(depth[ia] - depth[ib]) < NEAR_UM, "same probe < 0.4 mm", "same probe >= 0.4 mm"))
        z50 = np.load(RUN50 / f.name) if (RUN50 / f.name).exists() else None
        rows, regrows = [], []
        for st in ("N", "R"):
            blk = np.flatnonzero(st_ == st)
            if len(blk) < 10: continue
            A, B = blk[0::2], blk[1::2]
            if st == "N":
                if "up_onsets" not in U or U.up_onsets.fillna(0).iloc[0] < MIN_ONSETS: continue
                Rr = np.nanmean(np.stack([S["up_peth"], S["up_peth_A"]]), 0); have = np.isfinite(Rr).all(1) & (Rr.mean(1) > 0)
            else:
                Hh = np.nanmean(np.stack([S["theta_hist"], S["theta_hist_A"]]), 0); have = np.isfinite(Hh).all(1)
            for L, src in ((200, z), (50, z50)):
                if src is None: continue
                d = src[f"free_d{L}"]
                wA, fA = half_weights(d, spk, ntr, A, ia, ib, n, L); wB, fB = half_weights(d, spk, ntr, B, ia, ib, n, L)
                uok = (np.minimum(fA, fB) >= MIN_HZ) & have
                if uok.sum() < 20: continue
                pok = uok[ia] & uok[ib] & np.isfinite(wA) & np.isfinite(wB)
                idx = np.flatnonzero(uok); pos = -np.ones(n, int); pos[idx] = np.arange(len(idx)); ii, jj = pos[ia[pok]], pos[ib[pok]]
                Pfull = up_prediction(Rr[idx], L) if st == "N" else theta_prediction(Hh[idx])
                pseq = Pfull[ii, jj]
                # three folds (alternate windows): structure predicted from one fold, residuals compared between the other two
                folds = [blk[i::3] for i in range(3)]; Wf = []
                for fsel in folds:
                    w_, f_ = half_weights(d, spk, ntr, fsel, ia, ib, n, L); w_ = np.nan_to_num(w_[pok]); Wf.append(w_)
                c = cls[pok]
                def mat(v):
                    M = np.zeros((len(idx), len(idx))); M[ii, jj] = v; M[jj, ii] = -v; return M
                LR = {k: [lowrank(mat(Wf[r]), k)[ii, jj] for r in range(3)] for k in (1, 3)}
                acc = {}; res3 = {"A": [], "B": []}
                for r in range(3):
                    cC, aA, bB = r, (r + 1) % 3, (r + 2) % 3; a, b = Wf[aA], Wf[bB]
                    for name in ("sequence", "plane1", "plane3"):
                        p_ = pseq if name == "sequence" else LR[int(name[-1])][cC]
                        ba = (a @ p_) / max(p_ @ p_, 1e-300); bb = (b @ p_) / max(p_ @ p_, 1e-300)
                        rA, rB = a - ba * p_, b - bb * p_
                        if name == "plane3": res3["A"].append(rA); res3["B"].append(rB)   # rotation 0 keeps folds independent (below)
                        for cl in ("all", "same probe < 0.4 mm", "same probe >= 0.4 mm", "different probes"):
                            m = np.ones(len(a), bool) if cl == "all" else (c == cl)
                            if m.sum() < 200: continue
                            acc.setdefault((name, cl), []).append((np.mean(a[m] * b[m]), np.mean(rA[m] * rB[m]), np.corrcoef(a[m], b[m])[0, 1],
                                                                    np.corrcoef(rA[m], rB[m])[0, 1], np.corrcoef(p_[m], b[m])[0, 1], int(m.sum())))
                for (name, cl), v in acc.items():
                    v = np.array(v); ct, cr = v[:, 0].mean(), v[:, 1].mean()
                    rows.append(dict(session=f.stem, state=st, L=L, model=name, pair_class=cl, pairs=int(v[0, 5]), units=int(uok.sum()),
                                     cov_total=ct, cov_res=cr, share_explained=1 - cr / ct if ct > 0 else np.nan,
                                     r_total=v[:, 2].mean(), r_res=v[:, 3].mean(), r_pred=v[:, 4].mean()))
                # sequence residuals per half (alternate windows), for the region-pair test
                a, b = wA[pok], wB[pok]
                resA = a - (a @ pseq) / max(pseq @ pseq, 1e-300) * pseq; resB = b - (b @ pseq) / max(pseq @ pseq, 1e-300) * pseq
                # region-pair means (sequence residuals), oriented alphabetically
                ra, rb_ = reg[ia[pok]], reg[ib[pok]]; flip = ra > rb_
                RA, RB = np.where(flip, rb_, ra), np.where(flip, ra, rb_); sg = np.where(flip, -1.0, 1.0)
                r3A, r3B = res3["A"][0], res3["B"][0]                 # planes from fold 0, residuals in folds 1 and 2
                t = pd.DataFrame(dict(A=RA, B=RB, wA=a * sg, wB=b * sg, resA=resA * sg, resB=resB * sg, res3A=r3A * sg, res3B=r3B * sg, cls=c))
                t = t[(t.A != t.B) & ~t.A.isin(["HPF, other"]) & ~t.B.isin(["HPF, other"])]
                g = t.groupby(["A", "B"]).agg(pairs=("wA", "size"), wA=("wA", "mean"), wB=("wB", "mean"), resA=("resA", "mean"), resB=("resB", "mean"), res3A=("res3A", "mean"), res3B=("res3B", "mean"),
                                              cross=("cls", lambda v: float(np.mean(v == "different probes")))).reset_index()
                regrows.append(g.assign(session=f.stem, state=st, L=L))
        if rows:
            pd.DataFrame(rows).to_parquet(OUT / f"{f.stem}_summary.parquet")
            pd.concat(regrows, ignore_index=True).to_parquet(OUT / f"{f.stem}_regpairs.parquet")
        return f.stem, f"ok, {len(rows)} rows ({time.time() - t0:.0f} s)"
    except Exception:
        return f.stem, "ERROR " + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
