"""The directed connectome as a flow field: how much of it is a gradient, how fast its rotations turn, and whether it generates the sequence.

The directed weights of scripts/all_pairs.py form an antisymmetric matrix M (M[i, j] > 0 = unit i fires first), one per state and
timescale. Windows are split in half (even / odd) so that everything fitted on half A is scored on half B.
  hodge      M is split into the gradient of a potential, G[i, j] = s_i - s_j with s the row means (this is the "line": a strict
             order, no cycles), and the remainder R = M - G (the cycles). Reported as the cross-validated share of half B's
             weights explained by half A's gradient, and by half A's remainder.
  eigen      R is a sum of rotations: the eigenvectors of iR give planes, its eigenvalues their relative rates. For each of the
             top PLANES, the stimulus-free population activity of half B (BIN_MS bins, each unit z-scored, the mean over units
             removed) is projected onto the plane and the mean phase advance per bin gives the rotation rate the brain actually
             turns at, in Hz, next to the hippocampal theta peak of the session.
  generator  M as a dynamical operator: activity flows from a unit to the units it leads, so the operator is M transpose and
             (M^T v)(t) should point along v(t + lag) - v(t). Scored
             as the cosine between them on half B, against two controls: M with its unit labels permuted, and M taken from a
             different state (does wake's connectome generate REM's transitions?).
Output (git-ignored): outputs/connectome_flow/<session>.parquet, long format.
Process name ctxflow_flow:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_flow -B \\
        scripts/connectome_flow.py --workers 5 > outputs/connectome_flow/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg import theta as TH                                           # noqa: E402
from flowccg.jitter_ccg import WEIGHT_WIN                                 # noqa: E402
from pattern_dwell import binned_t, unitise                               # noqa: E402
from theta_pairs import theta_band                                        # noqa: E402

RUN, RUN50, SR, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "all_pairs_j50", "sequence_raster", "connectome_flow"))
BIN_MS, MIN_HZ, MIN_UNITS, MAXBINS, PLANES = 25, 1.0, 30, 20000, 4
LAGS_MS = (25, 50, 100, 200)
STATES = ("W", "N", "R")


def weights(d, spk, ntr, sel, L, n, ia, ib):
    """Antisymmetric weight matrix over the selected blocks (NaN where a unit is below MIN_HZ)."""
    T = ntr[sel].sum()
    if T <= 0: return None, None
    fr = spk[sel].sum(0) / T
    with np.errstate(divide="ignore", invalid="ignore"):
        w = d[sel].sum(0, dtype=np.float64) / T / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
    M = np.zeros((n, n)); M[ia, ib] = np.nan_to_num(w); M[ib, ia] = -np.nan_to_num(w)
    return M, fr >= MIN_HZ


def hodge(M):
    """Gradient part G (the order) and remainder R (the cycles) of an antisymmetric matrix."""
    s = M.mean(1); G = s[:, None] - s[None, :]; np.fill_diagonal(G, 0.0)
    return G, M - G, s


def share(Mb, P):
    """Cross-validated share of Mb explained by the pattern P (both antisymmetric, same units)."""
    pp = float((P * P).sum()); mm = float((Mb * Mb).sum()); pm = float((P * Mb).sum())
    return pm * pm / (pp * mm) if pp > 0 and mm > 0 else np.nan


def planes_of(R, k):
    """Top k rotation planes of an antisymmetric matrix: orthonormal (a, b) pairs and their eigenvalues."""
    lam, V = np.linalg.eigh(1j * R)
    out = []
    for idx in np.argsort(-lam)[:k]:
        x = V[:, idx]; a, b = x.real.copy(), x.imag.copy()
        na = np.linalg.norm(a)
        if na < 1e-12: continue
        a /= na; b = b - (a @ b) * a; nb = np.linalg.norm(b)
        if nb < 1e-12: continue
        b /= nb; out.append((a, b, float(lam[idx])))
    return out


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        z = np.load(f); n = len(z["units_probe"]); st_b = z["free_state"].astype(str)
        spk, ntr = z["free_spk"].astype(np.float64), z["free_ntr"].astype(np.float64)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet"); div = U_.division.to_numpy()
        ia, ib = np.triu_indices(n, 1)
        DW = {25: z["free_d25"], 200: z["free_d200"]}
        f50 = RUN50 / f.name
        if f50.exists(): DW[50] = np.load(f50)["free_d50"]
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        import all_pairs as AP
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        tg_ = np.concatenate(train); ug_ = np.concatenate([np.full(len(t), i) for i, t in enumerate(train)])
        o_ = np.argsort(tg_, kind="stable"); tg_, ug_ = tg_[o_], ug_[o_]
        ti = D.trial_info(s, e)
        theta_pk = np.nan
        try:
            t_0, fs, x = TH.load_hc(s, e); theta_pk, _ = theta_band(s, e, x, fs, t_0, ti)
        except Exception:
            pass
        rows = []; GEN = {}
        for stt in STATES:
            lo, hi = D.state_windows(ti, stt)
            blocks = np.flatnonzero(st_b == stt)
            if len(lo) < 4 or len(blocks) < 4: continue
            A = blocks[::2]; B = blocks[1::2]
            loB, hiB = lo[1::2], hi[1::2]
            if len(loB) < 2: continue
            Xb, eid, _ = binned_t(tg_, ug_, n, loB, hiB, BIN_MS / 1000, MAXBINS)
            if Xb is None or Xb.shape[1] < 200: continue
            for L, d in DW.items():
                MA, okA = weights(d, spk, ntr, A, L, n, ia, ib); MB, okB = weights(d, spk, ntr, B, L, n, ia, ib)
                if MA is None or MB is None: continue
                keep = np.flatnonzero(okA & okB & (Xb.std(1) > 0))
                if len(keep) < MIN_UNITS: continue
                MA_, MB_ = MA[np.ix_(keep, keep)], MB[np.ix_(keep, keep)]
                GA, RA, sA = hodge(MA_)
                base = dict(session=stem, subject=s, state=stt, L=L, units=len(keep), bins=Xb.shape[1], theta_hz=theta_pk)
                rows.append(dict(base, kind="hodge", stat="gradient_share_cv", value=share(MB_, GA)))
                rows.append(dict(base, kind="hodge", stat="cyclic_share_cv", value=share(MB_, RA)))
                rows.append(dict(base, kind="hodge", stat="gradient_share_within", value=float((GA * GA).sum() / max((MA_ * MA_).sum(), 1e-30))))
                # ---- rotation planes, and how fast the activity actually turns in them ----
                V = unitise((Xb[keep] - Xb[keep].mean(1, keepdims=True)) / np.maximum(Xb[keep].std(1), 1e-9)[:, None])
                for k_, (a_, b_, lam) in enumerate(planes_of(RA, PLANES)):
                    p_, q_ = a_ @ V, b_ @ V
                    ph = np.unwrap(np.arctan2(q_, p_)); dph = np.diff(ph)[eid[1:] == eid[:-1]]
                    dph = np.angle(np.exp(1j * dph))
                    hz = float(np.median(dph) / (2 * np.pi * BIN_MS / 1000))
                    rows.append(dict(base, kind="eigen", plane=k_ + 1, eigenvalue=lam, stat="rotation_hz", value=hz,
                                     var_share=float((p_ ** 2 + q_ ** 2).mean()), n=int(len(dph))))
                # ---- the connectome as a generator ----
                if L in (25, 200):
                    rng = np.random.default_rng(zlib.crc32((stem + stt + str(L)).encode()))
                    perm = rng.permutation(len(keep))
                    GEN[(stt, L)] = (MA_, keep, V, eid)
                    for lag_ms in LAGS_MS:
                        g = lag_ms // BIN_MS
                        if g >= V.shape[1]: continue
                        m_ = eid[g:] == eid[:-g]
                        dV = V[:, g:] - V[:, :-g]
                        for lab, Mx in (("real", MA_), ("label-shuffled", MA_[np.ix_(perm, perm)]), ("cyclic only", RA), ("gradient only", GA)):
                            P = Mx.T @ V[:, :-g]          # M[i, j] > 0 means i leads j, so the operator that moves activity is M transpose
                            num = (P * dV).sum(0)[m_]; den = (np.linalg.norm(P, axis=0) * np.linalg.norm(dV, axis=0))[m_]
                            ok_ = den > 0
                            rows.append(dict(base, kind="generator", lag_ms=lag_ms, operator=lab,
                                             value=float(np.mean(num[ok_] / den[ok_])) if ok_.any() else np.nan, n=int(ok_.sum())))
        # ---- cross-state generator: does one state's connectome generate another's transitions? ----
        for (s1, L1), (M1, k1, _, _) in GEN.items():
            for (s2, L2), (_, k2, V2, eid2) in GEN.items():
                if L1 != L2 or s1 == s2: continue
                common = np.intersect1d(k1, k2)
                if len(common) < MIN_UNITS: continue
                i1 = np.searchsorted(k1, common); i2 = np.searchsorted(k2, common)
                Mx = M1[np.ix_(i1, i1)]; Vx = V2[i2]
                for lag_ms in (25, 100):
                    g = lag_ms // BIN_MS
                    if g >= Vx.shape[1]: continue
                    m_ = eid2[g:] == eid2[:-g]; dV = Vx[:, g:] - Vx[:, :-g]; P = Mx.T @ Vx[:, :-g]
                    num = (P * dV).sum(0)[m_]; den = (np.linalg.norm(P, axis=0) * np.linalg.norm(dV, axis=0))[m_]
                    ok_ = den > 0
                    rows.append(dict(session=stem, subject=s, kind="cross_generator", L=L1, lag_ms=lag_ms, state=s2, from_state=s1,
                                     units=len(common), value=float(np.mean(num[ok_] / den[ok_])) if ok_.any() else np.nan, n=int(ok_.sum())))
        if not rows: return stem, "nothing computed"
        out = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok, states {sorted(set(r['state'] for r in rows if 'state' in r))} ({time.time() - t0:.0f} s)"
    except Exception:
        return stem, "ERROR " + traceback.format_exc()[-700:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
