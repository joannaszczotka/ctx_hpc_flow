"""Cross-validated structure of the antisymmetric unit x unit directed weight matrix, per session, state and timescale.

The matrix of directed weights W (W_ij = -W_ji, row unit i before column unit j when > 0) is decomposed into planes: the
eigenvectors of the Hermitian matrix iW come in +/- lambda pairs, and the real and imaginary parts of each eigenvector span a
plane P_k = (q1 q2' - q2 q1') / sqrt(2) in which every unit has an angle (its position in a sequence) and a radius. A pure
ranking (W_ij = s_i - s_j) is one plane containing the constant vector; theta-locked firing at different preferred phases is
one plane in which a unit's angle is its theta phase.

Per session (stimulus-free windows, scripts/all_pairs.py terms), state (W, N, R) and timescale (25, 200 ms jitter), units
>= MIN_HZ in all three states (same units in every state). Two data variants: 'full' (all windows of the state) and 'matched'
(wake and NREM windows drawn at random to the session's REM trial count). Windows are dealt to three folds in time order.
For each rotation, planes are found on one fold and the other two folds give the reproducible energy captured by each plane,
2 * p1 * p2 with p = q1' W q2 on each test fold, as a share of the total reproducible energy <W_t1, W_t2> (Frobenius); the
same for the ranking component (row means of the basis fold) and for random planes (the chance level). Unit angles and radii
come from the planes of the matrix of all the state's windows.

Outputs (git-ignored) in outputs/skew_structure/: <session>_spectrum.parquet, <session>_units.parquet.
Process name ctxflow_skew:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=4 nice -n 19 ionice -c3 outputs/bin/ctxflow_skew -B scripts/skew_structure.py \\
        --sessions ANPIX34-Joker_discoflow-day2 ... > outputs/skew_structure/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "skew_structure"
STATES, LS, MIN_HZ, K, N_RAND, N_KEEP = ["W", "N", "R"], [25, 200], 0.5, 20, 200, 3


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def wmatrix(d, spk, ntr, sel, ia, ib, n, keep, L, fr=None):
    if fr is None: fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
    M = np.zeros((n, n)); M[ia, ib] = np.nan_to_num(w); M[ib, ia] = -M[ia, ib]
    return M[np.ix_(keep, keep)]


def planes(M, k=K):
    lam, V = np.linalg.eigh(1j * M)                                         # real eigenvalues in +/- pairs
    o = np.argsort(lam)[::-1][:k]                                           # positive half, strongest first
    Q = []
    for i in o:
        a, b = V[:, i].real, V[:, i].imag
        a = a / np.linalg.norm(a); b = b - (a @ b) * a; b = b / np.linalg.norm(b)
        Q.append(np.stack([a, b], 1))
    return lam[o], Q


def one_session(sess, rng_seed=0):
    z = np.load(RUN / f"{sess}.npz"); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
    st, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
    if not all((st == s).any() for s in STATES): return None, None, "missing a state"
    rates = {s: spk[st == s].sum(0) / ntr[st == s].sum() for s in STATES}
    keep = np.flatnonzero(np.all([rates[s] >= MIN_HZ for s in STATES], axis=0)); m = len(keep)
    rng = np.random.default_rng(zlib.crc32(sess.encode()) + rng_seed); nR = int(ntr[st == "R"].sum())
    spec, units = [], []
    for variant in ("full", "matched"):
        for s in STATES:
            sel = np.flatnonzero(st == s)
            if variant == "matched" and s != "R":
                o = rng.permutation(sel); sel = np.sort(o[: int(np.searchsorted(np.cumsum(ntr[o]), nR)) + 1])
            folds = [sel[i::3] for i in range(3)]
            fr = spk[sel].sum(0) / ntr[sel].sum()
            for L in LS:
                d = z[f"free_d{L}"]
                Mf = [wmatrix(d, spk, ntr, f, ia, ib, n, keep, L, fr) for f in folds]
                res = np.zeros((3, K)); grad = np.zeros(3); rnd = []; Etot = np.zeros(3); rel = np.zeros(3); align = np.zeros((3, K))
                for r in range(3):
                    b, t1, t2 = Mf[r], Mf[(r + 1) % 3], Mf[(r + 2) % 3]
                    E = float((t1 * t2).sum()); Etot[r] = E
                    rel[r] = E / np.sqrt((t1 ** 2).sum() * (t2 ** 2).sum())
                    _, Q = planes(b)
                    for k, q in enumerate(Q):
                        p1, p2 = q[:, 0] @ t1 @ q[:, 1], q[:, 0] @ t2 @ q[:, 1]
                        res[r, k] = 2 * p1 * p2 / E
                        align[r, k] = np.sum((q.T @ np.ones(m)) ** 2) / m
                    s_ = b.mean(1); G = s_[:, None] - s_[None, :]; G /= np.linalg.norm(G)
                    grad[r] = float((G * t1).sum() * (G * t2).sum() / E)
                    for _ in range(N_RAND // 3):
                        q, _r = np.linalg.qr(rng.standard_normal((m, 2)))
                        rnd.append(2 * (q[:, 0] @ t1 @ q[:, 1]) * (q[:, 0] @ t2 @ q[:, 1]) / E)
                for k in range(K):
                    spec.append(dict(session=sess, variant=variant, state=s, L=L, units=m, trials=int(ntr[sel].sum()), plane=k + 1,
                                     share=res[:, k].mean(), share_min=res[:, k].min(), align_const=align[:, k].mean(), share_grad=grad.mean(),
                                     share_rand_mean=float(np.mean(rnd)), share_rand_99=float(np.percentile(rnd, 99)), reliability=rel.mean(), E_tot=Etot.mean()))
                if variant == "full":
                    Mall = wmatrix(d, spk, ntr, sel, ia, ib, n, keep, L, fr); lam, Q = planes(Mall, N_KEEP)
                    for k, q in enumerate(Q):
                        units.append(pd.DataFrame(dict(session=sess, state=s, L=L, plane=k + 1, unit=keep, probe=z["units_probe"][keep],
                                                       cluster_id=z["units_cluster_id"][keep], region_base=z["units_region_base"][keep],
                                                       histology=z["units_histology"][keep], group=z["units_group"][keep],
                                                       angle=np.arctan2(q[:, 1], q[:, 0]), radius=np.hypot(q[:, 0], q[:, 1]), fr=fr[keep], lam=lam[k])))
    return pd.DataFrame(spec), pd.concat(units, ignore_index=True), f"ok, {m} units"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sessions", nargs="+", required=True); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for sess in a.sessions:
        t0 = time.time()
        try:
            sp, un, msg = one_session(sess)
            if sp is not None:
                sp.to_parquet(OUT / f"{sess}_spectrum.parquet"); un.to_parquet(OUT / f"{sess}_units.parquet")
            log(f"{sess}: {msg} ({time.time() - t0:.0f} s)")
        except Exception:
            log(f"{sess}: ERROR\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
