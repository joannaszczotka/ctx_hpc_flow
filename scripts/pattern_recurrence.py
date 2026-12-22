"""Recurring population patterns in stimulus-free activity: how long a pattern holds, and whether it comes back.

Per session and condition (scripts/transmission_controls.state_epochs: W, Wq, Wa, N, Nup, R), spikes of the chosen population are
binned at BIN_MS inside the condition's epochs and each neuron's counts are z-scored within the condition, so that differences in
firing rate between conditions cannot by themselves make patterns look alike. Two variants: "raw" keeps the global co-fluctuation
that UP states and theta impose on every neuron, "demeaned" subtracts each bin's mean over neurons and so asks only about the
pattern across neurons. Population vectors are compared by cosine similarity.
  hold   mean cosine between bins LAG apart in the same epoch, lag 1..LAG_MAX_MS: how long one pattern stays in place
  recur  distribution of cosine between bins at least RECUR_GAP_S apart or in different epochs (SAMP bins sampled per condition,
         the same number in every condition): whether a pattern returns later
  cross  the same between bins of two different conditions (neurons z-scored over all conditions together, then demeaned), which
         asks whether a condition's patterns are shared with another or are its own
Each is also computed on a control in which every neuron's binned series is circularly shifted by its own random amount, which
keeps each neuron's rate and its own time course but destroys the alignment between neurons.
Output (git-ignored): outputs/pattern_recurrence/<session>.parquet, long format (kind, cond, pop, bin_ms, variant, lag_ms / stat).
Process name ctxflow_recur:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_recur -B \\
        scripts/pattern_recurrence.py --workers 6 > outputs/pattern_recurrence/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402

RUN, SR, CT, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "sequence_raster", "cell_types", "pattern_recurrence"))
BIN_MS = (25, 100)
LAG_MAX_MS, RECUR_GAP_S, SAMP, MAXBINS, MIN_HZ, MIN_UNITS = 2000, 1.0, 5000, 40000, 1.0, 20
QS = [50, 90, 99, 99.9]


def binned(tg, ug, nu, lo, hi, bs, cap):
    """(X, epoch id per bin): counts of each unit in bs-second bins inside the epochs, at most `cap` bins."""
    nb = np.floor((hi - lo) / bs).astype(int); ok = nb >= 1
    lo, hi, nb = lo[ok], hi[ok], nb[ok]
    if nb.sum() == 0: return None, None
    if nb.sum() > cap:                                                     # keep whole epochs, chosen at random
        keep = np.zeros(len(nb), bool); c = 0
        for i in np.random.default_rng(0).permutation(len(nb)):
            if c + nb[i] > cap: continue
            keep[i] = True; c += nb[i]
        lo, hi, nb = lo[keep], hi[keep], nb[keep]
        if nb.sum() == 0: return None, None
    off = np.r_[0, np.cumsum(nb)]; tot = int(off[-1])
    A, B = np.searchsorted(tg, lo), np.searchsorted(tg, hi)
    flat = np.zeros(nu * tot, np.float32); eid = np.zeros(tot, np.int32)
    for k in range(len(lo)):
        eid[off[k]:off[k + 1]] = k
        if B[k] <= A[k]: continue
        t_, u_ = tg[A[k]:B[k]], ug[A[k]:B[k]]
        bi = ((t_ - lo[k]) / bs).astype(np.int64); m = bi < nb[k]
        np.add.at(flat, u_[m] * tot + off[k] + bi[m], 1.0)
    return flat.reshape(nu, tot), eid


def prep(X, demean):
    """z-score each neuron, optionally remove each bin's mean over neurons, then make every bin a unit vector."""
    Z = (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-9)
    if demean: Z = Z - Z.mean(0, keepdims=True)
    return Z / np.maximum(np.linalg.norm(Z, axis=0, keepdims=True), 1e-9)


def hold_curve(U, eid, lags):
    out = []
    for L in lags:
        if L >= U.shape[1]: out.append((np.nan, 0)); continue
        m = eid[L:] == eid[:-L]
        out.append(((U[:, L:] * U[:, :-L]).sum(0)[m].mean(), int(m.sum())) if m.any() else (np.nan, 0))
    return out


def recur_stats(U, eid, tb, rng, gap_bins):
    n = U.shape[1]; idx = rng.choice(n, min(SAMP, n), replace=False); V = U[:, idx]; e_, t_ = eid[idx], tb[idx]
    vals = []
    for a in range(0, V.shape[1], 512):
        S = V[:, a:a + 512].T @ V
        far = (np.abs(t_[a:a + 512, None] - t_[None, :]) >= gap_bins) | (e_[a:a + 512, None] != e_[None, :])
        vals.append(S[far])
    v = np.concatenate(vals) if vals else np.zeros(0)
    return v


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet"); div = U_.division.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        EP = state_epochs(s, e, stem, train, div)
        if not {"W", "R"} <= set(EP): return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9) for c, (lo, hi) in EP.items()}
        active = np.all([rate[c] >= MIN_HZ for c in EP], axis=0)
        pops = {"cortex": np.flatnonzero(active & (div == "Isocortex")), "all": np.flatnonzero(active)}
        rows = []; rng = np.random.default_rng(zlib.crc32(stem.encode()))
        for pname, uu in pops.items():
            if len(uu) < MIN_UNITS: continue
            tg_ = np.concatenate([train[u] for u in uu]); ug_ = np.concatenate([np.full(len(train[u]), i) for i, u in enumerate(uu)])
            o = np.argsort(tg_, kind="stable"); tg_, ug_ = tg_[o], ug_[o]
            for bs_ms in BIN_MS:
                bs = bs_ms / 1000; lags = [L for L in range(1, int(LAG_MAX_MS / bs_ms) + 1) if L * bs_ms <= LAG_MAX_MS]
                lags = sorted(set(np.unique(np.r_[np.arange(1, min(9, len(lags) + 1)), np.unique(np.geomspace(1, max(lags), 24).astype(int))]).tolist()))
                store = {}
                for cond, (lo, hi) in EP.items():
                    X, eid = binned(tg_, ug_, len(uu), lo, hi, bs, MAXBINS)
                    if X is None or X.shape[1] < 200: continue
                    store[cond] = (X, eid)
                if "R" not in store: continue
                nmin = min(x.shape[1] for x, _ in store.values())
                for cond, (X, eid) in store.items():
                    tb = np.arange(X.shape[1])
                    for variant in ("raw", "demeaned"):
                        Uv = prep(X, variant == "demeaned")
                        Xs = np.stack([np.roll(X[i], int(rng.integers(X.shape[1]))) for i in range(X.shape[0])])
                        Us = prep(Xs, variant == "demeaned")
                        base = dict(session=stem, subject=s, cond=cond, pop=pname, bin_ms=bs_ms, variant=variant, units=len(uu), bins=X.shape[1], dur_s=dur[cond])
                        for L, (v, nn), (vs, _) in zip(lags, hold_curve(Uv, eid, lags), hold_curve(Us, eid, lags)):
                            rows.append(dict(base, kind="hold", lag_ms=L * bs_ms, value=v, shuffled=vs, n=nn))
                        g = int(RECUR_GAP_S / bs)
                        sub = rng.choice(X.shape[1], nmin, replace=False) if X.shape[1] > nmin else np.arange(X.shape[1])
                        v = recur_stats(Uv[:, sub], eid[sub], tb[sub], rng, g); vs = recur_stats(Us[:, sub], eid[sub], tb[sub], rng, g)
                        if v.size == 0: continue
                        thr = np.percentile(vs, 99.9)
                        for q in QS:
                            rows.append(dict(base, kind="recur", stat=f"p{q}", value=float(np.percentile(v, q)), shuffled=float(np.percentile(vs, q)), n=int(v.size)))
                        rows.append(dict(base, kind="recur", stat="frac_above_shuffle", value=float((v > thr).mean()), shuffled=0.001, n=int(v.size)))
                        rows.append(dict(base, kind="recur", stat="mean", value=float(v.mean()), shuffled=float(vs.mean()), n=int(v.size)))
                # cross-condition: neurons z-scored over all conditions together, bins demeaned
                conds = [c for c in store]
                if len(conds) >= 2:
                    allX = np.concatenate([store[c][0] for c in conds], 1); lab = np.concatenate([[c] * store[c][0].shape[1] for c in conds])
                    Ua = prep(allX, True)
                    pick = {c: rng.choice(np.flatnonzero(lab == c), min(SAMP // 2, int((lab == c).sum())), replace=False) for c in conds}
                    for i, c1 in enumerate(conds):
                        for c2 in conds[i:]:
                            S = Ua[:, pick[c1]].T @ Ua[:, pick[c2]]
                            if c1 == c2: S = S[~np.eye(S.shape[0], dtype=bool)]
                            rows.append(dict(session=stem, subject=s, cond=c1, cond2=c2, pop=pname, bin_ms=bs_ms, variant="demeaned",
                                             kind="cross", stat="p99.9", value=float(np.percentile(S, 99.9)), n=int(S.size)))
                            rows.append(dict(session=stem, subject=s, cond=c1, cond2=c2, pop=pname, bin_ms=bs_ms, variant="demeaned",
                                             kind="cross", stat="mean", value=float(S.mean()), n=int(S.size)))
        if not rows: return stem, "no usable conditions"
        out = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok, {len(pops['cortex'])} cortical / {len(pops['all'])} units, conditions {sorted(EP)} ({time.time() - t0:.0f} s)"
    except Exception:
        return stem, "ERROR " + traceback.format_exc()[-700:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
