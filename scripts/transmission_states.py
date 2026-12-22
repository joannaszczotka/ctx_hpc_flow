"""Putative monosynaptic connections between nearby neurons, detected on all states pooled, transmission compared between states.

Per session: single units of scripts/all_pairs.py; pairs on the same probe <= NEAR_UM apart, both >= MIN_HZ over the pooled
stimulus-free windows of W, N and R. Raw cross-correlograms per state (spike-time differences, -50..+50 ms, 1 ms bins; windows are
>= 4 s apart, so no difference crosses a window boundary). Baseline = the correlogram convolved with a partially hollow Gaussian
(sigma SIG_MS, centre weight reduced by HOLLOW; Stark & Abeles 2009). Directed link a -> b (b's spikes 1..4 ms after a's):
excitatory side = Poisson probability of the counts at lags +1..+4 given the baseline (minimum over the four bins x 4); inhibitory
side = the same for a deficit (lower tail). Benjamini-Hochberg over all tested directed links of the session and both sides
(q < Q). An excitatory link also needs the mirror lags -1..-4 not significant (p > P_MIRROR) and a mirror excess below MIRROR_MAX
x its own excess (rejects symmetric fast synchrony); an inhibitory link likewise for the deficit. Detection on the pooled
correlogram.
Per state: spike transmission probability (English et al. 2017) = excess spikes at +1..+4 ms over the state's own baseline per
presynaptic spike of that state (stp_<state>); gain_<state> = the same excess relative to the baseline count (rate-free).
The detection p-values are also stored per state (pup_/pdn_<state>, with their mirrors), so that links can be detected in one state and
transmission compared in the two others.
Outputs (git-ignored) in outputs/transmission_states/: <session>.parquet (one row per tested directed link a -> b) and
<session>_ccg.npz (correlograms and baselines per state, -25..+25 ms, for the detected links; row = row of the parquet).
Process name ctxflow_transmit:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_transmit -B \\
        scripts/transmission_states.py --workers 8 > outputs/transmission_states/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import numba
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402

RUN, SR, CT, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "sequence_raster", "cell_types", "transmission_states"))
NEAR_UM, MIN_HZ, MAXLAG, SIG_MS, HOLLOW, Q, P_MIRROR, MIRROR_MAX = 400, 1.0, 50, 10, 0.6, 0.01, 0.01, 0.5
C0 = MAXLAG; POS, NEG = np.arange(C0 + 1, C0 + 5), np.arange(C0 - 4, C0)


def hollow_kernel():
    t = np.arange(-4 * SIG_MS, 4 * SIG_MS + 1); k = np.exp(-t ** 2 / (2 * SIG_MS ** 2)); k[len(k) // 2] *= (1 - HOLLOW)
    return k / k.sum()


KER = hollow_kernel()


def baseline(C):
    pad = len(KER) // 2; P = np.pad(C.astype(float), ((0, 0), (pad, pad)), mode="reflect")
    return np.stack([np.convolve(r, KER, "valid") for r in P]) if len(P) else np.zeros(C.shape)


@numba.njit(cache=True)
def ccg_pairs(times, starts, ia, ib, maxlag):
    out = np.zeros((len(ia), 2 * maxlag + 1), np.int32)
    for p in range(len(ia)):
        a0, a1 = starts[ia[p]], starts[ia[p] + 1]; b0, b1 = starts[ib[p]], starts[ib[p] + 1]
        j = b0
        for i in range(a0, a1):
            t = times[i]
            while j < b1 and times[j] < t - maxlag - 0.5:
                j += 1
            k = j
            while k < b1 and times[k] <= t + maxlag + 0.5:
                d = times[k] - t
                bi = int(np.floor(d + 0.5)) + maxlag
                if 0 <= bi <= 2 * maxlag:
                    out[p, bi] += 1
                k += 1
    return out


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]; return np.minimum(q, 1)


def side_p(Cm, Bm, idx):
    """Excess and deficit p (min over bins x n bins) and summed excess over lags idx."""
    c, b = Cm[:, idx], np.maximum(Bm[:, idx], 1e-9)
    p_up = np.minimum(poisson.sf(c - 1, b).min(1) * len(idx), 1); p_dn = np.minimum(poisson.cdf(c, b).min(1) * len(idx), 1)
    return p_up, p_dn, (c - Bm[:, idx]).sum(1), Bm[:, idx].sum(1)


def one_session(f):
    t0 = time.time(); s, e = f.stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        depth = z["units_depth"].astype(float); U = pd.read_parquet(SR / f"{f.stem}_units.parquet")
        ti = D.trial_info(s, e); win = {}
        for st in ("W", "N", "R"):
            lo, hi = D.state_windows(ti, st)
            if len(lo): win[st] = (lo, hi)
        if not win: return f.stem, "no windows"
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = {}; dur = {st: float(np.sum(hi - lo)) for st, (lo, hi) in win.items()}
        for st, (lo, hi) in win.items():
            tr = []
            for u in range(n):
                t = np.asarray(SP[probes[u]][int(cids[u])], float); a = np.searchsorted(t, lo); b = np.searchsorted(t, hi)
                tr.append(np.concatenate([t[i:j] for i, j in zip(a, b)]) * 1000.0)     # ms
            trains[st] = tr
        rate_all = np.array([sum(len(trains[st][u]) for st in trains) for u in range(n)]) / sum(dur.values())
        ia, ib = np.triu_indices(n, 1)
        m = (probes[ia] == probes[ib]) & (np.abs(depth[ia] - depth[ib]) <= NEAR_UM) & (rate_all[ia] >= MIN_HZ) & (rate_all[ib] >= MIN_HZ)
        ia, ib = ia[m], ib[m]
        if len(ia) < 10: return f.stem, "too few nearby pairs"
        C = {}
        for st, tr in trains.items():
            starts = np.r_[0, np.cumsum([len(x) for x in tr])].astype(np.int64); times = np.concatenate(tr) if starts[-1] else np.zeros(0)
            C[st] = ccg_pairs(times, starts, ia.astype(np.int64), ib.astype(np.int64), MAXLAG)
        pooled = sum(C.values()); Bp = baseline(pooled); Bs = {st: baseline(C[st]) for st in C}
        SPs = {st: (side_p(C[st], Bs[st], POS), side_p(C[st], Bs[st], NEG)) for st in C}       # per state: (forward, mirror) x (p_up, p_dn, excess, base)
        up_f, dn_f, ex_f, _ = side_p(pooled, Bp, POS); up_r, dn_r, ex_r, _ = side_p(pooled, Bp, NEG)
        npair = len(ia); q = bh(np.r_[up_f, up_r, dn_f, dn_r]); qu_f, qu_r, qd_f, qd_r = (q[i * npair:(i + 1) * npair] for i in range(4))
        ct = pd.read_parquet(CT / f"{f.stem}_units.parquet").set_index("unit").type if (CT / f"{f.stem}_units.parquet").exists() else pd.Series(dtype=object)
        typ = np.array([ct.get(u, None) for u in range(n)], dtype=object)
        rows = []
        for k_, (a, b, pidx, ex, mex, pu, pm, pdm, qu, qd) in enumerate(((ia, ib, POS, ex_f, ex_r, up_f, up_r, dn_r, qu_f, qd_f), (ib, ia, NEG, ex_r, ex_f, up_r, up_f, dn_f, qu_r, qd_r))):
            exc = (qu < Q) & (pm > P_MIRROR) & (ex > 0) & (mex < MIRROR_MAX * ex)
            inh = (qd < Q) & (pdm > P_MIRROR) & (ex < 0) & (mex > MIRROR_MAX * ex)
            d = dict(session=f.stem, subject=s, pre=a, post=b, probe=probes[a], dist_um=np.abs(depth[a] - depth[b]),
                     pre_region=U.region.to_numpy()[a], post_region=U.region.to_numpy()[b], pre_div=U.division.to_numpy()[a], post_div=U.division.to_numpy()[b],
                     pre_type=typ[a], post_type=typ[b], p_exc=pu, q_exc=qu, q_inh=qd, p_mirror=pm, excess=ex, excess_mirror=mex,
                     zero_lag=pooled[:, C0], exc=exc, inh=inh)
            for st in C:
                n_pre = np.array([len(trains[st][u]) for u in a]); exs = (C[st][:, pidx] - Bs[st][:, pidx]).sum(1); bas = Bs[st][:, pidx].sum(1)
                d[f"stp_{st}"] = np.where(n_pre > 0, exs / np.maximum(n_pre, 1), np.nan); d[f"gain_{st}"] = np.where(bas > 0, exs / np.maximum(bas, 1e-9), np.nan)
                d[f"npre_{st}"] = n_pre; d[f"base_{st}"] = bas
                fwd, mir = SPs[st] if k_ == 0 else SPs[st][::-1]
                d[f"pup_{st}"], d[f"pdn_{st}"], d[f"pup_mirror_{st}"], d[f"pdn_mirror_{st}"], d[f"excess_mirror_{st}"] = fwd[0], fwd[1], mir[0], mir[1], mir[2]
                d[f"rate_pre_{st}"] = n_pre / dur[st]; d[f"rate_post_{st}"] = np.array([len(trains[st][u]) for u in b]) / dur[st]
            rows.append(pd.DataFrame(d))
        out = pd.concat(rows, ignore_index=True); OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{f.stem}.parquet")
        sel = np.flatnonzero((out.exc | out.inh).to_numpy()); fw = sel < npair; pr = np.where(fw, sel, sel - npair); w = slice(C0 - 25, C0 + 26)
        def orient(Mx): return np.where(fw[:, None], Mx[pr][:, w], Mx[pr][:, w][:, ::-1])   # rows a -> b: positive lags = b after a
        np.savez_compressed(OUT / f"{f.stem}_ccg.npz", row=sel, **{f"C_{st}": orient(C[st]).astype(np.int32) for st in C}, **{f"B_{st}": orient(Bs[st]).astype(np.float32) for st in C})
        return f.stem, f"ok, {npair:,} pairs, {int(out.exc.sum())} exc / {int(out.inh.sum())} inh links ({time.time() - t0:.0f} s)"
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
