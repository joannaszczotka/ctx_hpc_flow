"""Transmission of the detected links under matched conditions: NREM UP states only, wake split by theta/delta, presynaptic interval bins.

Takes the directed links of scripts/transmission_states.py (any state or the pooled detection) and recomputes their correlograms in
six conditions, each cut into epochs that are concatenated with EPOCH_PAD offsets so that no spike-time difference crosses an epoch:
    W     all stimulus-free wake windows                  N     all stimulus-free NREM windows
    Wq    wake windows in the bottom third of the         Nup   the same NREM windows minus their DOWN periods (silences of a
          hippocampal 5-10 Hz / 1-4 Hz power                    random half of the cortical units longer than max(GAP_MS,
    Wa    the same, top third ("active wake")                   K_RATE / pooled rate); UP epochs shorter than MIN_UP_MS dropped
                                                          R     all stimulus-free REM windows
Wake is split because acetylcholine is high in REM and in active wake and low in NREM and quiet wake, whereas noradrenaline and
serotonin are high in both wake states and silent in REM: the two make opposite predictions for REM vs active wake.
Within each condition the presynaptic spikes are split by the interval since the previous presynaptic spike in the same epoch
(ISI_EDGES, in ms; the first spike of an epoch is dropped), so that transmission can be compared at matched presynaptic intervals
(short-term synaptic dynamics). For every link, condition and interval bin: counts and partially hollow Gaussian baseline at lags
+1..+4 ms (the link's own side) and -1..-4 ms (its mirror), presynaptic and postsynaptic spikes, and the condition's duration.
Output (git-ignored): outputs/transmission_controls/<session>.parquet, one row per link x condition x interval bin.
Process name ctxflow_tctrl:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_tctrl -B \\
        scripts/transmission_controls.py --workers 8 > outputs/transmission_controls/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numba
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg import theta as TH                                            # noqa: E402
from flowccg.upstates import off_periods                                   # noqa: E402
from transmission_states import baseline, bh, MAXLAG, Q, P_MIRROR, MIRROR_MAX   # noqa: E402

RUN, SR, TS, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "sequence_raster", "transmission_states", "transmission_controls"))
GAP_MS, K_RATE, MIN_DET, MIN_UP_MS, EPOCH_PAD = 50, 5.0, 10, 150, 10.0
ISI_EDGES = [0, 5, 20, 50, 200, np.inf]
C0 = MAXLAG; POS, NEG = np.arange(C0 + 1, C0 + 5), np.arange(C0 - 4, C0)


def links_of(stem):
    """Directed links detected in any single state or on the pooled correlogram (scripts/transmission_states.py)."""
    f = TS / f"{stem}.parquet"
    if not f.exists(): return None
    t = pd.read_parquet(f); keep = (t.exc | t.inh).to_numpy()
    for st in ("W", "N", "R"):
        if f"pup_{st}" not in t: continue
        ex = t[f"gain_{st}"] * t[f"base_{st}"]; ok = t[f"pup_{st}"].notna().to_numpy()
        qu = np.full(len(t), np.nan); qd = qu.copy()
        if ok.any(): qu[ok] = bh(t[f"pup_{st}"].to_numpy()[ok]); qd[ok] = bh(t[f"pdn_{st}"].to_numpy()[ok])
        keep |= ((qu < Q) & (t[f"pup_mirror_{st}"] > P_MIRROR) & (ex > 0) & (t[f"excess_mirror_{st}"] < MIRROR_MAX * ex)).to_numpy()
        keep |= ((qd < Q) & (t[f"pdn_mirror_{st}"] > P_MIRROR) & (ex < 0) & (t[f"excess_mirror_{st}"] > MIRROR_MAX * ex)).to_numpy()
    return t[keep & (t.dist_um >= 25).to_numpy()].reset_index(drop=True)


def epoch_trains(train, lo, hi, n):
    """Per-unit spike times (ms) of the epochs [lo, hi), laid end to end with EPOCH_PAD between them, so no difference crosses an epoch."""
    off = np.r_[0.0, np.cumsum((hi - lo) + EPOCH_PAD)][:-1]
    out = []
    for u in range(n):
        t = train[u]; a = np.searchsorted(t, lo); b = np.searchsorted(t, hi)
        out.append(np.concatenate([t[i:j] - l + o for i, j, l, o in zip(a, b, lo, off)]) * 1000.0 if len(lo) else np.zeros(0))
    return out


def isi_bin(t):
    """Interval bin of every spike (the first spike of an epoch, i.e. a gap >= EPOCH_PAD ms, gets -1)."""
    if t.size == 0: return np.zeros(0, int)
    d = np.r_[np.inf, np.diff(t)]; b = np.digitize(d, ISI_EDGES[1:-1]) ; b[d >= EPOCH_PAD * 1000] = -1; return b


def state_epochs(s, e, stem, train, div):
    """Epoch lists (lo, hi) per condition: W, Wq, Wa (wake thirds by hippocampal theta/delta), N, Nup (UP states only), R."""
    ti = D.trial_info(s, e); EP = {}
    for st in ("W", "N", "R"):
        lo, hi = D.state_windows(ti, st)
        if len(lo): EP[st] = (lo, hi)
    if "N" in EP:                                                      # NREM UP states
        g = np.flatnonzero(div == "Isocortex")
        if len(g) >= MIN_DET:
            rng = np.random.default_rng(zlib.crc32(stem.encode())); det = rng.permutation(g)[: len(g) // 2]
            lo, hi = EP["N"]
            pool = np.sort(np.concatenate([np.concatenate([train[u][i:j] for i, j in zip(np.searchsorted(train[u], lo), np.searchsorted(train[u], hi))]) for u in det]))
            rate = len(pool) / max(np.sum(hi - lo), 1e-9); gap = max(GAP_MS / 1000, K_RATE / max(rate, 1e-9))
            ds, de, dw = off_periods(pool, lo, hi, gap)
            ups_lo, ups_hi = [], []
            for i, (l, h) in enumerate(zip(lo, hi)):
                cuts = np.sort(np.c_[ds[dw == i], de[dw == i]].ravel()) if np.any(dw == i) else np.zeros(0)
                edges = np.r_[l, cuts, h]
                ups_lo += list(edges[0:-1:2]); ups_hi += list(edges[1::2])
            ups_lo, ups_hi = np.array(ups_lo), np.array(ups_hi)
            k = (ups_hi - ups_lo) >= MIN_UP_MS / 1000
            if k.sum() >= 10: EP["Nup"] = (ups_lo[k], ups_hi[k])
    if "W" in EP and len(EP["W"][0]) >= 6:                             # wake split by hippocampal theta / delta
        try:
            t_0, fs, x = TH.load_hc(s, e); lo, hi = EP["W"]; td = []
            for a, b in zip(lo, hi):
                fq, P_ = TH.band_power(x, fs, [a], [b], t_0)
                td.append(np.nan if fq is None else P_[(fq >= 5) & (fq <= 10)].mean() / P_[(fq >= 1) & (fq <= 4)].mean())
            td = np.array(td)
            if np.isfinite(td).sum() >= 6:
                q1, q2 = np.nanpercentile(td, [100 / 3, 200 / 3])
                EP["Wq"] = (lo[td <= q1], hi[td <= q1]); EP["Wa"] = (lo[td >= q2], hi[td >= q2])
        except Exception:
            pass
    return EP


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        L = links_of(stem)
        if L is None or len(L) < 5: return stem, "no links"
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U = pd.read_parquet(SR / f"{stem}_units.parquet"); div = U.division.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        EP = state_epochs(s, e, stem, train, div)
        pre, post = L.pre.to_numpy().astype(np.int64), L.post.to_numpy().astype(np.int64)
        rows = []
        for cond, (lo, hi) in EP.items():
            tr = epoch_trains(train, lo, hi, n); dur = float(np.sum(hi - lo))
            nsp = np.array([len(t) for t in tr]); ib = [isi_bin(t) for t in tr]
            for b_ in range(len(ISI_EDGES) - 1):
                sub = [tr[u][ib[u] == b_] for u in range(n)]
                starts = np.r_[0, np.cumsum([len(x) for x in sub])].astype(np.int64)
                times_pre = np.concatenate(sub) if starts[-1] else np.zeros(0)
                starts_all = np.r_[0, np.cumsum([len(x) for x in tr])].astype(np.int64)
                times_all = np.concatenate(tr) if starts_all[-1] else np.zeros(0)
                C = ccg_pairs_mixed(times_pre, starts, times_all, starts_all, pre, post, MAXLAG)
                B = baseline(C)
                rows.append(pd.DataFrame(dict(session=stem, subject=s, pre=pre, post=post, cond=cond, isi_bin=b_,
                                              isi_lo=ISI_EDGES[b_], isi_hi=ISI_EDGES[b_ + 1],
                                              c_pos=C[:, POS].sum(1), b_pos=B[:, POS].sum(1), c_neg=C[:, NEG].sum(1), b_neg=B[:, NEG].sum(1),
                                              npre=np.array([len(sub[u]) for u in pre]), npre_all=nsp[pre], npost=nsp[post], dur=dur)))
        out = pd.concat(rows, ignore_index=True)
        st = L[["pre", "post", "dist_um", "pre_div", "post_div", "pre_region", "post_region", "pre_type", "post_type", "exc", "inh"]]
        out = out.merge(st, on=["pre", "post"], how="left")
        OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok, {len(L):,} links, conditions {sorted(EP)} ({time.time() - t0:.0f} s)"
    except Exception:
        return stem, "ERROR " + traceback.format_exc()[-700:]


@numba.njit(cache=True)
def ccg_pairs_mixed(ta, sa, tb, sb, ia, ib, maxlag):
    """Correlograms with the presynaptic spikes of one train set and the postsynaptic spikes of another."""
    if True:
        out = np.zeros((len(ia), 2 * maxlag + 1), np.int32)
        for p in range(len(ia)):
            a0, a1 = sa[ia[p]], sa[ia[p] + 1]; b0, b1 = sb[ib[p]], sb[ib[p] + 1]
            j = b0
            for i in range(a0, a1):
                t = ta[i]
                while j < b1 and tb[j] < t - maxlag - 0.5:
                    j += 1
                k = j
                while k < b1 and tb[k] <= t + maxlag + 0.5:
                    d = tb[k] - t
                    bi = int(np.floor(d + 0.5)) + maxlag
                    if 0 <= bi <= 2 * maxlag:
                        out[p, bi] += 1
                    k += 1
        return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
