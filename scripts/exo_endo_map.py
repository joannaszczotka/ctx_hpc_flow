"""Exogenous vs endogenous, side by side: one onset-locked pipeline for stimulus onsets (flash, click, puff) and persistent endogenous
event onsets, wake and REM.

Onsets, per session and state (W, R), conditions with >= MIN_TR onsets:
  flash / click / puff: trials of that stimulus labelled with the state in trial_info (stimuli followed by arousal carry their own
  label and are not used), with no other stimulus in [onset - 2 s, onset + 1.5 s];
  event: persistent endogenous events (outputs/persistent_events/), onsets merged within 200 ms (the earliest, keeping its detecting
  area), nothing in the 4 s before, [onset - 2 s, onset + 1.5 s] inside the state's stimulus-free stretches.
Everything below is computed identically for the four conditions. Spikes in [195, 220) ms after onset (the click/puff driver's
turn-off) are left out for every condition, and window durations are corrected for it. Baseline: [-2.0, -1.5) s before onset.
Units: every unit of the divisions in DIVS_OK firing >= MIN_HZ in the state's stimulus-free stretches (the same units for all
conditions of a state).
Per unit x state x condition: PSTH in 10 ms bins over [-2.0, +1.5) s (spikes/s, mean over onsets); for each window of WIN the rate
relative to the baseline rate and a two-sided Wilcoxon signed-rank p across onsets of the per-onset rate difference from baseline;
latency = centre of mass of the baseline-subtracted positive part of the smoothed PSTH (Gaussian, SD 20 ms) over [0, 300) ms.
Per region x state x condition (>= MIN_UNITS units, summed): the same windows; the smoothed population trace relative to baseline; its
peak and trough over [0, 300) ms and the half-rise (half-fall) time = the last bin before the peak (trough) still below half of it,
plus one bin, searched from -300 ms.
Per onset: each region's summed spikes in the baseline and every window (for later per-trial tests), the event's detecting area, and
hippocampal theta from the scoring channel (5-10 Hz envelope, theta/delta, instantaneous frequency) in the baseline and the pre-onset
windows (post-onset theta is not kept: evoked potentials carry theta-band power).
Output (git-ignored): outputs/exo_endo_map/<session>_units.parquet, _regions.parquet, _onsets.parquet, _theta.parquet, _psth.npz.
Process name ctxflow_exoendo:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_exoendo -B \\
        scripts/exo_endo_map.py --workers 4 > outputs/exo_endo_map/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg import theta as TH                                           # noqa: E402
from event_slow_ramps import MERGE_MS, ISO_MS, MIN_HZ, ALIAS, DIVS_OK     # noqa: E402

PE, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "fast_edges", "exo_endo_map"))
STIMS, CONDS, STATES = ("flash", "click", "puff"), ("flash", "click", "puff", "event"), ("W", "R")
MIN_TR, MIN_UNITS, PRE_S, POST_S = 5, 3, 2.0, 1.5
T0, T1, BIN = -2000, 1500, 10
EDGES = np.arange(T0, T1 + 1, BIN); LAG = EDGES[:-1] + BIN / 2
BASE, MASK, SD_BINS = (-2000, -1500), (195, 220), 2.0
WIN = {"resp 20-150 ms": (20, 150), "resp 0-100 ms": (0, 100), "resp 100-300 ms": (100, 300),
       "pre 1.5-1.0 s": (-1500, -1000), "pre 1.0-0.5 s": (-1000, -500), "pre 0.5-0 s": (-500, 0),
       "post 0.3-0.6 s": (300, 600), "post 0.6-1.0 s": (600, 1000), "post 1.0-1.5 s": (1000, 1500)}
MASKED = (EDGES[:-1] < MASK[1]) & (EDGES[1:] > MASK[0])
BASE_B, RESP_B, SEARCH_B = (LAG >= BASE[0]) & (LAG < BASE[1]), (LAG >= 0) & (LAG < 300), (LAG >= -300) & (LAG < 300)


def wcount(x, t, a, b):
    """Spikes per onset in [a, b) ms without the masked interval, and the effective duration (s)."""
    c = np.searchsorted(x, t + b / 1000) - np.searchsorted(x, t + a / 1000)
    lo, hi = max(a, MASK[0]), min(b, MASK[1])
    if hi > lo:
        c = c - (np.searchsorted(x, t + hi / 1000) - np.searchsorted(x, t + lo / 1000))
    return c, (b - a - max(hi - lo, 0)) / 1000


def hist(x, t):
    a, b = np.searchsorted(x, t + T0 / 1000), np.searchsorted(x, t + T1 / 1000)
    rel = np.concatenate([x[i:j] - t0 for i, j, t0 in zip(a, b, t)]) * 1000 if len(t) else np.zeros(0)
    return np.histogram(rel, bins=EDGES)[0].astype(float)


def smooth_rel(rate, base):
    """Masked bins bridged linearly, Gaussian-smoothed, relative to the baseline rate."""
    y = rate.copy(); i = np.flatnonzero(MASKED)
    y[i] = np.interp(LAG[i], LAG[~MASKED], y[~MASKED])
    return gaussian_filter1d(y, SD_BINS) / base - 1


def shape(y):
    """Peak / trough over [0, 300) ms of a relative trace and their half-rise / half-fall times (ms)."""
    out = {}
    for name, sgn in (("peak", 1), ("trough", -1)):
        z = sgn * y; k = np.flatnonzero(RESP_B)[np.argmax(z[RESP_B])]; v = z[k]
        out[name] = float(sgn * v); out[f"{name} ms"] = float(LAG[k]); out[f"half {name} ms"] = np.nan
        if v > 0:
            j = np.flatnonzero(SEARCH_B & (LAG <= LAG[k]))
            below = j[z[j] < v / 2]
            out[f"half {name} ms"] = float(LAG[below[-1]] + BIN) if len(below) else float(LAG[j[0]])
    return out


def com(rate, base):
    y = smooth_rel(rate, base) * base; w = np.clip(y, 0, None) * (RESP_B & ~MASKED)
    return float((w * LAG).sum() / w.sum()) if w.sum() > 0 else np.nan


def win_stats(c_base, counts):
    br = c_base / ((BASE[1] - BASE[0]) / 1000); rec = {}
    for k, (c, d) in counts.items():
        r = c / d; dl = r - br
        rec[f"rel {k}"] = float(r.mean() / br.mean() - 1) if br.mean() > 0 else np.nan
        rec[f"p {k}"] = float(wilcoxon(dl).pvalue) if np.any(dl != 0) else 1.0
    return rec


def inside(lo, hi, a, b):
    w = np.searchsorted(lo, a, side="right") - 1
    return (w >= 0) & (b <= hi[np.clip(w, 0, max(len(hi) - 1, 0))]) if len(lo) else np.zeros(len(a), bool)


def condition_onsets(ti, P, st):
    lo, hi = D.state_windows(ti, st); out = {}
    allstim = np.sort(ti.ephys_time.to_numpy(float))
    for stim in STIMS:
        t = np.sort(ti[(ti.state == st) & (ti.stimulus == stim)].ephys_time.to_numpy(float))
        i = np.searchsorted(allstim, t)
        prev = np.where(i > 0, allstim[np.clip(i - 1, 0, None)], -np.inf)
        nxt = np.where(i + 1 < len(allstim), allstim[np.clip(i + 1, None, len(allstim) - 1)], np.inf)
        t = t[(t - prev >= PRE_S) & (nxt - t >= POST_S)]
        if len(t) >= MIN_TR: out[stim] = (t, None)
    d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); on, area = [], []
    for r in d.itertuples():
        if on and r.onset - on[-1] < MERGE_MS / 1000: continue
        on.append(r.onset); area.append(r.region)
    on, area = np.array(on), np.array(area, dtype=object)
    if len(on):
        ok = np.r_[True, np.diff(on) >= ISO_MS / 1000] & inside(lo, hi, on - PRE_S, on + POST_S)
        if ok.sum() >= MIN_TR: out["event"] = (on[ok], area[ok])
    return out, lo, hi


def one_session(stem):
    t_start = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        reg = U.region.astype(str).replace(ALIAS).to_numpy(); div = U.division.astype(str).to_numpy()
        cand = np.flatnonzero(np.isin(div, DIVS_OK))
        SP = {}
        for p, g in U.iloc[cand].groupby("probe"):
            SP.update({(p, int(c)): v for c, v in AP.spikes_for(s, e, p, g.cluster_id.astype(int).tolist()).items()})
        tr = {u: np.asarray(SP[(U.probe[u], int(U.cluster_id[u]))], float) for u in cand}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e)
        try:
            th0, fs, xh = TH.load_hc(s, e)
            z = TH.analytic(xh, fs, (5.0, 10.0)); amp_t, amp_d = np.abs(z), np.abs(TH.analytic(xh, fs, (1.0, 4.0)))
            f_inst = uniform_filter1d(np.r_[np.diff(np.unwrap(np.angle(z))), 0.0] * fs / (2 * np.pi), int(round(0.1 * fs)))
        except Exception:
            th0 = None
        pos = {u: i for i, u in enumerate(cand)}
        keys = [(st, c) for st in STATES for c in CONDS]; PS = np.full((len(cand), len(keys), len(LAG)), np.nan, np.float32)
        urows, rrows, orows, trows = [], [], [], []
        for st in STATES:
            conds, lo, hi = condition_onsets(ti, P, st)
            if not conds:
                continue
            dur = float(np.sum(hi - lo)) if len(lo) else 0.0
            if dur >= 30:                                                    # state rate: stimulus-free stretches, else around onsets
                rate = {u: sum(np.searchsorted(tr[u], h) - np.searchsorted(tr[u], l) for l, h in zip(lo, hi)) / dur for u in cand}
            else:
                allt = np.concatenate([v[0] for v in conds.values()]); dd = len(allt) * (PRE_S + POST_S)
                rate = {u: wcount(tr[u], allt, T0, T1)[0].sum() / dd for u in cand}
            units = [u for u in cand if rate[u] >= MIN_HZ]
            for cond, (t, area) in conds.items():
                ki = keys.index((st, cond)); n = len(t)
                regc = {}                                                    # region -> summed hist, base counts, window counts
                for u in units:
                    x = tr[u]; H = hist(x, t); cb, _ = wcount(x, t, *BASE)
                    cw = {k: wcount(x, t, a, b) for k, (a, b) in WIN.items()}
                    rate_psth = H / n / (BIN / 1000); rate_psth[MASKED] = np.nan; PS[pos[u], ki] = rate_psth
                    base_rate = cb.mean() / 0.5
                    rec = dict(session=stem, mouse=s, state=st, cond=cond, unit=int(u), region=reg[u], division=div[u],
                               layer=str(U.layer[u]) if "layer" in U else "", rate=float(rate[u]), n_onsets=n, base_rate=float(base_rate))
                    rec.update(win_stats(cb, cw))
                    rec["com ms"] = com(np.nan_to_num(rate_psth), base_rate) if base_rate > 0 else np.nan
                    urows.append(rec)
                    g = regc.setdefault(reg[u], dict(H=np.zeros(len(LAG)), cb=np.zeros(n), cw={k: [np.zeros(n), d] for k, (_, d) in cw.items()}, n=0, div=div[u]))
                    g["H"] += H; g["cb"] += cb; g["n"] += 1
                    for k, (c, d) in cw.items(): g["cw"][k][0] += c
                for r, g in regc.items():
                    if g["n"] < MIN_UNITS: continue
                    cw = {k: (v[0], v[1]) for k, v in g["cw"].items()}; base_rate = g["cb"].mean() / 0.5
                    rec = dict(session=stem, mouse=s, state=st, cond=cond, region=r, division=g["div"], n_units=g["n"], n_onsets=n)
                    rec.update(win_stats(g["cb"], cw))
                    if base_rate > 0:
                        y = smooth_rel(g["H"] / n / (BIN / 1000), base_rate); rec.update(shape(y)); rec["trace"] = y.astype(np.float32).tolist()
                    rrows.append(rec)
                    o = pd.DataFrame({"onset": t, "c base": g["cb"], **{f"c {k}": v[0] for k, v in g["cw"].items()}})
                    orows.append(o.assign(session=stem, mouse=s, state=st, cond=cond, region=r, n_units=g["n"],
                                          area=area if area is not None else ""))
                if th0 is not None:                                          # theta per onset, baseline and pre-onset windows only
                    idx = np.round((t - th0) * fs).astype(int); off = np.arange(int(T0 / 1000 * fs), 0)
                    ok = (idx + off[0] >= 0) & (idx < len(xh))
                    if ok.sum():
                        seg = idx[ok, None] + off[None, :]; lg = off / fs * 1000
                        A, Dl, F = amp_t[seg], amp_d[seg], f_inst[seg]; b = (lg >= BASE[0]) & (lg < BASE[1])
                        rec = dict(onset=t[ok], theta_base=A[:, b].mean(1), ratio_base=A[:, b].mean(1) / Dl[:, b].mean(1), freq_base=F[:, b].mean(1))
                        for k, (a_, b_) in WIN.items():
                            if b_ > 0: continue
                            w = (lg >= a_) & (lg < b_)
                            rec[f"theta {k}"] = A[:, w].mean(1) / A[:, b].mean(1) - 1
                            rec[f"ratio {k}"] = (A[:, w].mean(1) / Dl[:, w].mean(1)) / (A[:, b].mean(1) / Dl[:, b].mean(1)) - 1
                            rec[f"freq {k}"] = F[:, w].mean(1) - F[:, b].mean(1)
                        trows.append(pd.DataFrame(rec).assign(session=stem, mouse=s, state=st, cond=cond,
                                                              area=area[ok] if area is not None else ""))
        if not urows:
            return stem, "no condition with enough onsets"
        OUT.mkdir(parents=True, exist_ok=True)
        UR = pd.DataFrame(urows); UR.to_parquet(OUT / f"{stem}_units.parquet", index=False)
        pd.DataFrame(rrows).to_parquet(OUT / f"{stem}_regions.parquet", index=False)
        pd.concat(orows, ignore_index=True).to_parquet(OUT / f"{stem}_onsets.parquet", index=False)
        if trows: pd.concat(trows, ignore_index=True).to_parquet(OUT / f"{stem}_theta.parquet", index=False)
        np.savez_compressed(OUT / f"{stem}_psth.npz", psth=PS, unit=cand, region=reg[cand].astype(str), division=div[cand].astype(str),
                            keys=np.array([f"{a}|{b}" for a, b in keys]), lag=LAG)
        n = UR.groupby(["state", "cond"]).n_onsets.max().to_dict()
        return stem, f"ok (onsets {n}, theta {'yes' if th0 is not None else 'no'}, {time.time() - t_start:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
