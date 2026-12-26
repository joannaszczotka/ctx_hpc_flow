"""Does the hippocampus start ramping before the cortical population that detects the event? Ramp timing, each region scaled to its own size.

Events: persistent endogenous events (`scripts/detect_persistent_events.py`), per session and state (W, R), onsets merged within 200 ms
(the earliest, keeping its detecting population = one cortical area on one probe), no other onset in the ISO_MS before (the rule of
`scripts/event_slow_ramps.py`), [onset - 2 s, onset + 0.5 s] inside the state's stimulus-free stretches.
Groups per event: the detecting population (its units in outputs/endogenous_events_all, role "all"); other cortex (isocortical units firing
>= MIN_HZ in the stretches, not in the detecting population); CA1, DG, CA3, midbrain (all units), MRN, SC deep/intermediate, SNr,
thalamus (all units) (>= MIN_UNITS units firing >= MIN_HZ). Spikes in 10 ms bins over
[-2.0, +0.5) s from onset, two weightings: population sum (summed spikes per unit) and unit average (each unit's counts divided by its
mean baseline count, then averaged over units).
Per session, state, group and weighting: the mean trace over events and the number of events (a mouse's traces are the event-weighted mean
over its sessions in `--summary`). Ramp timing per mouse, on each region's own scale: baseline b = mean over [-2.0, -1.5) s, reference
r = mean over REF (ending before the detecting population's own rising edge); fraction reached = (window mean - b) / (r - b) for
[-1.5, -1.0) and [-1.0, -0.5) s; half-rise time = start of the last run at or above half of r - b before REF ends (100 ms trailing mean).
Output (git-ignored): outputs/onset_timing/<session>.parquet. Process name ctxflow_onsettiming:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_onsettiming -B \\
        scripts/onset_timing_ca1_ctx.py --workers 4 > outputs/onset_timing/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from event_slow_ramps import MERGE_MS, ISO_MS                             # noqa: E402

PE, FE, EV, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "fast_edges", "endogenous_events_all", "onset_timing"))
T0, T1, BIN = -2.0, 0.5, 0.010; EDGES = np.round(np.arange(T0, T1 + BIN / 2, BIN), 3); LAG = EDGES[:-1] + BIN / 2
BASE, REF, WINS = (-2.0, -1.5), (-0.5, -0.2), {"1.5-1.0 s": (-1.5, -1.0), "1.0-0.5 s": (-1.0, -0.5)}
MIN_UNITS, MIN_HZ, MIN_EVENTS = 3, 0.5, 5
HPC = ("CA1", "DG", "CA3")
SCM = {"SCig", "SCiw", "SCdg", "SCdw", "SCm"}
GROUPS = {"CA1": lambda r, d: r == "CA1", "DG": lambda r, d: r == "DG", "CA3": lambda r, d: r == "CA3",
          "midbrain": lambda r, d: d == "MB", "MRN": lambda r, d: r == "MRN", "SC deep/int": lambda r, d: r in SCM,
          "SNr": lambda r, d: r == "SNr", "thalamus": lambda r, d: d == "TH"}


def counts(x, t):
    """(n_events, n_bins) spike counts around onsets t."""
    out = np.zeros((len(t), len(LAG)))
    a, b = np.searchsorted(x, t + T0), np.searchsorted(x, t + T1)
    for k, (i, j) in enumerate(zip(a, b)):
        if j > i: out[k] = np.histogram(x[i:j] - t[k], bins=EDGES)[0]
    return out


def traces(trains, t):
    """Population-sum and unit-average traces (mean over events) for one group of units over onsets t."""
    bmask = (LAG >= BASE[0]) & (LAG < BASE[1]); S = np.zeros(len(LAG)); A = np.zeros(len(LAG)); n = 0
    for x in trains:
        C = counts(x, t); m = C.mean(0); S += m
        bb = m[bmask].mean()
        if bb > 0: A += m / bb; n += 1
    return S / max(len(trains), 1), (A / n if n else np.full(len(LAG), np.nan))


def one_session(stem):
    t_start = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        reg, div = U.region.astype(str).to_numpy(), U.division.astype(str).to_numpy()
        pop = pd.read_parquet(EV / f"{stem}_units.parquet"); pop = pop[pop.role == "all"].drop_duplicates(["region", "probe", "unit_probe", "cluster_id"])
        key = {(p, int(c)): u for u, (p, c) in enumerate(zip(U.probe.astype(str), U.cluster_id.astype(int)))}
        members = {(r, p): [key[(up, int(c))] for up, c in zip(g.unit_probe.astype(str), g.cluster_id) if (up, int(c)) in key]
                   for (r, p), g in pop.groupby(["region", "probe"])}
        need = np.unique(np.r_[np.flatnonzero(np.isin(reg, HPC)), np.flatnonzero(np.isin(div, ("Isocortex", "MB", "TH"))),
                               [u for v in members.values() for u in v]]).astype(int)
        SP = {}
        for p, g in U.iloc[need].groupby("probe"):
            SP.update({(p, int(c)): v for c, v in AP.spikes_for(s, e, p, g.cluster_id.astype(int).tolist()).items()})
        tr = {u: np.asarray(SP[(U.probe[u], int(U.cluster_id[u]))], float) for u in need}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e); rows = []
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            dur = float(np.sum(hi - lo))
            rate = {u: sum(np.searchsorted(tr[u], h) - np.searchsorted(tr[u], l) for l, h in zip(lo, hi)) / dur for u in need}
            d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); ev = []
            for r in d.itertuples():
                if ev and r.onset - ev[-1][0] < MERGE_MS / 1000: continue
                ev.append((r.onset, r.region, r.probe))
            if not ev: continue
            on = np.array([x[0] for x in ev]); iso = np.r_[True, np.diff(on) >= ISO_MS / 1000]
            w = np.searchsorted(lo, on + T0, side="right") - 1
            ok = iso & (w >= 0) & (on + T1 <= hi[np.clip(w, 0, len(hi) - 1)])
            ev = [x for x, k in zip(ev, ok) if k]
            if len(ev) < MIN_EVENTS: continue
            t_all = np.array([x[0] for x in ev])
            for g, f in GROUPS.items():
                us = [u for u in need if f(reg[u], div[u]) and rate[u] >= MIN_HZ]
                if len(us) < MIN_UNITS: continue
                S_, A_ = traces([tr[u] for u in us], t_all)
                rows.append(dict(session=stem, mouse=s, state=st, group=g, n_events=len(t_all), n_units=len(us), pop_sum=S_.tolist(), unit_avg=A_.tolist()))
            det_S, det_A, oth_S, oth_A, n_det, n_oth, n_ev = 0, 0, 0, 0, [], [], 0
            ctx = [u for u in need if div[u] == "Isocortex" and rate[u] >= MIN_HZ]
            for (area, probe), grp in pd.DataFrame(ev, columns=["t", "area", "probe"]).groupby(["area", "probe"]):
                mem = members.get((area, probe), [])
                if len(mem) < 8: continue
                t = grp.t.to_numpy(); oth = [u for u in ctx if u not in set(mem)]
                S_, A_ = traces([tr[u] for u in mem], t); det_S = det_S + S_ * len(t); det_A = det_A + A_ * len(t); n_det.append(len(mem))
                if len(oth) >= MIN_UNITS:
                    S2, A2 = traces([tr[u] for u in oth], t); oth_S = oth_S + S2 * len(t); oth_A = oth_A + A2 * len(t); n_oth.append(len(oth))
                n_ev += len(t)
            if n_ev >= MIN_EVENTS:
                rows.append(dict(session=stem, mouse=s, state=st, group="detecting cortex", n_events=n_ev, n_units=int(np.median(n_det)),
                                 pop_sum=(det_S / n_ev).tolist(), unit_avg=(det_A / n_ev).tolist()))
                if n_oth:
                    rows.append(dict(session=stem, mouse=s, state=st, group="other cortex", n_events=n_ev, n_units=int(np.median(n_oth)),
                                     pop_sum=(oth_S / n_ev).tolist(), unit_avg=(oth_A / n_ev).tolist()))
        if not rows:
            return stem, "no state with enough events"
        OUT.mkdir(parents=True, exist_ok=True); R = pd.DataFrame(rows); R.to_parquet(OUT / f"{stem}.parquet", index=False)
        return stem, f"ok ({R.groupby('state').group.apply(list).to_dict()}, {time.time() - t_start:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def timing(y):
    """Fractions reached and half-rise time of one trace on its own scale; NaN when it does not rise into REF."""
    b = y[(LAG >= BASE[0]) & (LAG < BASE[1])].mean(); r = y[(LAG >= REF[0]) & (LAG < REF[1])].mean(); rise = r - b
    out = {"rise": rise / b if b > 0 else np.nan}
    if not (rise > 0): return {**out, **{f"frac {k}": np.nan for k in WINS}, "half ms": np.nan}
    for k, (a_, b_) in WINS.items(): out[f"frac {k}"] = (y[(LAG >= a_) & (LAG < b_)].mean() - b) / rise
    z = (np.convolve(y, np.ones(10) / 10)[:len(y)] - b) / rise                # 100 ms trailing mean, own scale
    sel = np.flatnonzero((LAG >= -1.5) & (LAG < REF[1])); below = sel[z[sel] < 0.5]
    out["half ms"] = float(LAG[below[-1]] + BIN) * 1000 if len(below) else -1500.0
    return out


def summary():
    from scipy.stats import wilcoxon
    R = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("ANPIX*.parquet"))], ignore_index=True)
    rows = []
    for (m, st, g), d in R.groupby(["mouse", "state", "group"]):
        wts = d.n_events.to_numpy(float)
        for wgt in ("pop_sum", "unit_avg"):
            Y = np.vstack(d[wgt].to_numpy()); y = (Y * wts[:, None]).sum(0) / wts.sum()
            rows.append(dict(mouse=m, state=st, group=g, weighting=wgt, events=int(wts.sum()), **timing(y)))
    T = pd.DataFrame(rows); T.to_parquet(OUT / "timing.parquet", index=False)
    for st in "WR":
        print(f"=== {'Wake' if st == 'W' else 'REM'}")
        for wgt in ("unit_avg", "pop_sum"):
            x = T[(T.state == st) & (T.weighting == wgt)]; ref = x[x.group == "detecting cortex"].set_index("mouse")
            print(f"  [{wgt}] detecting cortex: rise {ref.rise.median():+.3f}, half-rise {ref['half ms'].median():.0f} ms, "
                  f"fraction reached at 1.0-0.5 s {ref['frac 1.0-0.5 s'].median():.2f} ({ref['half ms'].notna().sum()} mice)")
            for g in ("CA1", "DG", "CA3", "other cortex"):
                o = x[x.group == g].set_index("mouse"); ix = o.index.intersection(ref.index)
                dh = (o.loc[ix, "half ms"] - ref.loc[ix, "half ms"]).dropna()
                df = (o.loc[ix, "frac 1.0-0.5 s"] - ref.loc[ix, "frac 1.0-0.5 s"]).dropna()
                if len(dh) < 3: continue
                ph = wilcoxon(dh).pvalue if len(dh) >= 5 and np.any(dh != 0) else np.nan
                pf = wilcoxon(df).pvalue if len(df) >= 5 else np.nan
                print(f"     {g:13s} rise {o.loc[ix, 'rise'].median():+.3f} | half-rise {o.loc[ix, 'half ms'].median():.0f} ms, minus cortex {dh.median():+.0f} ms "
                      f"(earlier in {int((dh < 0).sum())}/{len(dh)}, p={ph:.3f}) | fraction at 1.0-0.5 s {o.loc[ix, 'frac 1.0-0.5 s'].median():.2f}, "
                      f"minus cortex {df.median():+.2f} (higher in {int((df > 0).sum())}/{len(df)}, p={pf:.3f})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default="")
    ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    if a.summary:
        summary(); return
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists() and (EV / f"{x}_units.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
