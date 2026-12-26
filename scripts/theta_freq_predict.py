"""Does hippocampal theta frequency predict an upcoming persistent endogenous event beyond cortical (and CA1) activity? Wake and REM.

Per session and state (W, R), inside the state's stimulus-free stretches: theta from the hippocampal scoring channel (flowccg.theta.load_hc):
instantaneous theta frequency (5-10 Hz phase derivative, 100 ms running mean), theta amplitude (5-10 Hz envelope), delta amplitude (1-4 Hz
envelope); cortex signal = summed spikes of every isocortical unit firing >= MIN_HZ in the stretches (10 ms bins, Gaussian SD 25 ms,
z-scored over the stretches); CA1 signal likewise (>= MIN_UNITS units, else missing); events: onsets of
`scripts/detect_persistent_events.py`, merged within 200 ms (from the earliest onset to the latest offset).
Moments every 50 ms are kept when [t - 2 s, t + WIN_S] lies in one stretch, no event onset falls in the ISO_MS before t (the rule of
`scripts/event_slow_ramps.py`) and t is not inside an event. Per moment: level = mean over [t - 0.5 s, t), change = level minus the mean
over [t - 2.0 s, t - 1.5 s) (theta amplitude: log ratio), for theta frequency, theta amplitude and cortex; delta amplitude and CA1 levels;
time since the last event onset (log, capped at 60 s). Outcome: an event onset in (t, t + WIN_S].
`--fit`: per mouse and state, logistic regression of the outcome (covariates z-scored within session x state, session intercepts) with the
theta-frequency level or change and nested covariate sets; written to outputs/theta_freq_predict/fit.parquet.
Output (git-ignored): outputs/theta_freq_predict/<session>.parquet (one row per moment). Process name ctxflow_thetafreq:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_thetafreq -B \\
        scripts/theta_freq_predict.py --workers 4 > outputs/theta_freq_predict/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg import theta as TH                                           # noqa: E402
from event_slow_ramps import ISO_MS                                       # noqa: E402

PE, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "fast_edges", "theta_freq_predict"))
BIN, STEP, SD_S, WIN_S, HIST_S = 0.010, 0.050, 0.025, 0.5, 2.0
NOW, PREV = (-0.5, 0.0), (-2.0, -1.5)
MIN_UNITS, MIN_HZ, MERGE_S = 3, 0.5, 0.2


def pop_signal(trains, lo, hi):
    S = []
    for l, h in zip(lo, hi):
        e = np.arange(l, h + BIN / 2, BIN); c = np.zeros(len(e) - 1)
        for x in trains: c += np.histogram(x[(x >= l) & (x < h)], bins=e)[0]
        S.append(gaussian_filter1d(c, SD_S / BIN))
    allv = np.concatenate(S); mu, sd = allv.mean(), max(allv.std(), 1e-9)
    return [(s - mu) / sd for s in S]


def one_session(stem):
    t_start = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        ca1, ctx = np.flatnonzero(U.region.astype(str).to_numpy() == "CA1"), np.flatnonzero(U.division.astype(str).to_numpy() == "Isocortex")
        need = np.unique(np.r_[ca1, ctx]).astype(int); SP = {}
        for p, g in U.iloc[need].groupby("probe"):
            SP.update({(p, int(c)): v for c, v in AP.spikes_for(s, e, p, g.cluster_id.astype(int).tolist()).items()})
        tr = {u: np.asarray(SP[(U.probe[u], int(U.cluster_id[u]))], float) for u in need}
        th0, fs, xh = TH.load_hc(s, e)
        z = TH.analytic(xh, fs, (5.0, 10.0)); amp_t, amp_d = np.abs(z), np.abs(TH.analytic(xh, fs, (1.0, 4.0)))
        f_inst = uniform_filter1d(np.r_[np.diff(np.unwrap(np.angle(z))), 0.0] * fs / (2 * np.pi), int(round(0.1 * fs)))
        cum = {k: np.r_[0, np.cumsum(v)] for k, v in (("amp", amp_t), ("delta", amp_d), ("freq", f_inst))}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e); rows = []
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            dur = float(np.sum(hi - lo))
            rate = {u: sum(np.searchsorted(tr[u], h) - np.searchsorted(tr[u], l) for l, h in zip(lo, hi)) / dur for u in need}
            xu = [tr[u] for u in ctx if rate[u] >= MIN_HZ]; cu = [tr[u] for u in ca1 if rate[u] >= MIN_HZ]
            if len(xu) < MIN_UNITS: continue
            SX = pop_signal(xu, lo, hi); SC = pop_signal(cu, lo, hi) if len(cu) >= MIN_UNITS else None
            d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); on, off = [], []
            for r in d.itertuples():
                if on and r.onset - on[-1] < MERGE_S: off[-1] = max(off[-1], r.offset); continue
                on.append(r.onset); off.append(r.offset)
            on, off = np.array(on), np.array(off)
            if len(on) < 5: continue
            for k, (l, h) in enumerate(zip(lo, hi)):
                t = np.arange(l + HIST_S, h - WIN_S, STEP)
                if not len(t): continue
                i = np.searchsorted(on, t) - 1
                last_on = np.where(i >= 0, on[np.clip(i, 0, None)], -np.inf); last_off = np.where(i >= 0, off[np.clip(i, 0, None)], -np.inf)
                ok = (t - last_on >= ISO_MS / 1000) & (t > last_off); t, last_on = t[ok], last_on[ok]
                if not len(t): continue
                j = np.searchsorted(on, t, side="right"); nxt = np.where(j < len(on), on[np.clip(j, None, len(on) - 1)], np.inf)
                rec = {"t": t, "outcome": (nxt - t) <= WIN_S, "tsle": np.log(np.clip(t - last_on, ISO_MS / 1000, 60.0))}
                for name, sig in (("cortex", SX[k]), ("ca1", SC[k] if SC is not None else None)):
                    if sig is None: rec[name] = np.full(len(t), np.nan); rec[f"d_{name}"] = np.full(len(t), np.nan); continue
                    cs = np.r_[0, np.cumsum(sig)]
                    def wmean(a, b):
                        i0, i1 = ((t + a - l) / BIN).astype(int), ((t + b - l) / BIN).astype(int); return (cs[i1] - cs[i0]) / np.maximum(i1 - i0, 1)
                    rec[name] = wmean(*NOW); rec[f"d_{name}"] = rec[name] - wmean(*PREV)
                for key in ("freq", "amp", "delta"):
                    def tmean(a, b):
                        i0, i1 = np.round((t + a - th0) * fs).astype(int), np.round((t + b - th0) * fs).astype(int)
                        v = np.full(len(t), np.nan); g = (i0 >= 0) & (i1 < len(xh)) & (i1 > i0); v[g] = (cum[key][i1[g]] - cum[key][i0[g]]) / (i1[g] - i0[g]); return v
                    now, prev = tmean(*NOW), tmean(*PREV); rec[key] = now
                    rec[f"d_{key}"] = np.log(now / prev) if key == "amp" else now - prev
                rows.append(pd.DataFrame(rec).assign(session=stem, mouse=s, state=st, n_ctx=len(xu), n_ca1=len(cu)))
        if not rows:
            return stem, "no state with enough data"
        OUT.mkdir(parents=True, exist_ok=True); R = pd.concat(rows, ignore_index=True); R.to_parquet(OUT / f"{stem}.parquet", index=False)
        g = R.groupby("state").agg(n=("t", "size"), ev=("outcome", "mean"))
        return stem, "ok " + "; ".join(f"{st}: {int(r.n)} moments, outcome {100 * r.ev:.1f}%" for st, r in g.iterrows()) + f" ({time.time() - t_start:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def fit():
    import statsmodels.api as sm
    R = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("ANPIX*.parquet"))], ignore_index=True)
    R = R.dropna(subset=["freq", "d_freq", "amp", "d_amp", "delta", "cortex", "d_cortex"])
    cols = ["freq", "d_freq", "amp", "d_amp", "delta", "cortex", "d_cortex", "ca1", "d_ca1", "tsle"]
    for c in cols:
        R[c] = R.groupby(["session", "state"])[c].transform(lambda v: (v - v.mean()) / v.std() if v.std() > 0 else v * 0)
    R["outcome"] = R.outcome.astype(float)
    TH_ = ["amp", "delta", "tsle"]; CX = ["cortex", "d_cortex"]
    MODELS = {"freq | none": ["freq"], "freq | theta amp, delta": ["freq"] + TH_, "freq | + cortex": ["freq"] + TH_ + CX,
              "freq | + cortex + CA1": ["freq"] + TH_ + CX + ["ca1", "d_ca1"],
              "change | none": ["d_freq"], "change | level, theta amp, delta": ["d_freq", "freq", "d_amp"] + TH_,
              "change | + cortex": ["d_freq", "freq", "d_amp"] + TH_ + CX, "change | + cortex + CA1": ["d_freq", "freq", "d_amp"] + TH_ + CX + ["ca1", "d_ca1"],
              "cortex | theta": ["cortex", "d_cortex", "freq", "d_freq", "d_amp"] + TH_}
    rows = []
    for (m, st), g0 in R.groupby(["mouse", "state"]):
        for name, cs in MODELS.items():
            g = g0.dropna(subset=cs)
            if g.outcome.sum() < 10 or g.session.nunique() == 0: continue
            X = sm.add_constant(pd.concat([g[cs], pd.get_dummies(g.session, drop_first=True, dtype=float)], axis=1), has_constant="add")
            try:
                res = sm.Logit(g.outcome, X).fit(disp=0, maxiter=200)
                rows.append(dict(mouse=m, state=st, model=name, coef=float(res.params[cs[0]]), n=len(g), events=int(g.outcome.sum())))
            except Exception as ex:
                print("fit failed", m, st, name, ex)
    F = pd.DataFrame(rows); F.to_parquet(OUT / "fit.parquet", index=False); return F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default="")
    ap.add_argument("--fit", action="store_true"); a = ap.parse_args()
    if a.fit:
        fit(); return
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
