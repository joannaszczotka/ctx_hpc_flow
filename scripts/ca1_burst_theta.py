"""Do CA1 population bursts make a persistent endogenous event more likely when hippocampal theta is held fixed? Wake and REM.

Per session and state (W, R), inside the state's stimulus-free stretches, 10 ms grid:
  CA1 signal: summed spikes of the CA1 units (>= MIN_UNITS units firing >= MIN_HZ in the stretches), Gaussian SD 25 ms, z-scored over
  the stretches; cortex signal: the same from every isocortical unit firing >= MIN_HZ; theta: the hippocampal scoring channel
  (flowccg.theta.load_hc), 5-10 Hz envelope (theta amplitude), 1-4 Hz envelope (delta amplitude), instantaneous theta frequency
  (phase derivative, 100 ms running mean);
  events: onsets of `scripts/detect_persistent_events.py` in the state, merged within 200 ms (from the earliest onset to the latest offset).
Moments every 50 ms are kept when [t - ISO_S, t + WIN_S] lies in one stimulus-free stretch, no event onset falls in [t - ISO_S, t) and t is
not inside an event. Per moment, over [t - 0.5 s, t): burst = the CA1 signal exceeded Z_BURST; CA1 = its mean; theta amplitude, theta
frequency, delta amplitude and cortex = their means; time since the last event onset (log, capped at 60 s). Outcome: an event onset in
(t, t + WIN_S]. Ripples (outputs/ripples, sessions passing their QC): whether a ripple peak falls within 50 ms of a burst crossing.
Output (git-ignored): outputs/ca1_burst_theta/<session>.parquet (one row per moment); the per-mouse logistic models are fitted by
`--fit` (covariates z-scored within session x state) and written to outputs/ca1_burst_theta/fit.parquet.
Process name ctxflow_ca1burst:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_ca1burst -B \\
        scripts/ca1_burst_theta.py --workers 4 > outputs/ca1_burst_theta/run.log 2>&1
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

PE, FE, RIP, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "fast_edges", "ripples", "ca1_burst_theta"))
BIN, STEP, SD_S, Z_BURST, ISO_S, WIN_S, PRE_S = 0.010, 0.050, 0.025, 2.5, 2.0, 0.5, 0.5
MIN_UNITS, MIN_HZ, MERGE_S = 3, 0.5, 0.2


def pop_signal(trains, lo, hi):
    """Per stretch: (bin edges start, z-scored smoothed summed rate); z over all stretches."""
    S = []
    for l, h in zip(lo, hi):
        e = np.arange(l, h + BIN / 2, BIN); c = np.zeros(len(e) - 1)
        for x in trains: c += np.histogram(x[(x >= l) & (x < h)], bins=e)[0]
        S.append(gaussian_filter1d(c, SD_S / BIN))
    allv = np.concatenate(S) if S else np.zeros(1); mu, sd = allv.mean(), max(allv.std(), 1e-9)
    return [(s - mu) / sd for s in S]


def one_session(stem):
    t_start = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        ca1, ctx = np.flatnonzero(U.region.astype(str).to_numpy() == "CA1"), np.flatnonzero(U.division.astype(str).to_numpy() == "Isocortex")
        if len(ca1) < MIN_UNITS:
            return stem, "fewer than 3 CA1 units"
        need = np.unique(np.r_[ca1, ctx]).astype(int); SP = {}
        for p, g in U.iloc[need].groupby("probe"):
            SP.update({(p, int(c)): v for c, v in AP.spikes_for(s, e, p, g.cluster_id.astype(int).tolist()).items()})
        tr = {u: np.asarray(SP[(U.probe[u], int(U.cluster_id[u]))], float) for u in need}
        th0, fs, xh = TH.load_hc(s, e)
        z = TH.analytic(xh, fs, (5.0, 10.0)); amp_t, amp_d = np.abs(z), np.abs(TH.analytic(xh, fs, (1.0, 4.0)))
        f_inst = uniform_filter1d(np.r_[np.diff(np.unwrap(np.angle(z))), 0.0] * fs / (2 * np.pi), int(round(0.1 * fs)))
        cum = {k: np.r_[0, np.cumsum(v)] for k, v in (("theta", amp_t), ("delta", amp_d), ("freq", f_inst))}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e)
        rp = RIP / f"{stem}_ripples.npz"; rip = None
        if rp.exists():
            zr = np.load(rp, allow_pickle=True)
            if bool(zr["qc_pass"]): rip = np.sort(zr["events"][:, 0])
        rows = []
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            dur = float(np.sum(hi - lo))
            rate = {u: sum(np.searchsorted(tr[u], h) - np.searchsorted(tr[u], l) for l, h in zip(lo, hi)) / dur for u in need}
            cu = [tr[u] for u in ca1 if rate[u] >= MIN_HZ]; xu = [tr[u] for u in ctx if rate[u] >= MIN_HZ]
            if len(cu) < MIN_UNITS or len(xu) < MIN_UNITS: continue
            SC, SX = pop_signal(cu, lo, hi), pop_signal(xu, lo, hi)
            d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); on, off = [], []
            for r in d.itertuples():
                if on and r.onset - on[-1] < MERGE_S: off[-1] = max(off[-1], r.offset); continue
                on.append(r.onset); off.append(r.offset)
            on, off = np.array(on), np.array(off)
            if len(on) < 5: continue
            for k, (l, h) in enumerate(zip(lo, hi)):
                t = np.arange(l + ISO_S, h - WIN_S, STEP)
                if not len(t): continue
                i = np.searchsorted(on, t) - 1                                   # last onset before t
                last_on = np.where(i >= 0, on[np.clip(i, 0, None)], -np.inf); last_off = np.where(i >= 0, off[np.clip(i, 0, None)], -np.inf)
                ok = (t - last_on >= ISO_S) & (t > last_off)
                t = t[ok]; last_on = last_on[ok]
                if not len(t): continue
                j = np.searchsorted(on, t, side="right"); nxt = np.where(j < len(on), on[np.clip(j, None, len(on) - 1)], np.inf)
                b1 = ((t - l) / BIN).astype(int); b0 = b1 - int(PRE_S / BIN)
                ca, cx = SC[k], SX[k]
                cs_c, cs_x = np.r_[0, np.cumsum(ca)], np.r_[0, np.cumsum(cx)]
                mx = np.array([ca[a:b].max() for a, b in zip(b0, b1)])
                i1 = np.round((t - th0) * fs).astype(int); i0 = i1 - int(round(PRE_S * fs)); good = (i0 >= 0) & (i1 < len(xh))
                n_ = i1 - i0
                rec = pd.DataFrame(dict(t=t, burst=mx > Z_BURST, ca1=(cs_c[b1] - cs_c[b0]) / (b1 - b0), cortex=(cs_x[b1] - cs_x[b0]) / (b1 - b0),
                                        tsle=np.log(np.clip(t - last_on, ISO_S, 60.0)), outcome=(nxt - t) <= WIN_S))
                for key in ("theta", "delta", "freq"):
                    v = np.full(len(t), np.nan); v[good] = (cum[key][i1[good]] - cum[key][i0[good]]) / n_[good]; rec[key] = v
                if rip is not None:
                    cross = np.zeros(len(t), bool)
                    for q in np.flatnonzero(rec.burst.to_numpy()):
                        a, b = b0[q], b1[q]; w = np.flatnonzero(ca[a:b] > Z_BURST)
                        tc = l + (a + w[0]) * BIN; m = np.searchsorted(rip, tc)
                        cross[q] = any(abs(rip[c] - tc) <= 0.05 for c in (m - 1, m) if 0 <= c < len(rip))
                    rec["ripple"] = cross
                rows.append(rec.assign(session=stem, mouse=s, state=st, n_ca1=len(cu), n_ctx=len(xu)))
        if not rows:
            return stem, "no state with enough data"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.concat(rows, ignore_index=True); R.to_parquet(OUT / f"{stem}.parquet", index=False)
        g = R.groupby("state").agg(n=("t", "size"), bursts=("burst", "mean"), events=("outcome", "mean"))
        return stem, "ok " + "; ".join(f"{st}: {int(r.n)} moments, burst {100 * r.bursts:.1f}%, outcome {100 * r.events:.1f}%" for st, r in g.iterrows()) + f" ({time.time() - t_start:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def fit():
    import statsmodels.api as sm
    R = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("*.parquet")) if f.stem != "fit"], ignore_index=True)
    R = R.dropna(subset=["theta", "delta", "freq"])
    for c in ("ca1", "cortex", "theta", "delta", "freq", "tsle"):
        R[c] = R.groupby(["session", "state"])[c].transform(lambda v: (v - v.mean()) / v.std() if v.std() > 0 else v * 0)
    R["burst"] = R.burst.astype(float); R["outcome"] = R.outcome.astype(float)
    MODELS = {"burst | none": ["burst"], "burst | theta": ["burst", "theta", "freq", "delta", "tsle"],
              "burst | theta + cortex": ["burst", "theta", "freq", "delta", "tsle", "cortex"],
              "ca1 | none": ["ca1"], "ca1 | theta": ["ca1", "theta", "freq", "delta", "tsle"],
              "ca1 | theta + cortex": ["ca1", "theta", "freq", "delta", "tsle", "cortex"]}
    rows = []
    for (m, st), g in R.groupby(["mouse", "state"]):
        if g.outcome.sum() < 10 or g.burst.sum() < 10: continue
        X0 = pd.get_dummies(g.session, drop_first=True, dtype=float)              # session intercepts
        for name, cols in MODELS.items():
            X = sm.add_constant(pd.concat([g[cols], X0], axis=1), has_constant="add")
            try:
                res = sm.Logit(g.outcome, X).fit(disp=0, maxiter=200)
                rows.append(dict(mouse=m, state=st, model=name, coef=float(res.params[cols[0]]), se=float(res.bse[cols[0]]),
                                 n=len(g), events=int(g.outcome.sum()), p_burst=float(g.loc[g.burst == 1, "outcome"].mean()),
                                 p_noburst=float(g.loc[g.burst == 0, "outcome"].mean()),
                                 ripple_share=float(g.loc[g.burst == 1, "ripple"].mean()) if "ripple" in g and g.ripple.notna().any() else np.nan))
            except Exception as ex:
                print("fit failed", m, st, name, ex)
    F = pd.DataFrame(rows); F.to_parquet(OUT / "fit.parquet", index=False); return F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default="")
    ap.add_argument("--fit", action="store_true"); a = ap.parse_args()
    if a.fit:
        F = fit(); print(F.groupby(["state", "model"]).coef.median()); return
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
