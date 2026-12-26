"""Which regions rise before persistent endogenous events beyond what the hippocampal theta change predicts? Wake and REM.

Events: the isolated events of `scripts/event_slow_ramps.py` (merged within 200 ms, nothing in the 4 s before, [onset - 2 s, onset + 0.5 s]
in stimulus-free stretches); per event the theta-amplitude and theta-frequency changes of `scripts/event_theta_ramp.py` (hippocampal
scoring channel; each window against the event's own BASE). Per region (>= MIN_UNITS units >= MIN_HZ around the events): the region's
summed spikes in each window of WINS minus in BASE, per event, relative to its mean baseline count. Per session, region, state and window:
ordinary least squares of that change on the event's theta-amplitude and theta-frequency changes (standardised); the intercept is the
region's change on an event with no theta change (beyond theta); also the raw mean change and the slopes.
Output (git-ignored): outputs/event_beyond_theta/<session>.parquet. Process name ctxflow_beyondtheta:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_beyondtheta -B \\
        scripts/event_beyond_theta.py --workers 4 > outputs/event_beyond_theta/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from event_slow_ramps import onsets, BASE, WINS, cnt, ALIAS, DIVS_OK      # noqa: E402

PE, RUN, FE, TR, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "event_theta_ramp", "event_beyond_theta"))
MIN_UNITS, MIN_HZ, MIN_EVENTS = 3, 0.5, 10


def ols(y, X):
    """Intercept, its standard error, and slopes of y ~ 1 + X (columns of X standardised)."""
    Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    A = np.c_[np.ones(len(y)), Xs + X.mean(0) / np.where(X.std(0) > 0, X.std(0), 1.0)]   # intercept at zero theta change
    beta, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ beta; dof = max(len(y) - A.shape[1], 1)
    cov = np.linalg.pinv(A.T @ A) * (res @ res / dof)
    return float(beta[0]), float(np.sqrt(max(cov[0, 0], 0))), beta[1:]


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        th = pd.read_parquet(TR / f"{stem}.parquet")
        P = pd.read_parquet(PE / f"{stem}.parquet"); U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        reg = U.region.astype(str).replace(ALIAS).to_numpy(); div = U.division.astype(str).to_numpy()
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        cand = np.flatnonzero(np.isin(div, DIVS_OK))
        SP = {p: AP.spikes_for(s, e, p, [int(cids[u]) for u in cand if probes[u] == p]) for p in dict.fromkeys(probes[cand])}
        tr = {u: np.asarray(SP[probes[u]][int(cids[u])], float) for u in cand}
        ti = D.trial_info(s, e); rows = []
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            t = onsets(P, st, lo, hi); h = th[th.state == st].set_index("onset")
            t = np.array([x for x in t if np.any(np.isclose(h.index.to_numpy(), x, atol=1e-6))])
            if len(t) < MIN_EVENTS: continue
            H = h.loc[[h.index[np.argmin(np.abs(h.index.to_numpy() - x))] for x in t]]
            ok = [u for u in cand if cnt(tr[u], t, -2000, 500).sum() / (len(t) * 2.5) >= MIN_HZ]
            for r in np.unique(reg[ok]):
                us = [u for u in ok if reg[u] == r]
                if len(us) < MIN_UNITS: continue
                base = sum(cnt(tr[u], t, *BASE) for u in us).astype(float); mb = max(base.mean(), 1e-9)
                for k, (a, b) in WINS.items():
                    y = (sum(cnt(tr[u], t, a, b) for u in us) - base) / mb
                    X = np.c_[H[f"theta {k}"].to_numpy(), H[f"freq {k}"].to_numpy()]
                    good = np.isfinite(X).all(1) & np.isfinite(y)
                    if good.sum() < MIN_EVENTS: continue
                    ic, se, sl = ols(y[good], X[good])
                    rows.append(dict(session=stem, mouse=s, state=st, region=r, division=div[us[0]], n_units=len(us), n_events=int(good.sum()), window=k,
                                     raw=float(y[good].mean()), beyond=ic, beyond_se=se, slope_theta=float(sl[0]), slope_freq=float(sl[1])))
        if not rows:
            return stem, "no state with enough events"
        OUT.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({df.region.nunique()} regions, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(TR.glob("*.parquet")) if not f.stem.endswith("_trace") and a.only in f.stem]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
