"""Is the slow hippocampal ramp before persistent endogenous events a theta state change? Wake and REM.

Events: the isolated events of `scripts/event_slow_ramps.py` (same onsets function: merged within 200 ms, nothing in the 2 s before,
[onset - 2 s, onset + 0.5 s] in stimulus-free stretches). Theta reference: the session's hippocampal scoring channel (flowccg.theta.load_hc,
100 Hz). Per event, over -2000..+500 ms: theta amplitude (5-10 Hz analytic envelope), delta amplitude (1-4 Hz) and instantaneous theta
frequency (phase derivative, smoothed over 100 ms); each window of WINS against the event's own BASE. CA1 (and DG): the units' summed spikes
per window against BASE, per event, relative to the session mean baseline count.
Per session the events are split at the median theta-amplitude change in the last 0.5 s; the CA1 change is given for both halves.
Output (git-ignored): outputs/event_theta_ramp/<session>.parquet (one row per event) and <session>_trace.parquet (mean traces).
Process name ctxflow_thetaramp:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_thetaramp -B \\
        scripts/event_theta_ramp.py --workers 4 > outputs/event_theta_ramp/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg import theta as TH                                           # noqa: E402
from event_slow_ramps import onsets, BASE, WINS, cnt                      # noqa: E402

PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "event_theta_ramp"))
MIN_EVENTS = 10


def one_session(stem):
    t0_ = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        t0, fs, x = TH.load_hc(s, e)
        th = TH.analytic(x, fs, (5.0, 10.0)); de = TH.analytic(x, fs, (1.0, 4.0))
        amp_t, amp_d = np.abs(th), np.abs(de)
        f_inst = uniform_filter1d(np.r_[np.diff(np.unwrap(np.angle(th))), 0.0] * fs / (2 * np.pi), int(round(0.1 * fs)))
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True); z = np.load(RUN / f"{stem}.npz")
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        hpc = {r: np.flatnonzero(U.region.to_numpy() == r) for r in ("CA1", "DG")}
        need = np.unique(np.concatenate([v for v in hpc.values()])) if any(len(v) for v in hpc.values()) else np.array([], int)
        SP = {p: AP.spikes_for(s, e, p, [int(cids[u]) for u in need if probes[u] == p]) for p in dict.fromkeys(probes[need])} if len(need) else {}
        tr = {u: np.asarray(SP[probes[u]][int(cids[u])], float) for u in need}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e); rows, traces = [], []
        lag = np.arange(int(-2.0 * fs), int(0.5 * fs)) / fs * 1000
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            t = onsets(P, st, lo, hi)
            if len(t) < MIN_EVENTS: continue
            idx = np.round((t - t0) * fs).astype(int)
            ok = (idx + int(-2.0 * fs) >= 0) & (idx + int(0.5 * fs) < len(x)); t, idx = t[ok], idx[ok]
            seg = idx[:, None] + np.arange(int(-2.0 * fs), int(0.5 * fs))[None, :]
            A, Dl, F = amp_t[seg], amp_d[seg], f_inst[seg]
            b = (lag >= BASE[0]) & (lag < BASE[1])
            rec = dict(session=[stem] * len(t), mouse=[s] * len(t), state=[st] * len(t), onset=t)
            for k, (a_, b_) in WINS.items():
                w = (lag >= a_) & (lag < b_)
                rec[f"theta {k}"] = A[:, w].mean(1) / A[:, b].mean(1) - 1
                rec[f"ratio {k}"] = (A[:, w].mean(1) / Dl[:, w].mean(1)) / (A[:, b].mean(1) / Dl[:, b].mean(1)) - 1
                rec[f"freq {k}"] = F[:, w].mean(1) - F[:, b].mean(1)
                for r, us in hpc.items():
                    if len(us) >= 3:
                        base = sum(cnt(tr[u], t, *BASE) for u in us); win = sum(cnt(tr[u], t, a_, b_) for u in us)
                        rec[f"{r} {k}"] = (win - base) / max(base.mean(), 1e-9)
            rows.append(pd.DataFrame(rec))
            traces.append(dict(session=stem, mouse=s, state=st, n=len(t), theta=(A.mean(0) / A[:, b].mean() - 1).tolist(),
                               freq=(F.mean(0) - F[:, b].mean()).tolist(), lag=lag.tolist()))
        if not rows:
            return stem, "no state with enough isolated events"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(rows, ignore_index=True).to_parquet(OUT / f"{stem}.parquet", index=False); pd.DataFrame(traces).to_parquet(OUT / f"{stem}_trace.parquet", index=False)
        return stem, f"ok ({sum(len(r) for r in rows)} events, CA1 units {len(hpc['CA1'])}, {time.time() - t0_:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists() and (RUN / f"{x}.npz").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
