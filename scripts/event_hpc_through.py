"""Hippocampus through and after persistent endogenous events, wake and REM: does CA1/DG/CA3/SUB activity stay up for the whole event,
and does it dip once the event ends?

Events of `scripts/detect_persistent_events.py`, per session and state (W, R), isolated as in `scripts/event_slow_ramps.py` (onsets merged
within 200 ms, the earliest kept; nothing in the 4 s before; [onset - 2 s, onset + 0.5 s] inside the state's stimulus-free stretches).
The event ends at the latest offset among the events merged into it. Baseline: each event's own [-2.0, -1.5) s before onset.
Per hippocampal region (>= MIN_UNITS units >= 0.5 Hz around the events), summed over its units:
  onset-aligned trace, 50 ms bins over [-2, +2] s, relative to the baseline (events whose [onset - 2 s, onset + 2 s] is stimulus-free);
  offset-aligned trace, 50 ms bins over [-0.5, +1.5] s from the event's end, relative to the same pre-onset baseline, for events
  followed by >= POST_S s without another event onset and inside the stimulus-free stretch;
  per event: rate during [onset, end], and in [end, end + 0.5), [end + 0.5, end + 1.0), [end + 1.0, end + 1.5) s, each relative to
  the baseline rate (mean over events).
Output (git-ignored): outputs/event_hpc_through/<session>.parquet, one row per region x state. Process name ctxflow_hpcthrough:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_hpcthrough -B \\
        scripts/event_hpc_through.py --workers 4 > outputs/event_hpc_through/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from event_slow_ramps import BASE, MERGE_MS, ISO_MS, MIN_EVENTS, MIN_HZ, ALIAS, cnt  # noqa: E402

PE, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "fast_edges", "event_hpc_through"))
REGIONS, MIN_UNITS, POST_S = ("CA1", "DG", "CA3", "SUB"), 3, 1.5
ON_EDGES, OFF_EDGES = np.arange(-2000, 2001, 50), np.arange(-500, 1501, 50)
POST = {"during": None, "0-0.5 s after": (0.0, 0.5), "0.5-1.0 s after": (0.5, 1.0), "1.0-1.5 s after": (1.0, 1.5)}


def merged(P, st):
    d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); on, off = [], []
    for r in d.itertuples():
        if on and r.onset - on[-1] < MERGE_MS / 1000:
            off[-1] = max(off[-1], r.offset); continue
        on.append(r.onset); off.append(r.offset)
    return np.array(on), np.array(off)


def inside(lo, hi, a, b):
    w = np.searchsorted(lo, a, side="right") - 1
    return (w >= 0) & (b <= hi[np.clip(w, 0, len(hi) - 1)])


def psth(trains, t, edges_ms):
    H = np.zeros(len(edges_ms) - 1)
    for x in trains:
        a, b = np.searchsorted(x, t + edges_ms[0] / 1000), np.searchsorted(x, t + edges_ms[-1] / 1000)
        if len(t): H += np.histogram(np.concatenate([x[i:j] - t0 for i, j, t0 in zip(a, b, t)]) * 1000, bins=edges_ms)[0]
    return H


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        reg = U.region.astype(str).replace(ALIAS).to_numpy()
        need = np.flatnonzero(np.isin(reg, REGIONS))
        if not len(need):
            return stem, "no hippocampal unit"
        SP = {}
        for p, g in U.iloc[need].groupby("probe"):
            SP.update({(p, int(c)): v for c, v in AP.spikes_for(s, e, p, g.cluster_id.astype(int).tolist()).items()})
        tr = {u: np.asarray(SP[(U.probe[u], int(U.cluster_id[u]))], float) for u in need}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e); rows = []
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo):
                continue
            on, off = merged(P, st)
            if not len(on):
                continue
            nxt = np.r_[on[1:], np.inf]
            iso = ((on - np.r_[-np.inf, on[:-1]]) >= ISO_MS / 1000) & inside(lo, hi, on - 2.0, on + 0.5)
            t, end = on[iso], off[iso]
            if len(t) < MIN_EVENTS:
                continue
            full = inside(lo, hi, t - 2.0, t + 2.0)
            post = (nxt[iso] - end >= POST_S) & inside(lo, hi, t - 2.0, end + POST_S)
            keep = [u for u in need if cnt(tr[u], t, -2000, 500).sum() / (len(t) * 2.5) >= MIN_HZ]
            for r in REGIONS:
                us = [u for u in keep if reg[u] == r]
                if len(us) < MIN_UNITS:
                    continue
                X = [tr[u] for u in us]
                b_all = sum(cnt(x, t, *BASE) for x in X) / 0.5                     # baseline rate per event (spikes/s, summed)
                rec = dict(session=stem, mouse=s, state=st, region=r, n_units=len(us), n_events=len(t), n_full=int(full.sum()),
                           n_post=int(post.sum()), dur_median_ms=float(np.median(end - t) * 1000))
                if full.sum() >= MIN_EVENTS:
                    H = psth(X, t[full], ON_EDGES); b = b_all[full].mean() * 0.05
                    rec["trace_on"] = (H / full.sum() / b - 1).tolist() if b > 0 else None
                dur = np.maximum(end - t, 1e-3)
                during = sum(np.searchsorted(x, end) - np.searchsorted(x, t) for x in X) / dur
                rec["during"] = float(during.mean() / b_all.mean() - 1) if b_all.mean() > 0 else np.nan
                if post.sum() >= MIN_EVENTS:
                    tp, ep, bp = t[post], end[post], b_all[post].mean()
                    H = psth(X, ep, OFF_EDGES); rec["trace_off"] = (H / post.sum() / (bp * 0.05) - 1).tolist() if bp > 0 else None
                    rec["during_post_set"] = float((during[post]).mean() / bp - 1) if bp > 0 else np.nan
                    for k, w in POST.items():
                        if w is None: continue
                        c = sum(np.searchsorted(x, ep + w[1]) - np.searchsorted(x, ep + w[0]) for x in X) / (w[1] - w[0])
                        rec[k] = float(c.mean() / bp - 1) if bp > 0 else np.nan
                rows.append(rec)
        if not rows:
            return stem, "no region x state with enough events"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows); R.to_parquet(OUT / f"{stem}.parquet", index=False)
        return stem, f"ok ({R.groupby('state').region.apply(list).to_dict()}, {time.time() - t0:.0f}s)"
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
