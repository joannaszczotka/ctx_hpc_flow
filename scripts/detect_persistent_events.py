"""Persistent endogenous events: sustained co-activation of a cortical population, the event set of the event-locked analyses.

Populations: one cortical area on one probe, units firing >= 1 Hz in wake and in REM, >= 8 units, every unit used (the populations of
`scripts/detect_endogenous_events.py`, outputs/endogenous_events_all/*_units.parquet).
Where: stimulus-free stretches (between same-state stimuli, 2 s margins). Wake (W) and REM (R): the whole stretches. NREM (N): its
UP states only, found from ALL cortical units on the population's probe: silences of their pooled spikes of at least max(GAP_MS,
K_RATE expected spikes) are OFF periods, the stretches between them UP states (>= MIN_UP_MS); so NREM events are sustained
elevations beyond the UP state's own activity.
Signal: spikes in 10 ms bins, each unit smoothed with a SG_P x 10 ms Gaussian within each stretch; at each bin the mean over units of
(rate - the unit's mean in that state), divided by the population's mean rate in the state.
Threshold: the PCT_P percentile of the same signal with each unit's series circularly shifted by its own random amount (rate and
autocorrelation kept, alignment broken), over the whole state.
Event: a stretch above the threshold lasting >= MIN_DUR_MS, gaps < MERGE_MS merged, starting >= GUARD_MS after the start of its
stretch and ending before its end. Onset = the first bin above the threshold (time zero of the event-locked analyses); offset,
duration, peak time and peak height stored.
Control moments: as many per population and state as events, onsets drawn uniformly from the same stretches with the same guard, at
least SEP_MS from any event (onset - SEP_MS .. offset + SEP_MS excluded).
Output (git-ignored): outputs/persistent_events/<session>.parquet (one row per event or control) and <session>_up.parquet (NREM UP
states per probe). Process name ctxflow_pevents:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_pevents -B \\
        scripts/detect_persistent_events.py --workers 4 > outputs/persistent_events/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg.upstates import off_periods                                  # noqa: E402
from spont_cosine import smooth                                           # noqa: E402

OUT, EV = ROOT / "outputs" / "persistent_events", ROOT / "outputs" / "endogenous_events_all"
BIN, SG_P, PCT_P, MIN_DUR_MS, MERGE_MS, GUARD_MS, SEP_MS = 0.010, 5.0, 99.0, 200, 50, 200, 400
GAP_MS, K_RATE, MIN_UP_MS = 50, 5.0, 150


def up_states(trains, lo, hi):
    """UP states inside the NREM stretches from the pooled spikes of all cortical units."""
    pool = np.sort(np.concatenate([t[(t >= lo.min()) & (t < hi.max())] for t in trains]))
    rate = sum(int(np.sum((pool >= l) & (pool < h))) for l, h in zip(lo, hi)) / max(float(np.sum(hi - lo)), 1e-9)
    gap = max(GAP_MS / 1000, K_RATE / max(rate, 1e-9))
    ds, de, dw = off_periods(pool, lo, hi, gap)
    ul, uh = [], []
    for i, (l, h) in enumerate(zip(lo, hi)):
        cuts = np.sort(np.c_[ds[dw == i], de[dw == i]].ravel()) if np.any(dw == i) else np.zeros(0)
        e_ = np.r_[l, cuts, h]; ul += list(e_[0:-1:2]); uh += list(e_[1::2])
    ul, uh = np.array(ul), np.array(uh); k = (uh - ul) >= MIN_UP_MS / 1000
    return ul[k], uh[k], gap


def detect(trains, lo, hi, rng):
    """Events and controls of one population in one state's stretches."""
    X = [np.stack([np.histogram(t, bins=np.arange(l, h + BIN / 2, BIN))[0] for t in trains]).astype(float) for l, h in zip(lo, hi)]
    keep = [x.shape[1] >= 2 * int(GUARD_MS / 10) + int(MIN_DUR_MS / 10) for x in X]
    if not any(keep):
        return None
    mean = np.concatenate(X, 1).mean(1, keepdims=True); mr = max(float(mean.mean()), 1e-12)
    S = [smooth(x, SG_P) for x in X]; sig = [((s_ - mean).mean(0) / mr) for s_ in S]
    A = np.concatenate(S, 1) - mean; n = A.shape[1]
    thr = float(np.percentile(np.stack([np.roll(a, int(rng.integers(n))) for a in A]).mean(0) / mr, PCT_P))
    g, md, mg, sep = int(GUARD_MS / 10), int(MIN_DUR_MS / 10), int(MERGE_MS / 10), int(SEP_MS / 10)
    ev, ctl = [], []
    for w, (c, ok) in enumerate(zip(sig, keep)):
        if not ok:
            continue
        above = c > thr; k = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0])); runs = []
        for a, b in zip(k[::2], k[1::2]):
            if runs and a - runs[-1][1] < mg: runs[-1][1] = b
            else: runs.append([a, b])
        excl = np.zeros(len(c), bool)
        for a, b in runs:
            excl[max(a - sep, 0):min(b + sep, len(c))] = True
            if b - a >= md and a >= g and b < len(c):
                p = a + int(np.argmax(c[a:b]))
                ev.append(dict(onset=lo[w] + a * BIN, offset=lo[w] + b * BIN, dur_ms=(b - a) * 10, peak_t=lo[w] + p * BIN,
                               peak=float(c[p]), stretch=w))
        cand = np.flatnonzero(~excl); cand = cand[(cand >= g) & (cand < len(c) - md)]
        ctl += [(w, int(i)) for i in cand]
    if ev and ctl:
        pick = rng.choice(len(ctl), size=min(len(ev), len(ctl)), replace=False)
        ctl = [dict(onset=lo[ctl[i][0]] + ctl[i][1] * BIN, offset=np.nan, dur_ms=np.nan, peak_t=np.nan, peak=np.nan, stretch=ctl[i][0]) for i in pick]
    else:
        ctl = []
    return ev, ctl, thr


def one_session(stem):
    t0 = time.time()
    try:
        import all_pairs as AP
        s, e = stem.split("_"); U = pd.read_parquet(EV / f"{stem}_units.parquet"); U = U[U.role == "all"]
        UT = pd.read_parquet(ROOT / "outputs" / "slow_edges" / f"{stem}_units.parquet"); C = UT[UT.division == "Isocortex"]
        ti = D.trial_info(s, e); rng = np.random.default_rng(zlib.crc32(stem.encode()))
        EP0 = {st: D.state_windows(ti, st) for st in "WNR"}; EP0 = {k: v for k, v in EP0.items() if len(v[0])}
        rows, ups, UPS = [], [], {}
        for (rg, pr), u in U.groupby(["region", "probe"]):
            EP = dict(EP0)
            if "N" in EP:
                if pr not in UPS:                                           # UP states of this probe, from all its cortical units
                    g = C[C.probe == pr]; sp = AP.spikes_for(s, e, pr, g.cluster_id.tolist())
                    UPS[pr] = up_states([np.asarray(sp[int(c)], float) for c in g.cluster_id], *EP0["N"])
                    ups.append(pd.DataFrame(dict(probe=pr, lo=UPS[pr][0], hi=UPS[pr][1], gap_s=UPS[pr][2])))
                EP["N"] = UPS[pr][:2]
            sp = AP.spikes_for(s, e, pr, u.cluster_id.tolist()); trains = [np.asarray(sp[int(c)], float) for c in u.cluster_id]
            for st, (lo, hi) in EP.items():
                r = detect(trains, lo, hi, rng)
                if r is None:
                    continue
                ev, ctl, thr = r
                for kind, recs in (("event", ev), ("control", ctl)):
                    for d in recs:
                        rows.append(dict(session=stem, mouse=s, region=rg, probe=pr, n_units=len(trains), state=st, kind=kind, thr=thr,
                                         state_s=float(np.sum(hi - lo)), **d))
        if not rows:
            return stem, "no events"
        OUT.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        if ups:
            pd.concat(ups, ignore_index=True).to_parquet(OUT / f"{stem}_up.parquet", index=False)
        ne = df[df.kind == "event"].groupby("state").size().to_dict()
        return stem, f"ok ({df.groupby(['region', 'probe']).ngroups} populations, events {ne}, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.name.replace("_units.parquet", "") for f in sorted(EV.glob("*_units.parquet")) if a.only in f.name]
    stems = [x for x in stems if not (OUT / f"{x}.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
