"""CP (dorsal striatum) and SNr unit by unit: firing across wake, NREM and REM, and around persistent endogenous events in each state.

Units: every CP and SNr unit of `outputs/fast_edges/<session>_units.parquet`.
States: stimulus-free stretches of W, N, R (flowccg.data.state_windows). Per unit and state: rate; CV2 (mean of 2|ISI(i+1) - ISI(i)| /
(ISI(i+1) + ISI(i)) over consecutive ISIs inside a stretch); in NREM, the rate inside and outside the UP states of the unit's probe
(outputs/persistent_events/<session>_up.parquet; the probe with most UP states when the unit's probe has none).
Events: onsets of `scripts/detect_persistent_events.py`, merged within 200 ms (the earliest, keeping its detecting area and probe), no other
onset in the ISO_MS before (the rule of `scripts/event_slow_ramps.py`), [onset - 0.5 s, onset + 0.8 s] inside the stretch; in NREM also
[onset - 0.5 s, onset] inside one UP state of the detecting probe. Per unit, state and window of WIN: rate relative to the baseline
window BASE and a two-sided Wilcoxon signed-rank p across events of the per-event rate difference (>= MIN_EVENTS events); PSTH in 10 ms
bins over [-0.5, +0.8) s (spikes/s, mean over events).
Output (git-ignored): outputs/cp_snr/<session>_units.parquet (unit x state) and <session>_psth.npz. Process name ctxflow_cpsnr:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_cpsnr -B \\
        scripts/cp_snr_states_events.py --workers 4 > outputs/cp_snr/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from event_slow_ramps import MERGE_MS, ISO_MS                             # noqa: E402

PE, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "fast_edges", "cp_snr"))
REGIONS, MIN_EVENTS = ("CP", "SNr"), 5
T0, T1, BIN = -0.5, 0.8, 0.010; EDGES = np.round(np.arange(T0, T1 + BIN / 2, BIN), 3)
BASE = (-0.5, -0.3)
WIN = {"pre -0.2-0 s": (-0.2, 0.0), "early 20-150 ms": (0.02, 0.15), "late 150-400 ms": (0.15, 0.4), "post 0.4-0.8 s": (0.4, 0.8)}


def in_intervals(x, lo, hi):
    k = np.searchsorted(lo, x, side="right") - 1
    return (k >= 0) & (x < hi[np.clip(k, 0, len(hi) - 1)])


def overlap(lo1, hi1, lo2, hi2):
    """Total duration of the overlap of two sets of sorted, non-overlapping intervals."""
    tot = 0.0
    for l, h in zip(lo1, hi1):
        i, j = np.searchsorted(hi2, l, side="right"), np.searchsorted(lo2, h, side="left")
        if j > i: tot += float(np.clip(np.minimum(hi2[i:j], h) - np.maximum(lo2[i:j], l), 0, None).sum())
    return tot


def cv2(x, lo, hi):
    vals = []
    for l, h in zip(lo, hi):
        isi = np.diff(x[(x >= l) & (x < h)])
        if len(isi) >= 2: vals.append(2 * np.abs(np.diff(isi)) / (isi[1:] + isi[:-1]))
    v = np.concatenate(vals) if vals else np.zeros(0)
    return float(v.mean()) if len(v) >= 20 else np.nan


def one_session(stem):
    t_start = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        units = np.flatnonzero(U.region.astype(str).isin(REGIONS).to_numpy())
        if not len(units):
            return stem, "no CP or SNr unit"
        SP = {}
        for p, g in U.iloc[units].groupby("probe"):
            SP.update({(p, int(c)): v for c, v in AP.spikes_for(s, e, p, g.cluster_id.astype(int).tolist()).items()})
        tr = {u: np.asarray(SP[(U.probe[u], int(U.cluster_id[u]))], float) for u in units}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e)
        upf = PE / f"{stem}_up.parquet"; UP = pd.read_parquet(upf) if upf.exists() else None
        rows, psth, keys = [], [], []
        for st in "WNR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            dur = float(np.sum(hi - lo))
            d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); ev = []
            for r in d.itertuples():
                if ev and r.onset - ev[-1][0] < MERGE_MS / 1000: continue
                ev.append((r.onset, r.probe))
            t = np.array([x[0] for x in ev]); pr = np.array([x[1] for x in ev], dtype=object)
            if len(t):
                ok = np.r_[True, np.diff(t) >= ISO_MS / 1000]
                w = np.searchsorted(lo, t + T0, side="right") - 1; ok &= (w >= 0) & (t + T1 <= hi[np.clip(w, 0, len(hi) - 1)])
                if st == "N":
                    if UP is None: ok[:] = False
                    else:
                        for k in np.flatnonzero(ok):
                            u_ = UP[UP.probe == pr[k]]; ok[k] = bool(((u_.lo <= t[k] + BASE[0]) & (u_.hi >= t[k])).any())
                t = t[ok]
            up_cache = {}
            for u in units:
                x = tr[u]; n_in = sum(np.searchsorted(x, h) - np.searchsorted(x, l) for l, h in zip(lo, hi))
                rec = dict(session=stem, mouse=s, state=st, unit=int(u), region=str(U.region[u]), probe=str(U.probe[u]),
                           rate=n_in / dur, cv2=cv2(x, lo, hi), n_events=len(t))
                if st == "N" and UP is not None and len(UP):
                    pk = U.probe[u] if (UP.probe == U.probe[u]).any() else UP.probe.value_counts().index[0]
                    if pk not in up_cache:
                        pu = UP[UP.probe == pk].sort_values("lo"); ul, uh = pu.lo.to_numpy(), pu.hi.to_numpy()
                        up_cache[pk] = (ul, uh, overlap(lo, hi, ul, uh))
                    ul, uh, up_dur = up_cache[pk]
                    xin = x[in_intervals(x, lo, hi)]; inup = in_intervals(xin, ul, uh)
                    rec["rate_up"] = inup.sum() / up_dur if up_dur > 0 else np.nan
                    rec["rate_down"] = (~inup).sum() / (dur - up_dur) if dur - up_dur > 0 else np.nan
                if len(t) >= MIN_EVENTS:
                    cb = (np.searchsorted(x, t + BASE[1]) - np.searchsorted(x, t + BASE[0])) / (BASE[1] - BASE[0])
                    for k, (a, b) in WIN.items():
                        r_ = (np.searchsorted(x, t + b) - np.searchsorted(x, t + a)) / (b - a); dl = r_ - cb
                        rec[f"rel {k}"] = float(r_.mean() / cb.mean() - 1) if cb.mean() > 0 else np.nan
                        rec[f"p {k}"] = float(wilcoxon(dl).pvalue) if np.any(dl != 0) else 1.0
                    a_, b_ = np.searchsorted(x, t + T0), np.searchsorted(x, t + T1)
                    rel = np.concatenate([x[i:j] - t0 for i, j, t0 in zip(a_, b_, t)]) if len(t) else np.zeros(0)
                    psth.append(np.histogram(rel, bins=EDGES)[0] / len(t) / BIN); keys.append((st, int(u)))
                rows.append(rec)
        OUT.mkdir(parents=True, exist_ok=True); R = pd.DataFrame(rows); R.to_parquet(OUT / f"{stem}_units.parquet", index=False)
        if psth:
            np.savez_compressed(OUT / f"{stem}_psth.npz", psth=np.array(psth, np.float32), state=np.array([k[0] for k in keys]),
                                unit=np.array([k[1] for k in keys]), edges=EDGES)
        ne = R.groupby("state").n_events.max().to_dict(); nu = R.groupby("region").unit.nunique().to_dict()
        return stem, f"ok (units {nu}, events {ne}, {time.time() - t_start:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists()
             and pd.read_parquet(FE / f"{x}_units.parquet").region.astype(str).isin(REGIONS).any()]
    print(f"{len(stems)} sessions with CP or SNr units", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
