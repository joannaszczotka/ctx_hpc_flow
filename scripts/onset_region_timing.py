"""When does each region rise around the onsets of persistent endogenous events?

Onsets: `scripts/detect_persistent_events.py` (outputs/persistent_events/), per session and state (W, N = within NREM UP states, R):
all populations' events, onsets within MERGE_MS merged (the earliest), kept when [onset - WIN_MS, onset + WIN_MS) lies inside the
state's stimulus-free stretches; the matched random onsets (controls) the same way.
Rates: every unit of the session, spikes in 10 ms bins from -WIN_MS to +WIN_MS around each onset, divided by the unit's mean rate
over the control onsets of that state (1 = as at random moments); units >= MIN_HZ there. Region trace = the mean over its units,
smoothed with a SG x 10 ms Gaussian; difference = events minus controls.
Rise: the difference minus its mean in BASE_WIN (the level just before the event, which in wake is often already raised); its peak
in PEAK_WIN; when the peak exceeds K_SD standard deviations of the difference in BASE_WIN, the rise time is the first bin before the
peak from which it stays at or above half the peak (half-max onset).
Output (git-ignored): outputs/onset_region_timing/<session>.parquet, one row per state and region (traces as lists, lag in ms).
Process name ctxflow_onset:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_onset -B \\
        scripts/onset_region_timing.py --workers 4 > outputs/onset_region_timing/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from spont_cosine import smooth                                           # noqa: E402

PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "onset_region_timing"))
WIN_MS, MERGE_MS, MIN_HZ, SG, K_SD, MIN_TR = 500, 200, 0.5, 2.0, 3.0, 5
BASE_WIN, PEAK_WIN = (-500, -300), (-200, 300)
LAG = np.arange(-WIN_MS, WIN_MS, 10) + 5                                  # bin centres (ms)


def onsets(d, lo, hi):
    t = np.sort(d.onset.to_numpy()); keep = []
    for x in t:
        if not keep or x - keep[-1] >= MERGE_MS / 1000: keep.append(x)
    t = np.array(keep); w = np.searchsorted(lo, t - WIN_MS / 1000, side="right") - 1
    ok = (w >= 0) & (t + WIN_MS / 1000 <= hi[np.clip(w, 0, len(hi) - 1)])
    return t[ok]


def psth(trains, t):
    """Mean spike count per 10 ms bin from -WIN_MS to +WIN_MS around the onsets t (overlapping windows allowed), units x bins."""
    edges = np.arange(-WIN_MS, WIN_MS + 5, 10) / 1000; out = np.zeros((len(trains), len(edges) - 1))
    for u, x in enumerate(trains):
        a, b = np.searchsorted(x, t + edges[0]), np.searchsorted(x, t + edges[-1])
        rel = np.concatenate([x[i:j] - t0 for i, j, t0 in zip(a, b, t)]) if len(t) else np.zeros(0)
        out[u] = np.histogram(rel, bins=edges)[0] / max(len(t), 1)
    return out


def rise(diff):
    b = (LAG >= BASE_WIN[0]) & (LAG < BASE_WIN[1]); pw = np.flatnonzero((LAG >= PEAK_WIN[0]) & (LAG <= PEAK_WIN[1]))
    diff = diff - diff[b].mean()                                            # the rise on top of the level just before the event
    p = pw[np.argmax(diff[pw])]; amp = diff[p]; sd = diff[b].std()
    if not np.isfinite(amp) or amp <= K_SD * max(sd, 1e-9):
        return np.nan, float(LAG[p]), float(amp), False
    j = p
    while j > 0 and diff[j - 1] >= amp / 2:
        j -= 1
    return float(LAG[j]), float(LAG[p]), float(amp), True


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        P = pd.read_parquet(PE / f"{stem}.parquet"); U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        ti = D.trial_info(s, e); rows = []
        reg = U.region.to_numpy(); div = U.division.to_numpy()
        for st in "WNR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo):
                continue
            te = onsets(P[(P.state == st) & (P.kind == "event")], lo, hi); tc = onsets(P[(P.state == st) & (P.kind == "control")], lo, hi)
            if min(len(te), len(tc)) < MIN_TR:
                continue
            Xe, Xc = psth(trains, te), psth(trains, tc)                    # units x bins, mean count per trial
            base = Xc.mean(1); ok = base / 0.01 >= MIN_HZ
            Re, Rc = Xe[ok] / base[ok, None], Xc[ok] / base[ok, None]
            for (r, d), k in pd.DataFrame(dict(r=reg[ok], d=div[ok])).groupby(["r", "d"]).indices.items():
                ye = smooth(Re[k].mean(0)[None], SG)[0]; yc = smooth(Rc[k].mean(0)[None], SG)[0]; diff = ye - yc
                rt, pt, amp, sig = rise(diff)
                rows.append(dict(session=stem, mouse=s, state=st, region=r, division=d, n_units=len(k), n_events=len(te), n_controls=len(tc),
                                 rise_ms=rt, peak_ms=pt, peak_amp=amp, significant=sig, trace_event=ye.tolist(), trace_ctrl=yc.tolist()))
        if not rows:
            return stem, "no state with events"
        OUT.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({df.region.nunique()} regions, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists() and (RUN / f"{x}.npz").exists() and not (OUT / f"{x}.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
