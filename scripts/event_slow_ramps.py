"""Slow pre-onset changes: does any region start rising (or dipping) up to 1.5 s before persistent endogenous events? Wake and REM.

Events of `scripts/detect_persistent_events.py`, per session and state (W, R): all populations' events, onsets within MERGE_MS merged (the
earliest); isolated events only (no other merged onset in the ISO_MS before), with [onset - 2000, onset + 500] ms inside the state's
stimulus-free stretches. No random moments: every unit and region is compared with its own activity in BASE (ms before onset).
Unit: spikes in each window of WINS minus spikes in BASE (equal lengths), per event; two-sided Wilcoxon signed-rank across events; the
mean change relative to the baseline count. Region (>= MIN_UNITS units): the mean over its units of the same relative change per window,
and its population trace in 50 ms bins from -2000 to +500 ms relative to its BASE mean.
Output (git-ignored): outputs/event_slow_ramps/<session>_units.parquet and <session>_regions.parquet. Process name ctxflow_slowramp:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_slowramp -B \\
        scripts/event_slow_ramps.py --workers 4 > outputs/event_slow_ramps/run.log 2>&1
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

PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "event_slow_ramps"))
MERGE_MS, ISO_MS, MIN_EVENTS, MIN_HZ, MIN_UNITS = 200, 4000, 10, 0.5, 3
BASE = (-2000, -1500); WINS = {"1.5-1.0 s": (-1500, -1000), "1.0-0.5 s": (-1000, -500), "0.5-0 s": (-500, 0)}
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB"}
DIVS_OK = ("Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB")
EDGES = np.arange(-2000, 501, 50)


def onsets(P, st, lo, hi):
    t = np.sort(P[(P.kind == "event") & (P.state == st)].onset.to_numpy()); keep = []
    for x in t:
        if not keep or x - keep[-1] >= MERGE_MS / 1000: keep.append(x)
    t = np.array(keep)
    if not len(t): return t
    prev = np.r_[-np.inf, t[:-1]]; iso = (t - prev) >= ISO_MS / 1000                  # nothing in the ISO_MS before
    w = np.searchsorted(lo, t - 2.0, side="right") - 1
    ok = iso & (w >= 0) & (t + 0.5 <= hi[np.clip(w, 0, len(hi) - 1)])
    return t[ok]


def cnt(x, t, a_ms, b_ms):
    return np.searchsorted(x, t + b_ms / 1000) - np.searchsorted(x, t + a_ms / 1000)


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        P = pd.read_parquet(PE / f"{stem}.parquet"); U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        reg = U.region.astype(str).replace(ALIAS).to_numpy(); div = U.division.astype(str).to_numpy()
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        cand = np.flatnonzero(np.isin(div, DIVS_OK))
        SP = {p: AP.spikes_for(s, e, p, [int(cids[u]) for u in cand if probes[u] == p]) for p in dict.fromkeys(probes[cand])}
        tr = {u: np.asarray(SP[probes[u]][int(cids[u])], float) for u in cand}
        ti = D.trial_info(s, e); urows, rrows = [], []
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            t = onsets(P, st, lo, hi)
            if len(t) < MIN_EVENTS: continue
            ok = [u for u in cand if cnt(tr[u], t, -2000, 500).sum() / (len(t) * 2.5) >= MIN_HZ]
            rel_u = {}
            for u in ok:
                base = cnt(tr[u], t, *BASE); rec = dict(session=stem, mouse=s, state=st, unit=int(u), region=reg[u], division=div[u], n_events=len(t))
                for k, (a, b) in WINS.items():
                    dl = cnt(tr[u], t, a, b) - base
                    rec[f"rel {k}"] = float(dl.mean() / max(base.mean(), 1e-9)); rec[f"p {k}"] = float(wilcoxon(dl).pvalue) if np.any(dl != 0) else 1.0
                urows.append(rec); rel_u[u] = rec
            for r in np.unique(reg[ok]):
                us = [u for u in ok if reg[u] == r]
                if len(us) < MIN_UNITS: continue
                H = np.zeros(len(EDGES) - 1)
                for u in us:
                    x = tr[u]; a_, b_ = np.searchsorted(x, t - 2.0), np.searchsorted(x, t + 0.5)
                    H += np.histogram(np.concatenate([x[i:j] - t0_ for i, j, t0_ in zip(a_, b_, t)]) * 1000, bins=EDGES)[0]
                b = H[:10].mean()
                rrows.append(dict(session=stem, mouse=s, state=st, region=r, division=div[us[0]], n_units=len(us), n_events=len(t),
                                  **{f"rel {k}": float(np.mean([rel_u[u][f"rel {k}"] for u in us])) for k in WINS},
                                  trace=(H / b - 1).tolist() if b > 0 else [np.nan] * len(H)))
        if not urows:
            return stem, "no state with enough isolated events"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(urows).to_parquet(OUT / f"{stem}_units.parquet", index=False); pd.DataFrame(rrows).to_parquet(OUT / f"{stem}_regions.parquet", index=False)
        ne = pd.DataFrame(urows).groupby("state").n_events.max().to_dict()
        return stem, f"ok (isolated events {ne}, {time.time() - t0:.0f}s)"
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
