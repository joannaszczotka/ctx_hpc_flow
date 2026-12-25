"""Which regions change before the persistent endogenous events of each cortical area, per state?

Events of `scripts/detect_persistent_events.py`, grouped by the cortical area of the population that detected them. Per session, state
(W, N = within NREM UP states, R) and event area: onsets merged within MERGE_MS (the earliest), [onset - 500, onset + 100] ms inside the
state's stimulus-free stretches (NREM: [onset - 500, onset] inside one UP state of the detecting probe), >= MIN_EVENTS events.
Per unit of the session (>= MIN_HZ around those events, labelled divisions): spikes in [-200, 0) ms minus [-500, -300) ms, per event;
the mean relative to its baseline count, and two-sided Wilcoxon signed-rank p across events. Per event and candidate region (>= MIN_UNITS
units): the first 20 ms bin of two consecutive bins above (rise) the event's own baseline mean + K_SD x SD over [-300, 100) ms; rise
leader = the region crossing first.
Output (git-ignored): outputs/event_suspects_area/<session>_units.parquet (unit x state x event area) and _leaders.parquet.
Process name ctxflow_suspectarea:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_suspectarea -B \\
        scripts/event_suspects_by_area.py --workers 4 > outputs/event_suspects_area/run.log 2>&1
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

PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "event_suspects_area"))
MERGE_MS, MIN_EVENTS, MIN_HZ, MIN_UNITS, K_SD, BIN_L = 200, 10, 0.5, 5, 2.0, 20
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB"}
DIVS_OK = ("Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB")


def onsets(d, st, lo, hi, ups):
    d = d.sort_values("onset"); keep, out = [], []
    for r in d.itertuples():
        if keep and r.onset - keep[-1][0] < MERGE_MS / 1000: continue
        keep.append((r.onset, r.probe))
    for t, pr in keep:
        a, b = t - 0.5, t + 0.1; w = np.searchsorted(lo, a, side="right") - 1
        if w < 0 or b > hi[w]: continue
        if st == "N":
            if ups is None: continue
            u = ups[ups.probe == pr]
            if not ((u.lo <= a) & (u.hi >= t)).any(): continue
        out.append(t)
    return np.array(out)


def cnt(x, t, a_ms, b_ms):
    return np.searchsorted(x, t + b_ms / 1000) - np.searchsorted(x, t + a_ms / 1000)


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        P = pd.read_parquet(PE / f"{stem}.parquet"); P = P[P.kind == "event"]; upf = PE / f"{stem}_up.parquet"; ups = pd.read_parquet(upf) if upf.exists() else None
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True); reg = U.region.astype(str).replace(ALIAS).to_numpy(); div = U.division.astype(str).to_numpy()
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        cand = np.flatnonzero(np.isin(div, DIVS_OK))
        SP = {p: AP.spikes_for(s, e, p, [int(cids[u]) for u in cand if probes[u] == p]) for p in dict.fromkeys(probes[cand])}
        tr = {u: np.asarray(SP[probes[u]][int(cids[u])], float) for u in cand}
        ti = D.trial_info(s, e); urows, lrows = [], []
        edges = np.arange(-300, 101, BIN_L); nb = int(200 / BIN_L)
        for st in "WNR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo): continue
            for area, d in P[P.state == st].groupby("region"):
                t = onsets(d, st, lo, hi, ups)
                if len(t) < MIN_EVENTS: continue
                fr = {u: cnt(tr[u], t, -500, 100).sum() / (len(t) * 0.6) for u in cand}
                ok = [u for u in cand if fr[u] >= MIN_HZ]
                for u in ok:
                    pre, base = cnt(tr[u], t, -200, 0), cnt(tr[u], t, -500, -300); dl = pre - base
                    p = wilcoxon(dl).pvalue if np.any(dl != 0) else 1.0
                    urows.append(dict(session=stem, mouse=s, state=st, area=area, unit=int(u), region=reg[u], division=div[u], n_events=len(t),
                                      rel=float(dl.mean() / max(base.mean(), 1e-9)), p=float(p), sign=int(np.sign(dl.mean()))))
                regs = [r for r in np.unique(reg[ok]) if sum(reg[u] == r for u in ok) >= MIN_UNITS]
                cross = {}
                for r in regs:
                    us = [u for u in ok if reg[u] == r]
                    H = np.stack([sum(cnt(tr[u], t, a, a + BIN_L) for u in us) for a in edges[:-1]], 1)
                    Bb = np.stack([sum(cnt(tr[u], t, -500 + k * BIN_L, -500 + (k + 1) * BIN_L) for u in us) for k in range(nb)], 1)
                    thr = Bb.mean(1) + K_SD * np.maximum(Bb.std(1), 1.0); ab = H > thr[:, None]; two = ab[:, :-1] & ab[:, 1:]
                    first = np.where(two.any(1), np.argmax(two, 1), -1); cross[r] = np.where(first >= 0, edges[np.maximum(first, 0)], np.nan)
                for i in range(len(t)):
                    ct = {r: cross[r][i] for r in regs if np.isfinite(cross[r][i])}
                    if ct:
                        m = min(ct.values()); lead = sorted(r for r, v in ct.items() if v == m)
                        lrows.append(dict(session=stem, mouse=s, state=st, area=area, leaders=",".join(lead), n_crossing=len(ct), **{f"x_{r}": float(v) for r, v in ct.items()}))
        if not urows:
            return stem, "no area with enough events"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(urows).to_parquet(OUT / f"{stem}_units.parquet", index=False); pd.DataFrame(lrows).to_parquet(OUT / f"{stem}_leaders.parquet", index=False)
        return stem, f"ok ({pd.DataFrame(urows).groupby(['state', 'area']).ngroups} state x area sets, {time.time() - t0:.0f}s)"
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
