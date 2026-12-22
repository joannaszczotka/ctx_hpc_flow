"""Can a single spontaneous cortical event be told from a matched random moment by what came before it?

The triggered averages of scripts/event_drivers.py answer whether a population rises before events ON AVERAGE. A mean rise of a
tenth of a baseline spread is equally consistent with a small nudge before every event and with a burst before one event in
twenty, and only the second would be a trigger. This script asks the single-event question directly.

Events are those of scripts/spont_cosine.py, detected from a random half of each region x probe cell's cortical units. For every
event, and for an equal number of CONTROL times drawn from the same epochs at least GUARD_MS from any event and from each other,
the spikes of each held-out population are counted in the window WIN_MS before the moment. The score for that population is the
area under the ROC curve for telling events from controls - 0.5 if the population says nothing about whether an event is coming,
1.0 if it is a perfect predictor - together with the fraction of events caught at a 5 and 10 per cent false-alarm rate, which is
the number a trigger would have to be good at. The held-out half of the cortical cell itself is scored the same way and is the
ceiling: it is part of the event by construction.
Reported per division, per thalamic unit (with region, so classes can be formed afterwards) and per state, with event counts
matched across states so that no state is scored on more events than another.
Output (git-ignored): outputs/event_predict/<session>.parquet, long format.
Process name ctxflow_evpred:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_evpred -B \\
        scripts/event_predict.py --workers 8 > outputs/event_predict/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t                                        # noqa: E402
from spont_cosine import smooth, find_peaks, MAXBINS                      # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "event_predict"
DET_BIN_MS, SMOOTH_MS, SEP_MS, NULL_PCT = 10, 20, 300, 99.9
WINS = {"pre_60_10": (-60, -10), "pre_150_10": (-150, -10), "pre_300_10": (-300, -10), "at_event": (-10, 20)}
GUARD_MS, OFFSET_S, OFFSET_TRIES = 400, (1.0, 3.0), 40
MIN_U, MIN_CELL_U, MIN_EV, MAX_EV, MIN_HZ = 5, 10, 30, 1500, 1.0
# Pooling more units raises the AUC whatever the physiology, so a division of 150 units would beat one of 15 for that reason
# alone. Each division is therefore ALSO scored on MATCH_K units drawn at random, averaged over MATCH_REP draws, which is what
# makes the divisions comparable with each other.
MATCH_K, MATCH_REP = 15, 20
CONDS = ("W", "Nup", "R")


def auc(x, y):
    """Area under the ROC curve for separating x from y, by rank sum; ties count as half."""
    n, m = len(x), len(y)
    if n == 0 or m == 0: return np.nan
    r = stats_rankdata(np.concatenate([x, y]))
    return (r[:n].sum() - n * (n + 1) / 2) / (n * m)


def stats_rankdata(a):
    o = np.argsort(a, kind="stable"); r = np.empty(len(a), float); r[o] = np.arange(1, len(a) + 1)
    s = np.sort(a); i = 0                                                   # average the ranks of ties
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        if j > i:
            m = (i + j + 2) / 2.0
            r[np.isin(a, s[i])] = m
        i = j + 1
    return r


def counts_in(train, T, a_s, b_s):
    lo = np.searchsorted(train, T + a_s); hi = np.searchsorted(train, T + b_s)
    return (hi - lo).astype(float)


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet")
        div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if "R" not in EP or "W" not in EP: return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.flatnonzero(np.all([rate[c] >= MIN_HZ for c in EP], axis=0))
        cells = {}
        for u in active[div[active] == "Isocortex"]:
            cells.setdefault((str(reg[u]), str(probes[u])), []).append(u)
        cells = {k: np.array(v) for k, v in cells.items() if len(v) >= 2 * MIN_CELL_U}
        if not cells: return stem, "no region x probe cell with enough cortical units"
        bs, sg = DET_BIN_MS / 1000, SMOOTH_MS / DET_BIN_MS
        sep, guard = int(SEP_MS / DET_BIN_MS), int(GUARD_MS / DET_BIN_MS)
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        for (rg, pr), uu in cells.items():
            perm = rng.permutation(len(uu)); A = uu[perm[: len(uu) // 2]]; B = uu[perm[len(uu) // 2:]]
            held = np.array([u for u in active if u not in set(A.tolist())])
            dlab = np.where(np.isin(held, B), "Isocortex(held out)", div[held])
            tA = [train[u] for u in A]
            tg = np.concatenate(tA); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
            o = np.argsort(tg, kind="stable"); tg, ug = tg[o], ug[o]
            EV = {}
            for cond, (lo, hi) in EP.items():
                X, eid, tmid = binned_t(tg, ug, len(A), lo, hi, bs, MAXBINS)
                if X is None or X.shape[1] < 400: continue
                R_ = smooth(X, sg); Dd = R_ - R_.mean(1, keepdims=True); mr = max(R_.mean(1).mean(), 1e-12)
                co = Dd.mean(0) / mr
                Dn = np.stack([np.roll(Dd[i], int(rng.integers(Dd.shape[1]))) for i in range(len(A))])
                thr = float(np.percentile(Dn.mean(0) / mr, NULL_PCT))
                cand = find_peaks(np.where(co > 0, co, -np.inf), eid, sep, guard)
                cand = cand[(cand >= guard) & (eid[cand] == eid[np.maximum(cand - guard, 0)])]
                pk = cand[co[cand] >= thr]
                ok = np.ones(len(tmid), bool)                                # a usable moment: away from every event,
                for q in pk: ok[max(q - guard, 0): q + guard] = False        # with its window inside one epoch
                ok[:guard] = False; ok[-guard:] = False
                for k in range(1, len(eid)):
                    if eid[k] != eid[k - 1]: ok[max(k - guard, 0): k + guard] = False
                EV[cond] = (pk, co[pk], ok, tmid, eid)
            nev = min((len(v[0]) for v in EV.values()), default=0)
            if nev < MIN_EV: continue
            nev = min(nev, MAX_EV)
            for cond, (pk_all, h_all, ok, tmid, eid) in EV.items():
                sel = np.sort(pk_all[np.argsort(-h_all)[:nev]])
                # each control sits OFFSET_S either side of its own event, in the same epoch and clear of every event
                lo_o, hi_o = int(OFFSET_S[0] / bs), int(OFFSET_S[1] / bs)
                keep, ctl = [], []
                for q in sel:
                    for _ in range(OFFSET_TRIES):
                        c_ = q + int(rng.choice([-1, 1])) * int(rng.integers(lo_o, hi_o + 1))
                        if 0 <= c_ < len(ok) and ok[c_] and eid[c_] == eid[q]:
                            keep.append(q); ctl.append(c_); break
                if len(keep) < MIN_EV: continue
                T, Tc = tmid[np.array(keep)], tmid[np.array(ctl)]
                for wnm, (a_ms, b_ms) in WINS.items():
                    a_s, b_s = a_ms / 1000, b_ms / 1000
                    POP = {}
                    for i, u in enumerate(held):
                        ce = counts_in(train[u], T, a_s, b_s); cc = counts_in(train[u], Tc, a_s, b_s)
                        d_ = dlab[i]; POP.setdefault(d_, [np.zeros(len(T)), np.zeros(len(Tc)), 0])
                        POP[d_][0] += ce; POP[d_][1] += cc; POP[d_][2] += 1
                        if d_ == "TH":
                            rows.append(dict(session=stem, subject=s, region_cell=rg, probe=pr, cond=cond, window=wnm,
                                             level="unit", division=d_, region=str(reg[u]), n_events=len(T),
                                             n_units=1, auc=float(auc(ce, cc)), auc_matched=np.nan))
                    for d_, (ce, cc, n_) in POP.items():
                        if n_ < MIN_U: continue
                        a_auc = auc(ce, cc)
                        thr5, thr10 = np.percentile(cc, 95), np.percentile(cc, 90)
                        km = np.nan
                        if n_ >= MATCH_K:                                   # the same score on a fixed number of units
                            idx = np.flatnonzero(dlab == d_)
                            aa = []
                            for _ in range(MATCH_REP):
                                take = rng.choice(idx, MATCH_K, replace=False)
                                e_ = np.zeros(len(T)); c2 = np.zeros(len(Tc))
                                for u2 in take:
                                    e_ += counts_in(train[held[u2]], T, a_s, b_s); c2 += counts_in(train[held[u2]], Tc, a_s, b_s)
                                aa.append(auc(e_, c2))
                            km = float(np.mean(aa))
                        rows.append(dict(session=stem, subject=s, region_cell=rg, probe=pr, cond=cond, window=wnm,
                                         level="division", division=d_, region="", n_events=len(T), n_units=n_,
                                         auc=float(a_auc), auc_matched=km,
                                         hit_at_5=float(np.mean(ce > thr5)), hit_at_10=float(np.mean(ce > thr10))))
        if not rows: return stem, "no cell had enough events in every state"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(cells)} cells, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if a.force or not (OUT / f"{f.stem}.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
