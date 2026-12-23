"""Where do endogenous events start: inside the population (leader neurons), or in another cortical area first?

A. LEADER NEURONS. For every population and fold of `scripts/detect_endogenous_events.py`, on its HELD-OUT units: each unit's
   latency around the events, the centre of mass of its firing above its own baseline (BASE_MS) in COM_MS. Reliability of
   the order: the events are split into two random halves N_SPLIT times and the units' latencies correlated between halves
   (Spearman, units with >= MIN_SPK spikes in the window in both halves); the same on the control moments is the null, and in
   wake also on a random subset of as many events as REM has, for state comparisons at equal counts. Per-unit
   latencies from all events are kept, so the order can be compared across states for the same units.
B. AREA ORDER. For every pair of cortical populations of a session (fold 0 events), the cross-correlation of their event times:
   asymmetry = (B events in (0, ASYM_MS] after an A event - B events in [-ASYM_MS, 0) before it) / their sum, against N_JIT copies
   with B's events jittered uniformly by +/- JIT_S (z), and the median lag of the nearest B event within ASYM_MS.
Output (git-ignored): outputs/endogenous_origin/<session>.parquet (kind_row "split", "unit") and outputs/endogenous_origin/
area_order.parquet.
Process name ctxflow_origin:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_origin -B \\
        scripts/endogenous_origin.py --workers 6 > outputs/endogenous_origin/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

RUN, EV = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "endogenous_events"
CENTRES = ROOT / "outputs" / "cortex_areas" / "allen_area_centres.csv"
OUT = ROOT / "outputs" / "endogenous_origin"
BIN_MS, PRE_MS, POST_MS = 5, 500, 200
BASE_MS, COM_MS = (-500, -300), (-150, 100)
N_SPLIT, MIN_SPK, MIN_UNITS, MIN_EV = 20, 10, 5, 10
ASYM_MS, JIT_S, N_JIT = 150, 1.0, 200
CONDS = ("W", "Nup", "R")


def counts(tr, T, nb):
    """(len(T), nb) spike counts of train tr around times T."""
    a, b = np.searchsorted(tr, T - PRE_MS / 1000), np.searchsorted(tr, T + POST_MS / 1000)
    M = np.zeros((len(T), nb))
    for i in range(len(T)):
        if b[i] > a[i]:
            k = ((tr[a[i]:b[i]] - T[i] + PRE_MS / 1000) / (BIN_MS / 1000)).astype(int)
            np.add.at(M[i], k[(k >= 0) & (k < nb)], 1)
    return M


def com(prof, t_ms, bsel, wsel):
    ex = np.clip(prof - prof[bsel].mean(), 0, None)[wsel]
    return float((t_ms[wsel] * ex).sum() / ex.sum()) if ex.sum() > 0 else np.nan


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        E, UT = pd.read_parquet(EV / f"{stem}.parquet"), pd.read_parquet(EV / f"{stem}_units.parquet")
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        nb = (PRE_MS + POST_MS) // BIN_MS; t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1]); wsel = (t_ms >= COM_MS[0]) & (t_ms < COM_MS[1])
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        for (rg, pr, fold), ut in UT.groupby(["region", "probe", "fold"]):
            held = ut[ut.role == "held"].unit.astype(int).to_numpy()
            ev = E[(E.region == rg) & (E.probe == pr) & (E.fold == fold)]
            pop = dict(session=stem, subject=s, region=rg, probe=pr, fold=int(fold))
            n_rem = int(((ev.cond == "R") & (ev.kind == "event")).sum())
            jobs = [(c, k, np.sort(ev[(ev.cond == c) & (ev.kind == k)].t.to_numpy())) for c in CONDS for k in ("event", "control")]
            Tw = np.sort(ev[(ev.cond == "W") & (ev.kind == "event")].t.to_numpy())
            if n_rem >= 2 * MIN_EV and len(Tw) > n_rem:                   # wake at REM's event count, for state comparisons
                jobs.append(("W", "event_matched", np.sort(rng.choice(Tw, n_rem, replace=False))))
            for cond, kind, T in jobs:
                if True:
                    if len(T) < 2 * MIN_EV:
                        continue
                    M = {u: counts(train[u], T, nb) for u in held}
                    if kind == "event":                                   # per-unit latency from all events
                        for u in held:
                            pf = M[u].sum(0)
                            rows.append(dict(pop, kind_row="unit", cond=cond, kind=kind, unit=int(u), n_events=len(T),
                                             lat=com(pf, t_ms, bsel, wsel), n_spk=int(pf[wsel].sum())))
                    rhos, nus = [], []
                    for _ in range(N_SPLIT):
                        o = rng.permutation(len(T)); h1, h2 = o[: len(T) // 2], o[len(T) // 2:]
                        l1, l2 = [], []
                        for u in held:
                            p1, p2 = M[u][h1].sum(0), M[u][h2].sum(0)
                            if p1[wsel].sum() < MIN_SPK or p2[wsel].sum() < MIN_SPK:
                                continue
                            a_, b_ = com(p1, t_ms, bsel, wsel), com(p2, t_ms, bsel, wsel)
                            if np.isfinite(a_) and np.isfinite(b_):
                                l1.append(a_); l2.append(b_)
                        if len(l1) >= MIN_UNITS:
                            rhos.append(spearmanr(l1, l2)[0]); nus.append(len(l1))
                    if rhos:
                        rows.append(dict(pop, kind_row="split", cond=cond, kind=kind, n_events=len(T), rho=float(np.nanmean(rhos)),
                                         rho_sd=float(np.nanstd(rhos)), n_units=int(np.median(nus))))
        if not rows:
            return stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({R[['region', 'probe', 'fold']].drop_duplicates().shape[0]} population-folds, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def area_order():
    APC = {a: v / 1000 for a, v in zip(*pd.read_csv(CENTRES)[["area", "ap_um"]].values.T)}
    from flowccg import data as D
    rng = np.random.default_rng(0); rows = []
    for f in sorted(EV.glob("*.parquet")):
        if f.name.endswith("_units.parquet"):
            continue
        E = pd.read_parquet(f); E = E[(E.kind == "event") & (E.fold == 0)]
        pops = sorted({(r, p) for r, p in zip(E.region, E.probe)})
        if len(pops) < 2:
            continue
        s, e = f.stem.split("_")
        for cond in CONDS:
            for i in range(len(pops)):
                for j in range(i + 1, len(pops)):
                    A = np.sort(E[(E.region == pops[i][0]) & (E.probe == pops[i][1]) & (E.cond == cond)].t.to_numpy())
                    B = np.sort(E[(E.region == pops[j][0]) & (E.probe == pops[j][1]) & (E.cond == cond)].t.to_numpy())
                    if len(A) < MIN_EV or len(B) < MIN_EV:
                        continue
                    def asym(Bx):
                        aft = bef = 0; lags = []
                        for t in A:
                            k0, k1 = np.searchsorted(Bx, t - ASYM_MS / 1000), np.searchsorted(Bx, t + ASYM_MS / 1000)
                            d = Bx[k0:k1] - t
                            aft += int((d > 0).sum()); bef += int((d < 0).sum())
                            if len(d): lags.append(d[np.argmin(np.abs(d))])
                        return (aft - bef) / max(aft + bef, 1), aft + bef, (np.median(lags) * 1000 if lags else np.nan)
                    a0, n0, lag0 = asym(B)
                    null = np.array([asym(np.sort(B + rng.uniform(-JIT_S, JIT_S, len(B))))[0] for _ in range(N_JIT)])
                    rows.append(dict(session=f.stem, subject=s, cond=cond, popA=f"{pops[i][0]} {pops[i][1]}", popB=f"{pops[j][0]} {pops[j][1]}",
                                     areaA=pops[i][0], areaB=pops[j][0], apA=APC.get(pops[i][0], np.nan), apB=APC.get(pops[j][0], np.nan),
                                     nA=len(A), nB=len(B), n_near=n0, asym=a0, z=(a0 - null.mean()) / max(null.std(), 1e-9),
                                     null_sd=float(null.std()), median_lag_ms=lag0))
    pd.DataFrame(rows).to_parquet(OUT / "area_order.parquet", index=False)
    print(f"area order: {len(rows)} population pairs x states", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    area_order()
    files = [f for f in sorted(RUN.glob("*.npz")) if (EV / f"{f.stem}.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
