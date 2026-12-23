"""Do the superficial layers of a cortical population move before its deep layers at an endogenous event?

Events, controls and the held-out half of every population come from `scripts/detect_endogenous_events.py`; only the HELD-OUT
units are used here, so neither layer group took part in choosing the events. Held-out units are split into supragranular
(layers 1, 2/3) and infragranular (5, 6) by their histology (`outputs/fast_edges` labels); layer 4 is left out.

1. PETH: each unit's spikes from -PRE_MS to +POST_MS around every event (and every control moment) in BIN_MS bins, against the
   unit's own baseline BASE_MS in that baseline's spread, averaged per layer group; W, Nup, R.
2. Laminar CCG on event-aligned trials: Jia et al.'s jitter-corrected CCG with supragranular units as drivers and
   infragranular units as targets, [-500, +500) ms trials (events thinned to 1 s apart), PSTH-jitter at 25, 50, 100, 200 and
   500 ms (`scripts/endogenous_ccg.py`, long window). Positive weight: the supragranular unit fires first. Pairs closer than
   MIN_SEP_UM in depth are left out. The same on the matched controls, so an event-specific lead (event minus control) can be
   told from the ordinary laminar order; in W also a subset as large as REM's.
With CTXFLOW_ENDOLAM_PHASE=prepost only the CCG is run, separately on the 400 ms before each event (or control moment) and
the 400 ms after it, jitter 25-200 ms, events thinned to 400 ms apart, so that a deep-first rise and a superficial-first
fall are not averaged together; written to outputs/endogenous_laminar_prepost/.
Output (git-ignored): outputs/endogenous_laminar/<session>.parquet, rows of kind "peth" (one per bin) and "ccg".
Process name ctxflow_endolam:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_endolam -B \\
        scripts/endogenous_laminar.py --workers 6 > outputs/endogenous_laminar/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

PHASE = os.environ.get("CTXFLOW_ENDOLAM_PHASE", "") == "prepost"   # CCG only, on the windows before and after each event
if PHASE:
    os.environ.pop("CTXFLOW_ENDOCCG_WIN", None)                          # 400 ms trials, jitter 25-200 ms
else:
    os.environ["CTXFLOW_ENDOCCG_WIN"] = "long"                           # the +-500 ms trial machinery
os.environ.pop("CTXFLOW_ENDOCCG_SPLIT", None)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import endogenous_ccg as EC                                               # noqa: E402
from peak_drivers import peri                                             # noqa: E402

RUN, EV, FE = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "endogenous_events", ROOT / "outputs" / "fast_edges"
OUT = ROOT / "outputs" / ("endogenous_laminar_prepost" if PHASE else "endogenous_laminar")
SUPRA, INFRA = {"1", "2/3"}, {"5", "6"}
BIN_MS, PRE_MS, POST_MS, BASE_MS = 5, 500, 200, (-500, -400)
MIN_LAYER, MIN_SEP_UM, MIN_HZ, MIN_TR = 3, 100.0, 0.5, 5
CONDS_PETH, CONDS_CCG, W_CAP = ("W", "Nup", "R"), ("W", "Nup", "R"), 500


def peth_rows(train, units, T, base):
    nb = (PRE_MS + POST_MS) // BIN_MS
    t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
    bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1])
    Z = []
    for u in units:
        c_ = peri(train[u], T, PRE_MS / 1000, POST_MS / 1000, BIN_MS / 1000, nb)
        b_ = c_[bsel]
        if b_.mean() < MIN_HZ * BIN_MS / 1000 * len(T):
            continue
        Z.append((c_ - b_.mean()) / max(b_.std(), np.sqrt(max(b_.mean(), 1e-9)), 1e-6))
    if not Z:
        return []
    pf = np.mean(Z, axis=0)
    return [dict(base, lag_ms=float(t_ms[j]), value=float(pf[j]), n_units=len(Z)) for j in range(nb)]


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        ef = EV / f"{stem}.parquet"
        if not ef.exists():
            return stem, "no endogenous events"
        E, UT = pd.read_parquet(ef), pd.read_parquet(EV / f"{stem}_units.parquet")
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        depth = z["units_depth"].astype(float)
        fu = pd.read_parquet(FE / f"{stem}_units.parquet")
        lay = {(str(p), int(c)): str(l) for p, c, l in zip(fu.probe, fu.cluster_id, fu.layer)}
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        gap = EC.T_MS / 1000
        for (rg, pr, fold), ut in UT.groupby(["region", "probe", "fold"]):
            held = ut[ut.role == "held"].unit.astype(int).to_numpy()
            L_ = np.array([lay.get((probes[u], int(cids[u])), "") for u in held])
            sup, inf = held[np.isin(L_, list(SUPRA))], held[np.isin(L_, list(INFRA))]
            if min(len(sup), len(inf)) < MIN_LAYER:
                continue
            ev = E[(E.region == rg) & (E.probe == pr) & (E.fold == fold)]
            pop = dict(session=stem, subject=s, region=rg, probe=pr, fold=int(fold), n_supra=len(sup), n_infra=len(inf))
            # 1. PETH, every event and every control
            for cond in (() if PHASE else CONDS_PETH):
                for kind in ("event", "control"):
                    T = np.sort(ev[(ev.cond == cond) & (ev.kind == kind)].t.to_numpy())
                    if len(T) < MIN_TR:
                        continue
                    for gname, us in (("supra", sup), ("infra", inf)):
                        rows += peth_rows(train, us, T, dict(pop, kind_row="peth", cond=cond, kind=kind, group=gname, n_events=len(T)))
            # 2. laminar CCG on event-aligned trials
            sets = {}
            for cond in CONDS_CCG:
                for kind in ("event", "control"):
                    k = ev[(ev.cond == cond) & (ev.kind == kind)]
                    if not len(k):
                        continue
                    h = k.height.to_numpy() if kind == "event" else rng.random(len(k))
                    keep = EC.thin(k.t.to_numpy(), h, gap); t, hh = k.t.to_numpy()[keep], h[keep]
                    if cond == "W" and len(t) > W_CAP:
                        o = np.sort(np.argsort(-hh, kind="stable")[:W_CAP]); t, hh = t[o], hh[o]
                    sets[(cond, kind)] = (t, hh)
            n_match = len(sets[("R", "event")][0]) if ("R", "event") in sets else 0
            jobs = []
            for (cond, kind), (t, hh) in sets.items():
                jobs.append((cond, kind, "all", t))
                if cond == "W" and n_match >= MIN_TR and len(t) > n_match:
                    jobs.append((cond, kind, "matched", np.sort(t[np.argsort(-hh, kind="stable")[:n_match]])))
            far = np.abs(depth[sup][:, None] - depth[inf][None, :]) >= MIN_SEP_UM
            for cond, kind, subset, t in jobs:
                if len(t) < MIN_TR:
                    continue
                windows = (("pre", np.sort(t - gap)), ("post", np.sort(t))) if PHASE else (("whole", np.sort(t - gap / 2)),)
                for phase, starts in windows:
                    W_, fr_s, fr_i = EC.ccg_weights([train[u] for u in sup], [train[u] for u in inf], starts)
                    ok = far & (fr_s[:, None] >= MIN_HZ) & (fr_i[None, :] >= MIN_HZ)
                    for L, w in W_.items():
                        m = ok & np.isfinite(w)
                        if m.sum() == 0:
                            continue
                        rows.append(dict(pop, kind_row="ccg", phase=phase, cond=cond, kind=kind, subset=subset, L=L,
                                         n_trials=len(t), n_pairs=int(m.sum()), value=float(w[m].mean()),
                                         scale=float(np.abs(w[m]).mean())))
        if not rows:
            return stem, "no population with both layer groups among its held-out units"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({R[['region', 'probe', 'fold']].drop_duplicates().shape[0]} population-folds, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if (EV / f"{f.stem}.parquet").exists()
             and (a.force or not (OUT / f"{f.stem}.parquet").exists())]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
