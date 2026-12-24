"""Spontaneous ("endogenous") cortical ensemble events, detected once per recording and stored with their persistence.

THE EVENT is the one drawn in Figures 10 and 11 (`scripts/raster_example.py`):
  population  one region x probe group of cortical units, each firing >= MIN_HZ in wake and in REM
  signal      spikes in BIN_MS bins, each unit smoothed with a SMOOTH_MS Gaussian
  co-activation  at each bin, the mean over units of (rate - that unit's own mean rate in the state), divided by the
              population's mean rate: how far the whole population sits above its own average
  threshold   the NULL_PCT percentile of the same quantity after each unit's series is circularly shifted by its own random
              amount (every unit keeps its rate and autocorrelation; only the alignment between units is broken), computed
              over the whole state, so an event is unusual for that state
  events      local maxima above the threshold, strongest first, at least SEP_MS apart, with GUARD_MS of the same epoch on
              both sides
  where       stimulus-free windows only (between stimuli of the same state, 2 s margins), conditions W, Nup (NREM UP
              states) and R. The whole state is used, with no cap on its length.

ALL UNITS (CTXFLOW_ENDO_ALL=1): every unit of the population detects the events and carries the pattern, one event set per population
(fold 0, role "all"); written to outputs/endogenous_events_all/; with CTXFLOW_ENDO_MINU=n a population needs n units instead of 16
(written to outputs/endogenous_events_all_u<n>/). Otherwise TWO FOLDS: each population is split at random into halves; in fold 0 one half detects the events and the other is held out,
in fold 1 the roles swap. Everything measured AROUND an event (its persistence here; its drivers downstream) is measured on
the held-out half, which took no part in choosing the event.

PERSISTENCE, stored per event and not used to select it: the cosine between the held-out population pattern at the event and
the pattern LAGS_MS later (or earlier). The pattern is each unit's smoothed rate z-scored within the state, demeaned over units
in every bin and scaled to unit length. Beside it, the same cosine read at the same moments on held-out units each shifted
circularly by its own random amount (the floor that every unit's own autocorrelation would give); the excess is the ensemble
part. Matched CONTROL moments (same number per state, drawn uniformly from the same epochs, at least SEP_MS from any event)
carry the same columns.

Output (git-ignored): outputs/endogenous_events/<session>.parquet (one row per event or control) and
<session>_units.parquet (which units detected and which were held out, per population and fold).
Process name ctxflow_detendo:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_detendo -B \\
        scripts/detect_endogenous_events.py --workers 8 > outputs/endogenous_events/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t, unitise                               # noqa: E402
from spont_cosine import smooth                                           # noqa: E402
from pattern_peaks import find_peaks                                      # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
ALL = os.environ.get("CTXFLOW_ENDO_ALL", "") == "1"     # all units detect, no held-out half
MIN_POP = int(os.environ.get("CTXFLOW_ENDO_MINU", "16"))  # all-units mode: units a population needs (16 = the two-fold minimum)
OUT = ROOT / "outputs" / (("endogenous_events_all" + (f"_u{MIN_POP}" if MIN_POP != 16 else "")) if ALL else "endogenous_events")
BIN_MS, SMOOTH_MS, SEP_MS, GUARD_MS, NULL_PCT, MIN_HZ = 10, 20, 300, 400, 99.9, 1.0
MIN_HALF = 8                     # units per half; a population needs twice this
LAGS_MS = (-50, -20, 20, 50, 100, 200)
CONDS, FLOOR_STATES = ("W", "Nup", "R"), ("W", "R")
CAP = 10 ** 9                    # no cap: the whole state


def pattern(X, sg):
    """Smoothed, z-scored within the state, demeaned over units and unit-normed per bin."""
    R = smooth(X, sg); mu = R.mean(1, keepdims=True); sd = R.std(1, keepdims=True); sd[sd < 1e-9] = 1.0
    return (R - mu) / sd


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
        if not all(c in EP for c in FLOOR_STATES):
            return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.flatnonzero(np.all([rate[c] >= MIN_HZ for c in FLOOR_STATES], axis=0))
        cells = {}
        for u in active[div[active] == "Isocortex"]:
            cells.setdefault((str(reg[u]), str(probes[u])), []).append(u)
        cells = {k: np.array(v) for k, v in cells.items() if len(v) >= (MIN_POP if ALL else 2 * MIN_HALF)}
        if not cells:
            return stem, "no region x probe population with enough cortical units"

        bs, sg = BIN_MS / 1000, SMOOTH_MS / BIN_MS
        sep, guard = int(SEP_MS / BIN_MS), int(GUARD_MS / BIN_MS)
        lags = [int(round(l / BIN_MS)) for l in LAGS_MS]
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        rows, urows = [], []

        def spikes_of(units):
            tA = [train[u] for u in units]
            tg = np.concatenate(tA); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
            o = np.argsort(tg, kind="stable"); return tg[o], ug[o]

        for (rg, pr), uu in cells.items():
            if ALL:
                folds = [(0, uu, uu)]
            else:
                perm = rng.permutation(uu); h = len(perm) // 2
                halves = (perm[:h], perm[h:]); folds = [(f, halves[f], halves[1 - f]) for f in (0, 1)]
            for fold, det, held in folds:
                for role, us in ((("all", det),) if ALL else (("detector", det), ("held", held))):
                    urows.extend(dict(session=stem, region=rg, probe=pr, fold=fold, role=role, unit=int(u),
                                      unit_probe=str(probes[u]), cluster_id=int(cids[u])) for u in us)
                tgd, ugd = spikes_of(det); tgh, ugh = spikes_of(held)
                for cond, (lo, hi) in EP.items():
                    Xd, eid, tmid = binned_t(tgd, ugd, len(det), lo, hi, bs, CAP)
                    Xh, eid2, tmid2 = binned_t(tgh, ugh, len(held), lo, hi, bs, CAP)
                    if Xd is None or Xh is None or Xd.shape[1] < 4 * guard:
                        continue
                    assert np.array_equal(tmid, tmid2), "held-out grid differs from detector grid"
                    n = Xd.shape[1]
                    Rd = smooth(Xd, sg); Dd = Rd - Rd.mean(1, keepdims=True); mr = max(float(Rd.mean(1).mean()), 1e-12)
                    co = Dd.mean(0) / mr
                    Dn = np.stack([np.roll(Dd[i], int(rng.integers(n))) for i in range(len(det))])
                    thr = float(np.percentile(Dn.mean(0) / mr, NULL_PCT))
                    cand = find_peaks(np.where(co > 0, co, -np.inf), eid, sep, guard)
                    cand = cand[(cand >= guard) & (eid[cand] == eid[np.maximum(cand - guard, 0)])]
                    ev = cand[co[cand] >= thr]
                    # matched control moments: same epochs, guard on both sides, at least SEP_MS from any event
                    k_ = np.arange(guard, n - guard)
                    ok = (eid[k_ - guard] == eid[k_]) & (eid[k_ + guard] == eid[k_])
                    near = np.zeros(n, bool)
                    for b in ev:
                        near[max(b - sep, 0): b + sep + 1] = True
                    pool = k_[ok & ~near[k_]]
                    ctl = np.sort(rng.choice(pool, size=min(len(ev), len(pool)), replace=False)) if len(pool) else np.array([], int)
                    # persistence on the held-out half, and its shifted floor
                    Z = pattern(Xh, sg); V = unitise(Z)
                    Zs = np.stack([np.roll(Z[i], int(rng.integers(n))) for i in range(len(held))]); Vs = unitise(Zs)
                    base = dict(session=stem, subject=s, region=rg, probe=pr, fold=fold, cond=cond, n_det=len(det),
                                n_held=len(held), thr=thr, state_s=dur[cond])
                    for kind, bins in (("event", ev), ("control", ctl)):
                        if not len(bins):
                            continue
                        rec = dict(t=tmid[bins], height=co[bins], epoch=eid[bins])
                        for l_ms, l in zip(LAGS_MS, lags):
                            b2 = np.clip(bins + l, 0, n - 1)
                            rec[f"cos_{l_ms}"] = (V[:, bins] * V[:, b2]).sum(0)
                            rec[f"cos_{l_ms}_floor"] = (Vs[:, bins] * Vs[:, b2]).sum(0)
                        df = pd.DataFrame(rec)
                        for k, v in base.items():
                            df[k] = v
                        df["kind"] = kind
                        rows.append(df)
        if not rows:
            return stem, "no events in any population"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.concat(rows, ignore_index=True)
        for name, obj in ((f"{stem}.parquet", R), (f"{stem}_units.parquet", pd.DataFrame(urows))):
            tmp = OUT / f".tmp_{name}"; obj.to_parquet(tmp, index=False); tmp.rename(OUT / name)
        ne = R[R.kind == "event"].groupby("cond").size().to_dict()
        return stem, f"ok ({len(cells)} populations, events {ne}, {time.time() - t0:.0f}s)"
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
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
