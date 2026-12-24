"""Unit-level screen for drivers of endogenous events, with unit selection and unit timing taken from separate halves of the events.

Events and matched control moments are those of scripts/detect_endogenous_events.py (stimulus-free windows; W, Nup and R).
For every population and fold the events, in time order, are dealt alternately into two halves, and the control moments the
same way. For each unit (the event population's own held-out units, flagged in_population, and every unit outside the
population) and each half:
  z        the unit's rate in PRE_MS minus its rate in BASE_MS, events against control moments, two-sided Mann-Whitney as a
           signed z (positive: higher before events); effect_hz is the difference of the two means
  timing   the unit's firing around the events of the half minus that around its control moments (PETH_BIN bins, 3-bin running
           mean): the half-rise and the centre of mass of the positive part within LAT_WIN, and the height of the peak
  jtiming  the same after removing event-time jitter of +/- JIT_MS: the expectation of jittering every event time uniformly in
           that range is the excess curve's 2 * JIT_MS running mean, which is subtracted, so only structure faster than about
           JIT_MS remains
A unit can then be chosen on one half and timed on the other. Units firing below MIN_HZ in the state are not tested; a half
needs MIN_HALF events and MIN_HALF control moments.
Output (git-ignored): outputs/driver_screen_split/<session>.parquet, one row per unit x population x fold x state, with the
per-half columns suffixed _h0 and _h1.
Process name ctxflow_drvsplit:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_drvsplit -B \\
        scripts/driver_screen_split.py --workers 8 > outputs/driver_screen_split/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from transmission_controls import state_epochs                            # noqa: E402
from peak_drivers import peri                                             # noqa: E402

RUN, EV, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "endogenous_events", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "driver_screen_split"
PRE_MS, BASE_MS, MIN_HZ, MIN_HALF = (-150, -10), (-500, -300), 0.5, 5
PETH_PRE, PETH_POST, PETH_BIN, LAT_WIN, JIT_MS = 500, 300, 10, (-300, 200), 50
CONDS = ("W", "Nup", "R")


def window_rate(tr, T, a_ms, b_ms):
    return (np.searchsorted(tr, T + b_ms / 1000) - np.searchsorted(tr, T + a_ms / 1000)) / ((b_ms - a_ms) / 1000)


def timing(ex, tw):
    """Half-rise and centre of mass of the positive part of an excess-rate curve, and its peak; NaN timing if it never rises."""
    k = int(np.argmax(ex))
    if ex[k] <= 0:
        return np.nan, np.nan, float(ex[k])
    below = np.flatnonzero(ex[:k + 1] < ex[k] / 2)
    half = float(tw[below[-1] + 1]) if len(below) else np.nan
    pos = np.clip(ex, 0, None)
    return half, float((tw * pos).sum() / pos.sum()), float(ex[k])


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        ef = EV / f"{stem}.parquet"
        if not ef.exists():
            return stem, "no endogenous events"
        E, UT = pd.read_parquet(ef), pd.read_parquet(EV / f"{stem}_units.parquet")
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet"); div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train])
                   / max(float(np.sum(hi - lo)), 1e-9) for c, (lo, hi) in EP.items()}
        nbp = (PETH_PRE + PETH_POST) // PETH_BIN; tp = (np.arange(nbp) + 0.5) * PETH_BIN - PETH_PRE
        lw = (tp >= LAT_WIN[0]) & (tp <= LAT_WIN[1]); tw = tp[lw]
        nj = 2 * JIT_MS // PETH_BIN + 1
        rows = []
        for (rg, pr, fold), utf in UT.groupby(["region", "probe", "fold"]):
            pop = set(UT[(UT.region == rg) & (UT.probe == pr)].unit.astype(int))
            held = set(utf[utf.role == "held"].unit.astype(int))
            ev = E[(E.region == rg) & (E.probe == pr) & (E.fold == fold)]
            for cond in EP:
                Te = np.sort(ev[(ev.cond == cond) & (ev.kind == "event")].t.to_numpy())
                Tc = np.sort(ev[(ev.cond == cond) & (ev.kind == "control")].t.to_numpy())
                H = [(Te[h::2], Tc[h::2]) for h in (0, 1)]
                if min(min(len(a), len(b)) for a, b in H) < MIN_HALF:
                    continue
                for u in range(len(probes)):
                    is_held = u in held
                    if (u in pop and not is_held) or rate[cond][u] < MIN_HZ:
                        continue
                    tr = train[u]
                    row = dict(session=stem, subject=s, pop_region=rg, pop_probe=pr, fold=int(fold), cond=cond, unit=u,
                               region=str(reg[u]), division=str(div[u]), probe=str(probes[u]), rate=float(rate[cond][u]),
                               in_population=is_held)
                    for h, (te, tc) in enumerate(H):
                        de = window_rate(tr, te, *PRE_MS) - window_rate(tr, te, *BASE_MS)
                        dc = window_rate(tr, tc, *PRE_MS) - window_rate(tr, tc, *BASE_MS)
                        if np.all(de == de[0]) and np.all(dc == dc[0]) and de[0] == dc[0]:
                            zz = 0.0
                        else:
                            U, _ = mannwhitneyu(de, dc, alternative="two-sided")
                            n1, n2 = len(de), len(dc)
                            zz = (U - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
                        pe = peri(tr, te, PETH_PRE / 1000, PETH_POST / 1000, PETH_BIN / 1000, nbp) / len(te)
                        pc = peri(tr, tc, PETH_PRE / 1000, PETH_POST / 1000, PETH_BIN / 1000, nbp) / len(tc)
                        ex = np.convolve((pe - pc) / (PETH_BIN / 1000), np.ones(3) / 3, mode="same")
                        exj = ex - np.convolve(ex, np.ones(nj) / nj, mode="same")
                        hf, cm, pk = timing(ex[lw], tw)
                        jhf, jcm, jpk = timing(exj[lw], tw)
                        row.update({f"n_events_h{h}": len(te), f"z_h{h}": float(zz), f"effect_hz_h{h}": float(de.mean() - dc.mean()),
                                    f"half_h{h}": hf, f"com_h{h}": cm, f"peak_h{h}": pk,
                                    f"jhalf_h{h}": jhf, f"jcom_h{h}": jcm, f"jpeak_h{h}": jpk})
                    rows.append(row)
        if not rows:
            return stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(R)} unit tests, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if (EV / f"{f.stem}.parquet").exists() and a.only in f.stem]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
