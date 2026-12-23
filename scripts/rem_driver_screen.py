"""Unit-level screen for drivers of endogenous events: which single units, anywhere in the brain, fire more just before an
endogenous cortical event than before a matched random moment?

Averages over divisions or nuclei dilute a minority of driver cells. Here every unit outside an event's population is tested on
its own. Events and matched control moments are those of `scripts/detect_endogenous_events.py` (stimulus-free windows, W and R).
For each unit, population, fold and state: per event, the unit's rate in PRE_MS minus its rate in BASE_MS (both before the
event), and the same for POST_MS after it; the events against the control moments by a two-sided Mann-Whitney test, reported as a signed z (positive: higher before
events) and as the difference of the two means in Hz; the same after the event (z_post), and lead_hz = (before - after)
at events minus the same at control moments, positive for a unit that rises before the event more than after it. Units firing below MIN_HZ in the state are not tested. Each row also carries a latency (half-rise and centre of mass of the
excess firing at events over control moments), and the event population's own held-out units are included
(in_population) as the reference for when the population itself fires.
Output (git-ignored): outputs/rem_driver_screen/<session>.parquet, one row per unit x population x fold x state.
Process name ctxflow_remscreen:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_remscreen -B \\
        scripts/rem_driver_screen.py --workers 6 > outputs/rem_driver_screen/run.log 2>&1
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
OUT = ROOT / "outputs" / "rem_driver_screen"
PRE_MS, POST_MS, BASE_MS, MIN_HZ, MIN_EV = (-150, -10), (10, 150), (-500, -300), 0.5, 10
# Latency: the unit's firing around events minus around control moments, PETH_PRE..PETH_POST ms in PETH_BIN bins; the time it
# reaches half its peak (searched in LAT_WIN) and the centre of mass of its positive part in LAT_WIN.
PETH_PRE, PETH_POST, PETH_BIN, LAT_WIN = 500, 300, 10, (-300, 200)
CONDS = ("W", "R")


def window_rate(tr, T, a_ms, b_ms):
    return (np.searchsorted(tr, T + b_ms / 1000) - np.searchsorted(tr, T + a_ms / 1000)) / ((b_ms - a_ms) / 1000)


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
        rows = []
        nbp = (PETH_PRE + PETH_POST) // PETH_BIN; tp = (np.arange(nbp) + 0.5) * PETH_BIN - PETH_PRE
        lw = (tp >= LAT_WIN[0]) & (tp <= LAT_WIN[1])

        def latency(tr, Te, Tc):
            pe = peri(tr, Te, PETH_PRE / 1000, PETH_POST / 1000, PETH_BIN / 1000, nbp) / len(Te)
            pc = peri(tr, Tc, PETH_PRE / 1000, PETH_POST / 1000, PETH_BIN / 1000, nbp) / len(Tc)
            ex = np.convolve((pe - pc) / (PETH_BIN / 1000), np.ones(3) / 3, mode="same")
            w = ex[lw]; tw = tp[lw]; k = int(np.argmax(w))
            if w[k] <= 0:
                return np.nan, np.nan, float(w[k])
            below = np.flatnonzero(w[:k + 1] < w[k] / 2)
            half = float(tw[below[-1] + 1]) if len(below) else np.nan
            pos = np.clip(w, 0, None)
            return half, float((tw * pos).sum() / pos.sum()), float(w[k])

        for (rg, pr, fold), utf in UT.groupby(["region", "probe", "fold"]):
            pop = set(UT[(UT.region == rg) & (UT.probe == pr)].unit.astype(int))
            held = set(utf[utf.role == "held"].unit.astype(int))
            ev = E[(E.region == rg) & (E.probe == pr) & (E.fold == fold)]
            for cond in EP:
                Te = np.sort(ev[(ev.cond == cond) & (ev.kind == "event")].t.to_numpy())
                Tc = np.sort(ev[(ev.cond == cond) & (ev.kind == "control")].t.to_numpy())
                if min(len(Te), len(Tc)) < MIN_EV:
                    continue
                for u in range(len(probes)):
                    is_held = u in held
                    if (u in pop and not is_held) or rate[cond][u] < MIN_HZ:
                        continue
                    tr = train[u]
                    de = window_rate(tr, Te, *PRE_MS) - window_rate(tr, Te, *BASE_MS)
                    dc = window_rate(tr, Tc, *PRE_MS) - window_rate(tr, Tc, *BASE_MS)
                    if np.all(de == de[0]) and np.all(dc == dc[0]) and de[0] == dc[0]:
                        continue
                    U, p = mannwhitneyu(de, dc, alternative="two-sided")
                    n1, n2 = len(de), len(dc)
                    zz = (U - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
                    pe = window_rate(tr, Te, *POST_MS) - window_rate(tr, Te, *BASE_MS)
                    pc = window_rate(tr, Tc, *POST_MS) - window_rate(tr, Tc, *BASE_MS)
                    Up, _ = mannwhitneyu(pe, pc, alternative="two-sided")
                    zp = (Up - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
                    # lead: within the events, the rise before minus the rise after (paired over events)
                    lead = float(np.mean(de - pe) - np.mean(dc - pc))
                    lat_half, lat_com, peak = latency(tr, Te, Tc)
                    rows.append(dict(session=stem, subject=s, pop_region=rg, pop_probe=pr, fold=int(fold), cond=cond, unit=u,
                                     region=str(reg[u]), division=str(div[u]), probe=str(probes[u]), rate=float(rate[cond][u]),
                                     n_events=n1, n_controls=n2, effect_hz=float(de.mean() - dc.mean()), z=float(zz), p=float(p),
                                     effect_post_hz=float(pe.mean() - pc.mean()), z_post=float(zp), lead_hz=lead,
                                     lat_half_ms=lat_half, lat_com_ms=lat_com, peak_excess_hz=peak, in_population=is_held))
        if not rows:
            return stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(R)} unit tests, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if (EV / f"{f.stem}.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
