"""Does a spontaneous cortical ensemble event travel across cortex, and in which direction?

The pairwise weights of `scripts/all_pairs.py` cannot answer this. Their anterior -> posterior component shrinks in REM, but
so does every cortical weight, and once each state's weights are divided by their own mean magnitude the share that runs
anterior -> posterior is the same in wake, NREM and REM. Amplitude is therefore the wrong currency for the question. Latency
is not: the order in which areas reach half of their own peak does not depend on how large that peak is, so it compares
across states without a normalisation.

Events are those of `scripts/event_drivers.py`: moments at which the co-activation of a region x probe cell of cortical units
passes the 99.9th percentile of the same quantity with every unit circularly shifted, detected from a random half of the
cell's units. Every cortical area of at least MIN_U other units is then timed around them, its population profile taken
against its own baseline, and its half-rise read off. Each area carries an Allen anterior-posterior coordinate, and the
detector cell carries its own, so two slopes separate two different things:

  signed    half-rise regressed on (area AP - detector AP): positive means areas behind the detector rise later than areas
            in front of it, whichever end the detector sits at - a front-to-back travelling event
  distance  half-rise regressed on |area AP - detector AP|: positive means areas far from the detector rise later than areas
            near it, in either direction - an event spreading outward from where it started, with no preferred direction

A locally generated event gives a positive distance slope and a signed slope of zero. An event carried into the area from
the front gives a positive signed slope. Shuffled event times (each cell's events replaced by the same number drawn
uniformly from its own epochs) give the floor for both.
Output (git-ignored): outputs/event_flow/<session>.parquet, long format.
Process name ctxflow_evflow:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_evflow -B \\
        scripts/event_flow.py --workers 8 > outputs/event_flow/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t                                        # noqa: E402
from spont_cosine import smooth, find_peaks, MAXBINS                      # noqa: E402
from peak_drivers import peri                                             # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
CENTRES = ROOT / "outputs" / "cortex_areas" / "allen_area_centres.csv"
OUT = ROOT / "outputs" / os.environ.get("CTXFLOW_EVFLOW_OUT", "event_flow")
DET_BIN_MS, SMOOTH_MS, SEP_MS, NULL_PCT = 10, 20, 300, 99.9
BIN_MS, PRE_MS, POST_MS = 5, 400, 200
BASE_MS = (-400, -300)
PEAK_MS = (-200, 60)          # the half-rise is read off the peak found in this window
MIN_U, MIN_CELL_U, MIN_EV, MAX_EV, MIN_HZ = 5, 8, 30, 1500, 1.0
MIN_AREAS = 2                 # a slope needs at least this many cortical areas with a half-rise
# Two areas give an exact two-point signed slope, which is a noisy but unbiased latency-per-millimetre estimate.
# The distance slope means nothing unless the detector has areas on BOTH sides of it, so `spans` records that
# and the two are filtered apart at analysis time rather than here.
CONDS = ("W", "Nup", "R")


def ap_map():
    """Allen CCF anterior-posterior centre per cortical area, in millimetres; larger is more posterior.

    From `scripts/allen_area_centres.py`, which is the atlas and not any individual brain: positions must not be taken
    from the SHARP-Track reconstructions.
    """
    c = pd.read_csv(CENTRES)
    return {str(a): float(v) / 1000.0 for a, v in zip(c.area, c.ap_um)}


def half_rise(p, t_ms):
    sel = (t_ms >= PEAK_MS[0]) & (t_ms <= PEAK_MS[1])
    tt, yy = t_ms[sel], p[sel]
    k = int(np.argmax(yy))
    if yy[k] <= 0:
        return np.nan, np.nan
    below = np.flatnonzero(yy[: k + 1] < yy[k] / 2.0)
    return (float(tt[below[-1]]) if len(below) else np.nan), float(yy[k])


def slopes(ap, lat, p0):
    """Regress half-rise on signed and on absolute distance from the detector along the AP axis."""
    m = np.isfinite(lat) & np.isfinite(ap)
    if m.sum() < MIN_AREAS:
        return np.nan, np.nan, int(m.sum()), False
    d = ap[m] - p0; y = lat[m]
    spans = bool((d > 1e-9).any() and (d < -1e-9).any())
    out = []
    for x in (d, np.abs(d)):
        out.append(float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 1e-9 else np.nan)
    return out[0], out[1], int(m.sum()), spans


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP_
        APC = ap_map()
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet")
        div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP_.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if "R" not in EP or "W" not in EP:
            return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.flatnonzero(np.all([rate[c] >= MIN_HZ for c in EP], axis=0))
        ctx = active[(div[active] == "Isocortex") & np.isin(reg[active], list(APC))]
        cells = {}
        for u in ctx:
            cells.setdefault((str(reg[u]), str(probes[u])), []).append(u)
        cells = {k: np.array(v) for k, v in cells.items() if len(v) >= 2 * MIN_CELL_U}
        if not cells:
            return stem, "no region x probe cell with enough cortical units"
        # every cortical area of the session, as a population to be timed
        areas = {}
        for u in ctx:
            areas.setdefault(str(reg[u]), []).append(u)
        areas = {k: np.array(v) for k, v in areas.items() if len(v) >= MIN_U}
        if len(areas) < MIN_AREAS:
            return stem, f"only {len(areas)} cortical areas with >= {MIN_U} units"

        bs, sg = DET_BIN_MS / 1000, SMOOTH_MS / DET_BIN_MS
        sep, guard = int(SEP_MS / DET_BIN_MS), int(max(PRE_MS, POST_MS) / DET_BIN_MS)
        nb = (PRE_MS + POST_MS) // BIN_MS
        t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1])
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []

        for (rg, pr), uu in cells.items():
            p0 = float(APC[rg])
            perm = rng.permutation(len(uu)); A = uu[perm[: len(uu) // 2]]
            tA = [train[u] for u in A]
            tg = np.concatenate(tA); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
            o = np.argsort(tg, kind="stable"); tg, ug = tg[o], ug[o]
            EV = {}
            for cond, (lo, hi) in EP.items():
                X, eid, tmid = binned_t(tg, ug, len(A), lo, hi, bs, MAXBINS)
                if X is None or X.shape[1] < 400:
                    continue
                R_ = smooth(X, sg); Dd = R_ - R_.mean(1, keepdims=True); mr = max(R_.mean(1).mean(), 1e-12)
                co = Dd.mean(0) / mr
                Dn = np.stack([np.roll(Dd[i], int(rng.integers(Dd.shape[1]))) for i in range(len(A))])
                thr = float(np.percentile(Dn.mean(0) / mr, NULL_PCT))
                cand = find_peaks(np.where(co > 0, co, -np.inf), eid, sep, guard)
                cand = cand[(cand >= guard) & (eid[cand] == eid[np.maximum(cand - guard, 0)])]
                EV[cond] = (tmid[cand[co[cand] >= thr]], co[cand[co[cand] >= thr]])
            nev = min((len(v[0]) for v in EV.values()), default=0)
            if nev < MIN_EV:
                continue
            nev = min(nev, MAX_EV)
            for cond, (T_all, h_all) in EV.items():
                T = np.sort(T_all[np.argsort(-h_all)[:nev]])
                lo, hi = EP[cond]
                # a shuffled set of the same size, drawn uniformly over the same epochs
                w = np.maximum(hi - lo, 0); w = w / max(w.sum(), 1e-12)
                k = rng.choice(len(lo), size=len(T), p=w)
                Tsh = np.sort(lo[k] + rng.uniform(0, 1, len(T)) * (hi - lo)[k])
                for tag, TT in (("observed", T), ("shuffled", Tsh)):
                    ap_v, lat_v, pk_v, nm = [], [], [], []
                    for a_, uu_a in areas.items():
                        keep = np.array([u for u in uu_a if u not in set(A.tolist())])
                        if len(keep) < MIN_U:
                            continue
                        prof = np.zeros(nb)
                        for u in keep:
                            c_ = peri(train[u], TT, PRE_MS / 1000, POST_MS / 1000, BIN_MS / 1000, nb)
                            b_ = c_[bsel]
                            sd = max(b_.std(), np.sqrt(max(b_.mean(), 1e-9)), 1e-6)
                            prof += (c_ - b_.mean()) / sd
                        prof /= len(keep)
                        hr, pk = half_rise(prof, t_ms)
                        ap_v.append(APC[a_]); lat_v.append(hr); pk_v.append(pk); nm.append((a_, len(keep)))
                    ap_v, lat_v = np.array(ap_v, float), np.array(lat_v, float)
                    sg_, ds_, na, spans = slopes(ap_v, lat_v, p0)
                    bb = dict(session=stem, subject=s, det_region=rg, det_probe=pr, det_ap=p0,
                              cond=cond, n_events=len(TT), series=tag, n_areas=na, spans=spans)
                    rows.append(dict(bb, kind="slope", stat="signed", area=None, value=sg_))
                    rows.append(dict(bb, kind="slope", stat="distance", area=None, value=ds_))
                    for (a_, nu), apx, hr, pk in zip(nm, ap_v, lat_v, pk_v):
                        rows.append(dict(bb, kind="area", stat="half_rise_ms", area=a_, value=hr, area_ap=apx, n_units=nu))
                        rows.append(dict(bb, kind="area", stat="peak_z", area=a_, value=pk, area_ap=apx, n_units=nu))
        if not rows:
            return stem, "no cell had enough events in every state"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(OUT / f"{stem}.parquet", index=False)
        return stem, f"ok ({len(cells)} cells, {len(areas)} areas, {time.time() - t0:.0f}s)"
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
