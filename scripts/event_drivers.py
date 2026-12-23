"""What precedes a spontaneous cortical ensemble event, and does it differ between wake and REM?

The events are those of scripts/spont_cosine.py - moments when the co-activation of a cortical region x probe cell exceeds the
99.9th percentile of the same quantity with every unit circularly shifted - but detected from a RANDOM HALF of that cell's units,
so that every population whose timing is then measured is independent of the detection. Without the split a unit helps choose the
events at which it is timed and the ordering is circular.

Around those events the spikes of every held-out unit (the other half of the cell, the rest of cortex, and every subcortical
division) are accumulated in BIN_MS bins from -PRE_MS to +POST_MS and each unit is divided by its own baseline (BASE_MS, well
before the event). The raw profile of any population rises around a cortical event simply because firing rates co-vary slowly, so
it is JITTER CORRECTED: the same profile is built with every event time displaced by a uniform random offset within +/- JIT_MS
and subtracted, JIT_REP times and averaged, which leaves only structure faster than the jitter window. This is the peri-event
equivalent of the jitter-corrected CCG the rest of the repo uses.
Per division with at least MIN_U held-out units, per state (W, Nup, R):
  profile    the jitter-corrected mean peri-event profile, and beside it the plain one against its own baseline, so that the
             correction's effect is measured rather than assumed
  latency    its half-rise and the time and height of its maximum; a negative half-rise means the division is already rising
             before the cortical event
  lead       the corrected mass in [-LEAD_MS, 0) minus that in (0, +LEAD_MS], positive when the division leads
  unit_rise  the same per unit, with its region, so divisions can be split afterwards without rerunning
Event counts are matched across the states of a cell, so no state is read from more events than another.
Output (git-ignored): outputs/event_drivers/<session>.parquet, long format.
Process name ctxflow_evdrv:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_evdrv -B \\
        scripts/event_drivers.py --workers 8 > outputs/event_drivers/run.log 2>&1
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
from peak_drivers import peri, half_rise                                  # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / os.environ.get("CTXFLOW_EVDRV_OUT", "event_drivers")
DET_BIN_MS, SMOOTH_MS, SEP_MS, NULL_PCT = 10, 20, 300, 99.9
BIN_MS, PRE_MS, POST_MS = 5, 400, 200
BASE_MS, LEAD_MS = (-400, -300), 100
# Windows reported per unit as well as per division, so the units can be regrouped afterwards - by thalamic nucleus class,
# cortical layer, waveform - without recomputing the profiles.
WINDOWS = {"pre_early": (-150, -60), "pre_late": (-60, -10), "at_event": (-10, 20), "post": (20, 100)}
JIT_MS, JIT_REP = 200, 5
MIN_U, MIN_CELL_U, MIN_EV, MAX_EV, MIN_HZ = 5, 10, 30, 1500, 1.0
# The detector cell must hold 2 * MIN_CELL_U units so that each half still has MIN_CELL_U. Sessions whose cortex is
# spread thinly over several areas can miss that by a unit or two, which costs the whole session; CTXFLOW_EVDRV_CELLU
# and CTXFLOW_EVDRV_OUT rerun the cohort at another half-size, into its own directory, so the two can be compared.
MIN_CELL_U = int(os.environ.get("CTXFLOW_EVDRV_CELLU", MIN_CELL_U))
MIN_BASE_SPK = 0.02   # a unit must average this many spikes per baseline bin to be timed at all
CONDS = ("W", "Nup", "R")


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
        sep, guard = int(SEP_MS / DET_BIN_MS), int(max(PRE_MS, POST_MS) / DET_BIN_MS)
        nb = (PRE_MS + POST_MS) // BIN_MS; t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1])
        pre_l = (t_ms >= -LEAD_MS) & (t_ms < 0); post_l = (t_ms > 0) & (t_ms <= LEAD_MS)
        WSEL = {k: ((t_ms >= a) & (t_ms < b)) for k, (a, b) in WINDOWS.items()}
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
                EV[cond] = (tmid[cand[co[cand] >= thr]], co[cand[co[cand] >= thr]])
            nev = min((len(v[0]) for v in EV.values()), default=0)
            if nev < MIN_EV: continue
            nev = min(nev, MAX_EV)
            for cond, (T_all, h_all) in EV.items():
                T = np.sort(T_all[np.argsort(-h_all)[:nev]])
                Z = np.zeros((len(held), nb)); RAW = np.zeros((len(held), nb))
                keep_u = np.ones(len(held), bool)
                for i, u in enumerate(held):
                    c_ = peri(train[u], T, PRE_MS / 1000, POST_MS / 1000, BIN_MS / 1000, nb)
                    if c_[bsel].mean() < MIN_BASE_SPK * len(T): keep_u[i] = False
                    j_ = np.zeros(nb)
                    for _ in range(JIT_REP):                                     # jitter the EVENT times
                        Tj = T + rng.uniform(-JIT_MS / 1000, JIT_MS / 1000, len(T))
                        j_ += peri(train[u], np.sort(Tj), PRE_MS / 1000, POST_MS / 1000, BIN_MS / 1000, nb)
                    j_ /= JIT_REP
                    b_ = c_[bsel]
                    # A low-rate unit can have an all-but-constant baseline, and dividing by its standard deviation then
                    # explodes. The floor is the Poisson spread of the same mean count, which is what that baseline can be.
                    sd = max(b_.std(), np.sqrt(max(b_.mean(), 1e-9)), 1e-6)
                    Z[i] = (c_ - j_) / sd                                        # jitter-corrected, in baseline spreads
                    RAW[i] = (c_ - b_.mean()) / sd                                # the plain PETH against its own baseline
                bb = dict(session=stem, subject=s, region=rg, probe=pr, det_units=len(A), cond=cond, n_events=len(T))
                for d_ in sorted(set(dlab)):
                    m = (dlab == d_) & keep_u
                    if m.sum() < MIN_U: continue
                    for tag, M_ in (("raw", RAW), ("jitter", Z)):
                        pf = M_[m].mean(0)
                        for k_, sel in WSEL.items():
                            rows.append(dict(bb, division=d_, n_units=int(m.sum()), kind="window2",
                                             correction=tag, stat=k_, lag_ms=np.nan, value=float(pf[sel].mean())))
                        for k_ in range(nb):
                            rows.append(dict(bb, division=d_, n_units=int(m.sum()), kind="profile2",
                                             correction=tag, stat="co", lag_ms=float(t_ms[k_]), value=float(pf[k_])))
                    prof = Z[m].mean(0)
                    hr, tpk, amp = half_rise(prof, t_ms)
                    bd = dict(bb, division=d_, n_units=int(m.sum()))
                    for k_, sel in WSEL.items():
                        rows.append(dict(bd, kind="window", stat=k_, lag_ms=np.nan, value=float(prof[sel].mean())))
                    rows.append(dict(bd, kind="latency", stat="half_rise_ms", lag_ms=np.nan, value=hr))
                    rows.append(dict(bd, kind="latency", stat="peak_time_ms", lag_ms=np.nan, value=tpk))
                    rows.append(dict(bd, kind="latency", stat="peak_z", lag_ms=np.nan, value=amp))
                    rows.append(dict(bd, kind="latency", stat="lead_index", lag_ms=np.nan,
                                     value=float(prof[pre_l].mean() - prof[post_l].mean())))
                    for k_ in range(nb): rows.append(dict(bd, kind="profile", stat="co", lag_ms=float(t_ms[k_]), value=float(prof[k_])))
                for i, u in enumerate(held):
                    if not keep_u[i]: continue
                    hr, tpk, amp = half_rise(Z[i], t_ms)
                    base_u = dict(bb, kind="unit", division=dlab[i], region=str(reg[u]), peak_z=amp, peak_time_ms=tpk)
                    rows.append(dict(base_u, stat="lead_index", lag_ms=np.nan,
                                     value=float(Z[i][pre_l].mean() - Z[i][post_l].mean())))
                    for k_, sel in WSEL.items():
                        rows.append(dict(base_u, stat=k_, lag_ms=np.nan, value=float(Z[i][sel].mean())))
                        rows.append(dict(base_u, kind="unit_raw", stat=k_, lag_ms=np.nan, value=float(RAW[i][sel].mean())))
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
