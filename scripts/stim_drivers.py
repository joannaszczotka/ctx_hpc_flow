"""What carries a stimulus into cortex, measured the same way as what precedes an internal event.

scripts/event_drivers.py times every population around a spontaneous cortical ensemble event. This does the same around
STIMULUS ONSETS, so that the two can be put beside each other: for an internal event nothing outside the brain sets the time,
for an external one the stimulus does, and the question is which populations carry it and in what order.

Per session, state (W, Nup, R) and stimulus modality (never pooled, >= MIN_TR trials), the spikes of every unit are accumulated
from -PRE_MS to +POST_MS around onset in BIN_MS bins, the unit's own baseline (BASE_MS, before the stimulus) is subtracted and
the profile divided by that baseline's spread, with the Poisson spread of the same mean as a floor. Per division with at least
MIN_U units: the mean profile, its half-rise and the time and height of its maximum, and the mean over fixed windows. No jitter
correction is applied and none is needed - the stimulus is timed outside the brain, so slow co-variation of firing cannot
displace onset. Trials are matched in number across the states of a session, so no state is read from more of them than another.
Output (git-ignored): outputs/stim_drivers/<session>.parquet, long format.
Process name ctxflow_stmdrv:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_stmdrv -B \\
        scripts/stim_drivers.py --workers 8 > outputs/stim_drivers/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402
from peak_drivers import peri, half_rise                                  # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "stim_drivers"
BIN_MS, PRE_MS, POST_MS = 5, 400, 200
BASE_MS = (-400, -300)
WINDOWS = {"pre_late": (-60, -10), "at_event": (-10, 20), "early": (20, 80), "late": (80, 180)}
MIN_U, MIN_TR, MIN_HZ, MIN_BASE_SPK = 5, 10, 1.0, 0.02
MASK_STIMS, MASK_MS = {"click", "puff", "fast_isi_click"}, (195, 220)
CONDS = ("W", "Nup", "R"); SMAP = {"W": "W", "Nup": "N", "R": "R"}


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
        if len(active) < MIN_U: return stem, f"only {len(active)} active units"
        ti = D.trial_info(s, e)
        nb = (PRE_MS + POST_MS) // BIN_MS; t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1])
        WSEL = {k: ((t_ms >= a) & (t_ms < b)) for k, (a, b) in WINDOWS.items()}
        rows = []
        for stim, g0 in ti.groupby("stimulus"):
            per_state = {c: g0[g0.state == SMAP[c]].ephys_time.to_numpy(float) for c in EP}
            per_state = {c: v for c, v in per_state.items() if len(v) >= MIN_TR}
            if "W" not in per_state or len(per_state) < 2: continue
            ntr = min(len(v) for v in per_state.values())
            for cond, T_all in per_state.items():
                T = np.sort(T_all[:ntr])
                Z = np.zeros((len(active), nb)); keep = np.ones(len(active), bool)
                for i, u in enumerate(active):
                    c_ = peri(train[u], T, PRE_MS / 1000, POST_MS / 1000, BIN_MS / 1000, nb)
                    if stim in MASK_STIMS:
                        c_[(t_ms >= MASK_MS[0]) & (t_ms < MASK_MS[1])] = np.nan
                        c_ = pd.Series(c_).interpolate(limit_direction="both").to_numpy()
                    b_ = c_[bsel]
                    if b_.mean() < MIN_BASE_SPK * len(T): keep[i] = False
                    sd = max(b_.std(), np.sqrt(max(b_.mean(), 1e-9)), 1e-6)
                    Z[i] = (c_ - b_.mean()) / sd
                bb = dict(session=stem, subject=s, cond=cond, stimulus=stim, n_trials=len(T))
                for d_ in sorted(set(div[active])):
                    m = (div[active] == d_) & keep
                    if m.sum() < MIN_U: continue
                    prof = Z[m].mean(0); hr, tpk, amp = half_rise(prof, t_ms)
                    bd = dict(bb, division=d_, n_units=int(m.sum()))
                    for st_, v_ in (("half_rise_ms", hr), ("peak_time_ms", tpk), ("peak_z", amp)):
                        rows.append(dict(bd, kind="latency", stat=st_, lag_ms=np.nan, value=v_))
                    for k_, sel in WSEL.items():
                        rows.append(dict(bd, kind="window", stat=k_, lag_ms=np.nan, value=float(prof[sel].mean())))
                    for k_ in range(nb):
                        rows.append(dict(bd, kind="profile", stat="z", lag_ms=float(t_ms[k_]), value=float(prof[k_])))
                for i, u in enumerate(active):
                    if not keep[i]: continue
                    hr, tpk, amp = half_rise(Z[i], t_ms)
                    rows.append(dict(bb, kind="unit", division=str(div[u]), region=str(reg[u]), stat="half_rise_ms",
                                     lag_ms=np.nan, value=hr, peak_z=amp, peak_time_ms=tpk))
        if not rows: return stem, "no stimulus with enough trials in two states"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(active)} units, {time.time() - t0:.0f}s)"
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
