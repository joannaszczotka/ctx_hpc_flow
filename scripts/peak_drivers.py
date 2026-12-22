"""Around a spontaneous cortical population peak, which division rises first?

scripts/pattern_peaks.py shows that the pattern following a spontaneous firing-rate peak in cortex persists in REM as long as it
does in wake. This script asks what precedes those peaks. Peaks are detected exactly as there (local maxima of the mean z-scored
deviation over units, at least SEP_MS apart, 25 ms bins, scaled by each unit's WAKE standard deviation) but from a RANDOM HALF of
the cortical units only, so that every population whose latency is then measured - the other half of cortex, and every subcortical
division - is independent of the detection. Without that split a unit helps choose the events at which it is then timed, and the
ordering is circular.

Per session and condition (scripts/transmission_controls.state_epochs: W, Wq, Wa, Nup, R) and for every held-out unit, spikes are
accumulated around the peaks in BIN_MS bins from -PRE_MS to +POST_MS, the unit's own baseline (BASE_MS, well before the peak) is
subtracted and the profile divided by that baseline's standard deviation, so that a few fast units cannot carry a division.
Divisions with at least MIN_U held-out units give:
  profile     the division's mean normalised peri-peak profile, in bins
  latency     its half-rise: the last time before the profile's maximum at which it is still below half of it, which is the same
              measure scripts/thalamus_upstate.py uses at NREM UP onsets, plus the time and height of the maximum
  unit_rise   the per-unit half-rise of every unit whose peak exceeds Z_MIN, with its region, so that divisions can be split
              (reticular and tegmental midbrain against the rest, hippocampal subfields, thalamic nuclei) without rerunning
Peak counts are matched across the conditions of a session, as in scripts/pattern_peaks.py, so no condition is read from more
events than another. A negative half-rise means the division is already rising before the cortical peak.
Output (git-ignored): outputs/peak_drivers/<session>.parquet, long format.
Process name ctxflow_pkdrv:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_pkdrv -B \\
        scripts/peak_drivers.py --workers 8 > outputs/peak_drivers/run.log 2>&1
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
from pattern_peaks import find_peaks                                      # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "peak_drivers"
DET_BIN_MS, SEP_MS = 25, 300                       # peak detection, as in scripts/pattern_peaks.py
BIN_MS, PRE_MS, POST_MS = 5, 500, 300              # peri-peak accumulation
BASE_MS = (-500, -350)                             # baseline, before any rise
MIN_HZ, MIN_U, MIN_PK, MAX_PK, Z_MIN = 1.0, 5, 40, 2000, 3.0
MAXBINS = 40000
CONDS = ("W", "Wq", "Wa", "Nup", "R")


def peri(train, T, pre, post, bs, nb):
    """Counts per bin of each spike's time relative to the nearest preceding peak, for one unit."""
    lo = np.searchsorted(train, T - pre); hi = np.searchsorted(train, T + post)
    n = hi - lo; tot = int(n.sum())
    if tot == 0: return np.zeros(nb)
    cs = np.cumsum(n)
    pos = np.arange(tot) - np.repeat(cs - n, n) + np.repeat(lo, n)
    dt = train[pos] - np.repeat(T, n)
    bi = np.floor((dt + pre) / bs).astype(np.int64)
    return np.bincount(bi[(bi >= 0) & (bi < nb)], minlength=nb).astype(float)


def half_rise(p, t_ms):
    """Last time before the profile's maximum at which it is still below half of it."""
    k = int(np.argmax(p))
    if p[k] <= 0: return np.nan, t_ms[k], float(p[k])
    below = np.flatnonzero(p[:k + 1] < p[k] / 2.0)
    return (float(t_ms[below[-1]]) if len(below) else np.nan), float(t_ms[k]), float(p[k])


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet")
        div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if "R" not in EP or "W" not in EP: return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.flatnonzero(np.all([rate[c] >= MIN_HZ for c in EP], axis=0))
        ctx = active[div[active] == "Isocortex"]
        if len(ctx) < 2 * MIN_U: return stem, f"only {len(ctx)} active cortical units"
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        perm = rng.permutation(len(ctx)); A = ctx[perm[: len(ctx) // 2]]; B = ctx[perm[len(ctx) // 2:]]
        held = np.array([u for u in active if u not in set(A.tolist())])          # cortex half B and every subcortical unit
        dlab = np.where(np.isin(held, B), "Isocortex(held out)", div[held])

        tA = [train[u] for u in A]
        tgA = np.concatenate(tA); ugA = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
        o = np.argsort(tgA, kind="stable"); tgA, ugA = tgA[o], ugA[o]
        dbs, sep = DET_BIN_MS / 1000, int(round(SEP_MS / DET_BIN_MS))
        guard = int(np.ceil(max(PRE_MS, POST_MS) / DET_BIN_MS))                   # the whole peri-peak window inside one epoch
        SIG, TMID, sd_W = {}, {}, None
        for cond, (lo, hi) in EP.items():
            X, eid, tmid = binned_t(tgA, ugA, len(A), lo, hi, dbs, MAXBINS)
            if X is None or X.shape[1] < 400: continue
            Xc = X - X.mean(1, keepdims=True); sd = np.maximum(X.std(1), 1e-9)
            if cond == "W": sd_W = sd
            SIG[cond] = (Xc, sd, eid); TMID[cond] = tmid
        if "W" not in SIG or "R" not in SIG: return stem, f"too few bins ({sorted(SIG)})"
        PK = {}
        for cond, (Xc, sd, eid) in SIG.items():
            g = (Xc / sd_W[:, None]).mean(0)
            p_ = find_peaks(g, eid, sep, guard)
            p_ = p_[(p_ >= guard) & (eid[p_] == eid[np.maximum(p_ - guard, 0)])]
            PK[cond] = (p_, g)
        npk = min((len(v[0]) for v in PK.values()), default=0)
        if npk < MIN_PK: return stem, f"only {npk} peaks in the thinnest condition"
        npk = min(npk, MAX_PK)

        bs, nb = BIN_MS / 1000, int((PRE_MS + POST_MS) / BIN_MS)
        t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1])
        rows, base0 = [], dict(session=stem, subject=s, det_units=len(A), held_units=len(held))
        for cond, (p_all, g) in PK.items():
            pk = np.sort(p_all[np.argsort(-g[p_all], kind="stable")][:npk])
            T = TMID[cond][pk]
            Z = np.zeros((len(held), nb))
            for i, u in enumerate(held):
                c_ = peri(train[u], T, PRE_MS / 1000, POST_MS / 1000, bs, nb)
                b_ = c_[bsel]; mu, sg = b_.mean(), max(b_.std(), 1e-9)
                Z[i] = (c_ - mu) / sg
            b_ = dict(base0, cond=cond, n_peaks=len(pk), peak_height=float(np.median(g[pk])))
            for d_ in sorted(set(dlab)):
                m = dlab == d_
                if m.sum() < MIN_U: continue
                prof = Z[m].mean(0)
                hr, tpk, amp = half_rise(prof, t_ms)
                bd = dict(b_, division=d_, n_units=int(m.sum()))
                rows.append(dict(bd, kind="latency", stat="half_rise_ms", value=hr))
                rows.append(dict(bd, kind="latency", stat="peak_time_ms", value=tpk))
                rows.append(dict(bd, kind="latency", stat="peak_z", value=amp))
                for k_ in range(nb): rows.append(dict(bd, kind="profile", lag_ms=float(t_ms[k_]), value=float(prof[k_])))
            for i, u in enumerate(held):
                hr, tpk, amp = half_rise(Z[i], t_ms)
                if amp >= Z_MIN and np.isfinite(hr):
                    rows.append(dict(b_, kind="unit_rise", division=dlab[i], region=str(reg[u]), value=hr, peak_z=amp, peak_time_ms=tpk))
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(A)} detect / {len(held)} held out, {npk} peaks, {time.time() - t0:.0f}s)"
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
