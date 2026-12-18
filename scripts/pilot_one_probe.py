"""Pilot: cortex x hippocampus jitter-corrected CCGs on one probe, per sleep state.

For every (cortical unit, hippocampal unit) pair on the probe and each state (W, N, R):
stimulus-free windows between consecutive same-state stimuli (flowccg.data.state_windows),
cut into 1 s pseudo-trials, 1 ms bins, 25 ms PSTH-jitter correction (flowccg.jitter_ccg).
Rate cuts are NOT applied here: every pair is stored, with each unit's rate per state, so
the analysis can choose its criterion.

Conditions written per state:
    full      all pseudo-trials of the state
    matched   W and N randomly subsampled to the number of R pseudo-trials (R = all of R)
    odd/even  alternate pseudo-trials, for split-half reliability of the weights

Output: outputs/pilot/<subject>_<experiment>_<probe>_jccg.npz
    units_*            cluster_id, depth, histology, region_base, group
    fr_<state>         rate (Hz) per unit over that state's full pseudo-trials
    ccg_<cond>_<state> (n_ctx, n_hpc, 201) float32, lags -100..100 ms, ctx = a, hpc = b,
                       so positive lag = hippocampal spike AFTER cortical spike
    raw_<cond>_<state> same, uncorrected (trial-mean raw CCG, same normalisation)
    ntr_<cond>_<state> pseudo-trials used

Run from the repo root:
    MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736 OPENBLAS_NUM_THREADS=16 \\
        python scripts/pilot_one_probe.py ANPIX43-Cerebellino discoflow-day1 imec0
The MALLOC_* settings make glibc reuse heap memory across chunks instead of mapping fresh
pages for every large temporary. When the server is short of free memory, page faults on
fresh mappings dominate: measured 65 s per chunk without them, 2.5-4 s with them.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg.jitter_ccg import CCGAccumulator                    # noqa: E402

STATES = ["W", "N", "R"]
TRIAL_S, BIN_S, L, KEEP_MS, CHUNK, SEED = 1.0, 0.001, 25, 100, 256, 20261217


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def load_spikes(subject, experiment, probe, units, cache):
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["cluster_id"], units.cluster_id.to_numpy()):
            return [z[f"u{c}"] for c in units.cluster_id]
    sp = D.spike_times(subject, experiment, probe, units.cluster_id)
    missing = [c for c in units.cluster_id if c not in sp]
    if missing:
        raise RuntimeError(f"{len(missing)} parquet units not in the sorting: {missing[:10]}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, cluster_id=units.cluster_id.to_numpy(),
             **{f"u{c}": sp[c] for c in units.cluster_id})
    return [sp[c] for c in units.cluster_id]


def run_condition(Xa, Xb, trials):
    """Jitter-corrected + raw CCG over the given pseudo-trial indices, cropped to +-KEEP_MS."""
    acc = CCGAccumulator(Xa[:, trials].mean(axis=1, dtype=float),
                         Xb[:, trials].mean(axis=1, dtype=float), L)
    for s in range(0, trials.size, CHUNK):
        t = trials[s:s + CHUNK]
        acc.add(Xa[:, t], Xb[:, t])
    r = acc.result(BIN_S)
    keep = np.abs(r["lag_bins"]) <= KEEP_MS
    return r["ccg"][..., keep].astype(np.float32), r["raw"][..., keep].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject"); ap.add_argument("experiment"); ap.add_argument("probe")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "pilot"))
    a = ap.parse_args()
    sep = f"{a.subject}_{a.experiment}_{a.probe}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    units = D.probe_units(a.subject, a.experiment, a.probe)
    units = units[units.group.isin(["ctx", "hpc"])].reset_index(drop=True)
    ia = np.flatnonzero(units.group.to_numpy() == "ctx")
    ib = np.flatnonzero(units.group.to_numpy() == "hpc")
    log(f"{sep}: {ia.size} ctx x {ib.size} hpc units")
    spikes = load_spikes(a.subject, a.experiment, a.probe, units,
                         ROOT / "outputs" / "cache" / f"{sep}_spikes.npz")
    ti = D.trial_info(a.subject, a.experiment)

    res, meta = {}, {"sep": sep, "trial_s": TRIAL_S, "bin_s": BIN_S, "jitter_bins": L,
                     "seed": SEED, "states": {}}
    starts = {}
    for s in STATES:
        lo, hi = D.state_windows(ti, s)
        starts[s] = D.pseudo_trials(lo, hi, TRIAL_S)
        meta["states"][s] = dict(n_windows=int(lo.size), n_trials=int(starts[s].size),
                                 seconds=float((hi - lo).sum()))
    n_match = starts["R"].size
    rng = np.random.default_rng(SEED)
    for s in STATES:
        t0 = time.time()
        X = D.bin_trials(spikes, starts[s], TRIAL_S, BIN_S)
        Xa, Xb = X[ia], X[ib]
        n = starts[s].size
        res[f"fr_{s}"] = X.sum(axis=(1, 2)) / (n * TRIAL_S)
        conds = {"full": np.arange(n),
                 "matched": (np.sort(rng.choice(n, n_match, replace=False))
                             if n > n_match else np.arange(n)),
                 "odd": np.arange(1, n, 2), "even": np.arange(0, n, 2)}
        for c, tr in conds.items():
            res[f"ccg_{c}_{s}"], res[f"raw_{c}_{s}"] = run_condition(Xa, Xb, tr)
            res[f"ntr_{c}_{s}"] = np.int64(tr.size)
        log(f"  {s}: {n} pseudo-trials, {time.time() - t0:.0f} s")
        del X, Xa, Xb

    for col in ["cluster_id", "depth", "histology", "region_base", "group"]:
        res[f"units_{col}"] = units[col].to_numpy().astype(
            str if units[col].dtype == object else units[col].dtype)
    res["lag_ms"] = np.arange(-KEEP_MS, KEEP_MS + 1)
    res["meta"] = np.array(json.dumps(meta))
    f = out / f"{sep}_jccg.npz"
    np.savez_compressed(f, **res)
    log(f"wrote {f}")


if __name__ == "__main__":
    main()
