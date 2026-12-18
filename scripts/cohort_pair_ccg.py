"""Cohort run: every cortex x hippocampus NEURON PAIR, jitter-corrected CCG, per state.

Same 78 probes as the population run (outputs/cohort/manifest.csv, status ok), same unit
sets, same stimulus-free 1 s pseudo-trials per state (W, N, R). Jia et al. (2022) pair
estimator (flowccg.jitter_ccg.MultiCCGAccumulator) at two jitter windows:
    L = 25 ms  -> directed weight over +-13 ms (Jia's setting)
    L = 200 ms -> directed weight over +-100 ms (where the population effect is)
No rate cut here: every pair is stored with both units' rates per state, so the analysis
chooses the criterion.

Per probe -> outputs/pairs/<subject>_<experiment>_<probe>_pairccg.npz:
    units_*                  cluster_id, depth, histology, region_base, group
    ia, ib                   unit indices of the cortical (a) and hippocampal (b) sets
    fr_<state>               rate (Hz) of every unit over the state's pseudo-trials
    ntr_<state>              pseudo-trials
    ccg_<L>_<state>          (n_ctx, n_hpc, 201) float32, lags -100..100 ms, all trials;
                             positive lag = hippocampal spike after cortical spike
    w_<L>_<half>_<state>     (n_ctx, n_hpc) directed weight on odd / even pseudo-trials
                             (jitter PSTH from that half), for split-half reliability
outputs/pairs/manifest.csv: one row per probe (status, pairs, seconds).

Run from the repo root, at low priority (memory settings: see scripts/pilot_one_probe.py):
    MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736 OPENBLAS_NUM_THREADS=2 \\
        nice -n 19 ionice -c3 python scripts/cohort_pair_ccg.py --workers 4
"""
import argparse, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg.jitter_ccg import MultiCCGAccumulator, directed_weight   # noqa: E402

STATES = ["W", "N", "R"]
LS = (25, 200)
WIN = {25: 13, 200: 100}
KEEP_MS, CHUNK = 100, 128
OUT = ROOT / "outputs" / "pairs"
CACHE = ROOT / "outputs" / "cache"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def run(Xa, Xb, trials):
    acc = MultiCCGAccumulator(Xa[:, trials].mean(axis=1, dtype=float),
                              Xb[:, trials].mean(axis=1, dtype=float), LS, KEEP_MS)
    for s in range(0, trials.size, CHUNK):
        t = trials[s:s + CHUNK]
        acc.add(Xa[:, t], Xb[:, t])
    return acc.result()


def one_probe(sep):
    t0 = time.time()
    s, e, p = sep.split("_")
    row = {"sep": sep}
    try:
        u = D.probe_units(s, e, p)
        u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
        z = np.load(CACHE / f"{sep}_spikes.npz")
        have = set(int(c) for c in z["cluster_id"])
        u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
        spikes = [z[f"u{int(c)}"] for c in u.cluster_id]
        ia = np.flatnonzero(u.group.to_numpy() == "ctx")
        ib = np.flatnonzero(u.group.to_numpy() == "hpc")
        row.update(n_ctx=ia.size, n_hpc=ib.size, pairs=ia.size * ib.size)
        ti = D.trial_info(s, e)
        res = {"ia": ia, "ib": ib, "lag_ms": np.arange(-KEEP_MS, KEEP_MS + 1)}
        for col in ["cluster_id", "depth", "histology", "region_base", "group"]:
            v = u[col].to_numpy()
            res[f"units_{col}"] = v.astype(str) if v.dtype == object else v
        for st in STATES:
            lo, hi = D.state_windows(ti, st)
            starts = D.pseudo_trials(lo, hi)
            row[f"ntr_{st}"] = starts.size
            res[f"ntr_{st}"] = np.int64(starts.size)
            if starts.size < 120:                                   # < 2 min of the state
                continue
            X = D.bin_trials(spikes, starts)
            res[f"fr_{st}"] = X.sum(axis=(1, 2)) / starts.size
            Xa, Xb = X[ia], X[ib]
            n = starts.size
            full = run(Xa, Xb, np.arange(n))
            for L in LS:
                res[f"ccg_{L}_{st}"] = full[L].astype(np.float32)
            for half, tr in (("odd", np.arange(1, n, 2)), ("even", np.arange(0, n, 2))):
                r = run(Xa, Xb, tr)
                for L in LS:
                    res[f"w_{L}_{half}_{st}"] = directed_weight(r[L], r["lag"], WIN[L]).astype(np.float32)
            del X, Xa, Xb
        res["meta"] = np.array(json.dumps({"sep": sep, "Ls": LS, "win": WIN, "keep_ms": KEEP_MS}))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{sep}_pairccg.npz", **res)
        row["status"] = "ok"
    except Exception as ex:                                       # one bad probe must not stop the run
        row["status"] = f"error: {ex!r}"
        row["traceback"] = traceback.format_exc(limit=3)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"].assign(pairs=lambda d: d.n_ctx * d.n_hpc)
    todo = man.sort_values("pairs", ascending=False).sep.tolist()   # biggest first, for balance
    if a.only:
        todo = [x for x in todo if x in a.only]
    log(f"{len(todo)} probes, {man[man.sep.isin(todo)].pairs.sum():,} pairs")
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(one_probe, sep): sep for sep in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); rows.append(r)
            log(f"[{i}/{len(todo)}] {r['sep']}: {r['status']} ({r.get('pairs', '?')} pairs, {r['seconds']} s)")
    out = pd.DataFrame(rows).sort_values("sep")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "manifest.csv" if not a.only else "manifest_partial.csv"
    out.to_csv(OUT / name, index=False)
    log(f"done: {(out.status == 'ok').sum()} ok, {(out.status != 'ok').sum()} failed -> {OUT / name}")


if __name__ == "__main__":
    main()
