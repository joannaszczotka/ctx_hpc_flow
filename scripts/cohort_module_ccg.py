"""Full directed connectivity matrices for Jia et al.'s (2022) module clustering, stimulus trials.

Per probe, every pair among its cortical AND hippocampal units (cortex x cortex, hippocampus x
hippocampus, cortex x hippocampus), Jia's estimator exactly as in scripts/cohort_stim_pair_ccg.py:
onset-aligned 1 s trials, condition = stimulus type x state (>= 10 trials), PSTH-jitter (25 ms) and
normalisation within each condition, equal-weight mean over conditions; directed weight = sum of
the corrected CCG over (0, 13] ms minus over [-13, 0) ms. Click/puff spikes in 195-220 ms are zeroed.
Windows: post [0, 1000) ms (stimulus) and pre [-1000, 0) ms (ongoing, same trials).

The matrix is source x target: W[i, j] > 0 when unit i leads unit j; W[j, i] = -W[i, j].
Clustering itself (PCA 80 % + consensus k-means + Ward, as in the paper's code) is done in
notebooks/jia_modules.ipynb from these matrices.

Per probe -> outputs/modules/<subject>_<experiment>_<probe>_wmat.npz:
    units_*                    cluster_id, depth, histology, region_base, group
    conds                      json {state: {stim: n_trials}}
    W_<st>_<win>               (n_units, n_units) float32 directed weights
    fr_<st>_<win>              rate (Hz) per unit over the state's used trials
outputs/modules/manifest.csv
Run (polite, process name ctxflow_modules):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nohup nice -n 19 ionice -c3 \\
        outputs/bin/ctxflow_modules -B scripts/cohort_module_ccg.py --workers 3 > outputs/modules/run.log 2>&1 &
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
WINDOWS = {"pre": -1.0, "post": 0.0}
L, WIN, CHUNK, MIN_TR = 25, 13, 128, 10
MASK_STIMS = {"click", "puff", "fast_isi_click"}
MASK_MS = (195, 220)
OUT = ROOT / "outputs" / "modules"
CACHE = ROOT / "outputs" / "cache"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def weight_matrix(X, trials):
    acc = MultiCCGAccumulator(X[:, trials].mean(axis=1, dtype=float), X[:, trials].mean(axis=1, dtype=float), (L,), WIN)
    for s in range(0, trials.size, CHUNK):
        acc.add(X[:, trials[s:s + CHUNK]], X[:, trials[s:s + CHUNK]])
    r = acc.result()
    w = directed_weight(r[L], r["lag"], WIN)
    np.fill_diagonal(w, 0.0)
    return w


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
        row.update(n_units=len(u), n_ctx=int((u.group == "ctx").sum()), n_hpc=int((u.group == "hpc").sum()))
        ti = D.trial_info(s, e)
        ti = ti[ti.state.isin(STATES)].sort_values("ephys_time").reset_index(drop=True)
        n_cond = ti.groupby(["state", "stimulus"]).size()
        conds = {st: {stim: int(n) for (s_, stim), n in n_cond.items() if s_ == st and n >= MIN_TR} for st in STATES}
        res = {"conds": np.array(json.dumps(conds))}
        for col in ["cluster_id", "depth", "histology", "region_base", "group"]:
            v = u[col].to_numpy()
            res[f"units_{col}"] = v.astype(str) if v.dtype == object else v
        for win, off in WINDOWS.items():
            X = D.bin_trials(spikes, ti.ephys_time.to_numpy(float) + off)
            if win == "post":
                X[:, ti.stimulus.isin(MASK_STIMS).to_numpy(), MASK_MS[0]:MASK_MS[1]] = 0
            for st in STATES:
                if not conds[st]:
                    continue
                ws, used = [], []
                for stim in conds[st]:
                    tr = np.flatnonzero(((ti.state == st) & (ti.stimulus == stim)).to_numpy())
                    used.append(tr)
                    ws.append(weight_matrix(X, tr))
                used = np.concatenate(used)
                res[f"W_{st}_{win}"] = np.nanmean(ws, axis=0).astype(np.float32)
                res[f"fr_{st}_{win}"] = X[:, used].sum(axis=(1, 2)) / used.size
            del X
        res["meta"] = np.array(json.dumps({"sep": sep, "L": L, "win_ms": WIN, "windows": WINDOWS, "min_tr": MIN_TR,
                                           "mask_stims": sorted(MASK_STIMS), "mask_ms": MASK_MS}))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{sep}_wmat.npz", **res)
        row["status"] = "ok"
    except Exception as ex:
        row["status"] = f"error: {ex!r}"
        row["traceback"] = traceback.format_exc(limit=3)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"].assign(n=lambda d: d.n_ctx + d.n_hpc)
    todo = man.sort_values("n", ascending=False).sep.tolist()
    if a.only:
        todo = [x for x in todo if x in a.only]
    log(f"{len(todo)} probes, {int((man[man.sep.isin(todo)].n * (man[man.sep.isin(todo)].n - 1) / 2).sum()):,} unit pairs")
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(one_probe, sep): sep for sep in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); rows.append(r)
            log(f"[{i}/{len(todo)}] {r['sep']}: {r['status']} ({r.get('n_units', '?')} units, {r['seconds']} s)")
    out = pd.DataFrame(rows).sort_values("sep")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / ("manifest.csv" if not a.only else "manifest_partial.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
