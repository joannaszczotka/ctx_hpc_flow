"""Cohort run on STIMULUS TRIALS: every cortex x hippocampus neuron pair, Jia et al. (2022) design.

Trials are aligned to stimulus onset, as in the paper (their 2 s drifting gratings). A condition is
one stimulus type (click, flash, puff, movie) within one state (W, N, R; trial_info.csv labels,
trials labelled arousal / D / IS / T are not used). As in the paper, each pair's CCG is
jitter-corrected and normalised within each condition (PSTH-jitter from that condition's trials)
and then averaged across conditions with equal weight.

Two 1 s windows per trial:
    post   [0, 1000) ms from stimulus onset (the stimulus period)
    pre    [-1000, 0) ms, same trials, before the stimulus (ongoing activity, same state)
For click and puff, spikes in [195, 220) ms after onset are set to zero in every unit (the
stimulus-offset transient window used for the PSTH trees); raw and jitter terms both see the
masked trains. Conditions need >= MIN_TR trials.

Jitter windows: L = 25 ms (weight over +-13 ms, the paper's setting) and L = 200 ms (+-100 ms).

Per probe -> outputs/stim_pairs/<subject>_<experiment>_<probe>_stimpairccg.npz:
    units_*, ia, ib, lag_ms            as in outputs/pairs/
    conds                              json: {state: {stim: n_trials}} of the conditions used
    fr_<st>_<win>                      rate (Hz) of every unit over the state's used trials
    fr_<stim>_<st>_<win>               same per condition
    ccg_<L>_<st>_<win>                 (n_ctx, n_hpc, 201) float32, equal-weight mean over conditions;
                                       positive lag = hippocampal spike after cortical spike
    w_<L>_<half>_<st>_<win>            odd / even trials of every condition, mean over conditions
    wc_<L>_<stim>_<st>_<win>           (n_ctx, n_hpc) directed weight of one condition
    wm_<L>_<stim>_<st>_<win>           W and N only: the condition re-run on a random subset of
                                       as many trials as REM has for that stimulus (if REM has
                                       >= MIN_TR), for trial-count-matched state comparisons
outputs/stim_pairs/manifest.csv: one row per probe.

Run from the repo root, at low priority:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nohup nice -n 19 ionice -c3 \\
        python scripts/cohort_stim_pair_ccg.py --workers 4 > outputs/stim_pairs/run.log 2>&1 &
"""
import argparse, json, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg.jitter_ccg import MultiCCGAccumulator, directed_weight   # noqa: E402

STATES = ["W", "N", "R"]
WINDOWS = {"pre": -1.0, "post": 0.0}                            # window start relative to onset (s)
LS = (25, 200)
WIN = {25: 13, 200: 100}
KEEP_MS, CHUNK = 100, 128
MIN_TR = 10
MASK_STIMS = {"click", "puff", "fast_isi_click"}
MASK_MS = (195, 220)
OUT = ROOT / "outputs" / "stim_pairs"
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


def weights(r):
    return {L: directed_weight(r[L], r["lag"], WIN[L]).astype(np.float32) for L in LS}


def one_probe(sep):
    t0 = time.time()
    s, e, p = sep.split("_")
    row = {"sep": sep}
    rng = np.random.default_rng(zlib.crc32(sep.encode()))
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
        ti = ti[ti.state.isin(STATES)].sort_values("ephys_time").reset_index(drop=True)
        res = {"ia": ia, "ib": ib, "lag_ms": np.arange(-KEEP_MS, KEEP_MS + 1)}
        for col in ["cluster_id", "depth", "histology", "region_base", "group"]:
            v = u[col].to_numpy()
            res[f"units_{col}"] = v.astype(str) if v.dtype == object else v
        n_cond = ti.groupby(["state", "stimulus"]).size()
        conds = {st: {stim: int(n) for (s_, stim), n in n_cond.items() if s_ == st and n >= MIN_TR}
                 for st in STATES}
        res["conds"] = np.array(json.dumps(conds))
        for st in STATES:
            row[f"conds_{st}"] = len(conds[st])
            row[f"trials_{st}"] = sum(conds[st].values())
        for win, off in WINDOWS.items():
            starts = ti.ephys_time.to_numpy(float) + off
            X = D.bin_trials(spikes, starts)                     # (units, all trials, 1000)
            if win == "post":
                m = ti.stimulus.isin(MASK_STIMS).to_numpy()
                X[:, m, MASK_MS[0]:MASK_MS[1]] = 0
            Xa, Xb = X[ia], X[ib]
            for st in STATES:
                if not conds[st]:
                    continue
                ccg = {L: [] for L in LS}
                half = {(L, h): [] for L in LS for h in ("odd", "even")}
                used = []
                for stim, n in conds[st].items():
                    tr = np.flatnonzero(((ti.state == st) & (ti.stimulus == stim)).to_numpy())
                    used.append(tr)
                    res[f"fr_{stim}_{st}_{win}"] = X[:, tr].sum(axis=(1, 2)) / tr.size
                    r = run(Xa, Xb, tr)
                    w = weights(r)
                    for L in LS:
                        ccg[L].append(r[L])
                        res[f"wc_{L}_{stim}_{st}_{win}"] = w[L]
                    for h, sub in (("odd", tr[1::2]), ("even", tr[0::2])):
                        wh = weights(run(Xa, Xb, sub))
                        for L in LS:
                            half[(L, h)].append(wh[L])
                    n_r = conds["R"].get(stim, 0)
                    if st in ("W", "N") and n_r >= MIN_TR and tr.size > n_r:
                        wm = weights(run(Xa, Xb, np.sort(rng.choice(tr, n_r, replace=False))))
                        for L in LS:
                            res[f"wm_{L}_{stim}_{st}_{win}"] = wm[L]
                used = np.concatenate(used)
                res[f"fr_{st}_{win}"] = X[:, used].sum(axis=(1, 2)) / used.size
                for L in LS:
                    res[f"ccg_{L}_{st}_{win}"] = np.nanmean(ccg[L], axis=0).astype(np.float32)
                    for h in ("odd", "even"):
                        res[f"w_{L}_{h}_{st}_{win}"] = np.nanmean(half[(L, h)], axis=0).astype(np.float32)
            del X, Xa, Xb
        res["meta"] = np.array(json.dumps({"sep": sep, "Ls": LS, "win": WIN, "keep_ms": KEEP_MS,
                                           "windows": WINDOWS, "min_tr": MIN_TR,
                                           "mask_stims": sorted(MASK_STIMS), "mask_ms": MASK_MS}))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{sep}_stimpairccg.npz", **res)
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
