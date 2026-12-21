"""Area populations on STIMULUS TRIALS: cortex x cortex, cortex x hippocampus and subfield x subfield directed order.

Populations as in scripts/cortex_area_pops.py --hpc: per probe, every cortical area and every hippocampal subfield label
with >= MIN_UNITS units (summed train), plus one pooled population of all hippocampal units of the probe ("<probe>:HPC").
Pairs: every pair of populations except the pooled hippocampal population with hippocampal populations.

Trials and conditions as in scripts/cohort_stim_pair_ccg.py (Jia et al. design): the 1 s after stimulus onset; a condition
is one stimulus type within one state (W, N, R; trial_info.csv), >= MIN_TR trials; for click / puff / fast_isi_click the
spikes in [195, 220) ms are set to zero. Jia et al.'s estimator with the PSTH-jitter computed from the condition's trials,
25 and 200 ms jitter.

Stored per pair and condition, per trial t (so any subset of trials can be combined exactly later):
    d<L>[t] = sum over lags of s(lag) * (raw_t(lag) - jit_t(lag)) / (T - |lag|),  s = +1 for lag 1..W, -1 for -W..-1
    (W = 13 for L = 25, 100 for L = 200), spa[t], spb[t] = spikes of a / b.
The directed weight of a trial set S is sum_S d / n_S / sqrt(fa_S * fb_S) / W, fa_S = sum_S spa / (n_S * T * 1 ms) in Hz,
i.e. exactly directed_weight(corrected(...)) of the pooled trials (Jia et al.'s mean over the W lags); > 0 = a leads b. Also the condition's summed raw and jitter
CCGs (lags +-150 ms) for plotting.

Outputs (git-ignored) in outputs/area_pops_stim/: <subject>_<experiment>_stimareas.npz, pops.csv, manifest.csv.
Run (process name ctxflow_stimareas):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 setsid nohup nice -n 19 ionice -c3 outputs/bin/ctxflow_stimareas -B \\
        scripts/area_pops_stim.py --workers 3 > outputs/area_pops_stim/run.log 2>&1 < /dev/null &
"""
import argparse, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                            # noqa: E402
from flowccg.jitter_ccg import nfft_for, lags, jitter_expectation       # noqa: E402

STATES = ["W", "N", "R"]
LS = {25: 13, 200: 100}
KEEP, MIN_UNITS, MIN_TR, T = 150, 5, 10, 1000
MASK_STIMS = {"click", "puff", "fast_isi_click"}
MASK_MS = (195, 220)
OUT = ROOT / "outputs" / "area_pops_stim"
CACHE, CACHE2 = ROOT / "outputs" / "cache", ROOT / "outputs" / "cache_extra"

NFFT = nfft_for(T)
_LG = lags(T)
_KEEP = np.abs(_LG) <= KEEP
IDX = np.r_[NFFT - (T - 1):NFFT, 0:T][_KEEP]
LAG = _LG[_KEEP]
KERN = {L: (((LAG >= 1) & (LAG <= W)).astype(float) - ((LAG <= -1) & (LAG >= -W)).astype(float)) / (T - np.abs(LAG))
        for L, W in LS.items()}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def spikes_for(s, e, p, ids):
    for d in (CACHE, CACHE2):
        f = d / f"{s}_{e}_{p}_spikes.npz"
        if f.exists():
            z = np.load(f); have = set(int(c) for c in z["cluster_id"])
            if set(int(c) for c in ids) <= have:
                return {int(c): z[f"u{int(c)}"] for c in ids}
    return D.spike_times(s, e, p, ids)                 # read-only here: the cache is written by the stimulus-free runs


def populations(s, e, probes):
    pops, prow, group = {}, [], {}
    for p in probes:
        u0 = D.probe_units(s, e, p)
        for grp in ("ctx", "hpc"):
            u = u0[u0.group == grp]
            if u.empty:
                continue
            sets = [(area, g) for area, g in u.groupby("region_base")]
            if grp == "hpc":
                sets.append(("HPC", u))
            for area, g in sets:
                if len(g) < MIN_UNITS:
                    continue
                sp = spikes_for(s, e, p, g.cluster_id.tolist())
                trs = [sp[int(c)] for c in g.cluster_id if int(c) in sp]
                if len(trs) < MIN_UNITS:
                    continue
                name = f"{p}:{area}"
                pops[name] = np.sort(np.concatenate(trs)); group[name] = grp
                prow.append(dict(subject=s, experiment=e, pop=name, probe=p, area=area, group=grp, n_units=len(trs),
                                 depth_mean=float(g.depth.mean())))
    return pops, prow, group


def one_session(s, e, probes):
    t0 = time.time()
    try:
        pops, prow, group = populations(s, e, probes)
        names = sorted(pops)
        pooled = lambda n: n.endswith(":HPC")
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
                 if not ((pooled(a) and group[b] == "hpc") or (pooled(b) and group[a] == "hpc"))]
        if not pairs:
            return s, e, "no pairs", prow, None
        ti = D.trial_info(s, e)
        ti = ti[ti.state.isin(STATES)].sort_values("ephys_time").reset_index(drop=True)
        n_cond = ti.groupby(["state", "stimulus"]).size()
        conds = {st: {stim: int(n) for (s_, stim), n in n_cond.items() if s_ == st and n >= MIN_TR} for st in STATES}
        starts = ti.ephys_time.to_numpy(float)
        X = D.bin_trials([pops[n] for n in names], starts, dtype=np.int32).astype(float)   # (pops, trials, 1000)
        m = ti.stimulus.isin(MASK_STIMS).to_numpy()
        X[:, m, MASK_MS[0]:MASK_MS[1]] = 0
        pos = {n: i for i, n in enumerate(names)}
        res = {"lag_ms": LAG}
        for st in STATES:
            for stim in conds[st]:
                tr = np.flatnonzero(((ti.state == st) & (ti.stimulus == stim)).to_numpy())
                Xc = X[:, tr]                                                   # (pops, n_tr, T)
                F = np.fft.rfft(Xc, NFFT, axis=-1)
                FJ = {L: np.fft.rfft(jitter_expectation(Xc, L), NFFT, axis=-1) for L in LS}
                sp = Xc.sum(axis=-1)
                for a, b in pairs:
                    i, j = pos[a], pos[b]
                    k = f"{st}|{stim}|{a}|{b}|"
                    raw = np.fft.irfft(np.conj(F[i]) * F[j], NFFT, axis=-1)[:, IDX]
                    res[k + "raw"] = raw.sum(axis=0).astype(np.float32)
                    for L in LS:
                        jit = np.fft.irfft(np.conj(FJ[L][i]) * FJ[L][j], NFFT, axis=-1)[:, IDX]
                        res[k + f"d{L}"] = ((raw - jit) @ KERN[L]).astype(np.float64)
                        res[k + f"j{L}"] = jit.sum(axis=0).astype(np.float32)
                    res[k + "spa"] = sp[i].astype(np.float32); res[k + "spb"] = sp[j].astype(np.float32)
        res["meta"] = np.array(json.dumps({"subject": s, "experiment": e, "pops": names, "pairs": pairs, "conds": conds,
                                           "Ls": LS, "keep_ms": KEEP, "min_tr": MIN_TR, "mask_stims": sorted(MASK_STIMS),
                                           "mask_ms": MASK_MS}))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{s}_{e}_stimareas.npz", **res)
        nc = sum(len(v) for v in conds.values())
        return s, e, f"ok ({len(names)} populations, {len(pairs)} pairs, {nc} conditions, {time.time() - t0:.0f} s)", prow, \
            dict(subject=s, experiment=e, n_pops=len(names), n_pairs=len(pairs), n_conds=nc)
    except Exception as ex:
        return s, e, f"error: {ex!r} {traceback.format_exc(limit=2)}", [], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    os.environ["DISCO_COHORT"] = "standard"
    sys.path.insert(0, str(ROOT.parent / "manuscript" / "Disconnection" / "code"))
    import cohort
    sess = {}
    for f in sorted(D.PSTH_DIR.glob("*_perCL_avg.parquet")):
        sep = f.name.replace("_perCL_avg.parquet", "")
        if cohort.in_cohort(sep):
            s, e, p = sep.split("_")
            sess.setdefault((s, e), []).append(p)
    jobs = [(s, e, ps) for (s, e), ps in sess.items()]
    if a.only:
        jobs = [j for j in jobs if f"{j[0]}_{j[1]}" in a.only]
    log(f"{len(jobs)} sessions")
    P, M = [], []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_session, *j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            s, e, status, prow, mrow = fu.result()
            P += prow
            if mrow: M.append(mrow)
            log(f"[{k}/{len(jobs)}] {s} {e}: {status[:200]}")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if not a.only else "_partial"
    pd.DataFrame(P).to_csv(OUT / f"pops{tag}.csv", index=False)
    pd.DataFrame(M).to_csv(OUT / f"manifest{tag}.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
