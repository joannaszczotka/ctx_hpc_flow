"""Cortex x cortex directed order between area populations, across and within probes, per state.

Per session (standard cohort; every probe of the session), every cortical area on every probe with >= MIN_UNITS units
(the unit's region_base label; flowccg.data.CORTEX) forms one population (summed spike train). For every pair of such
populations, Jia et al.'s estimator via flowccg.population.block_ccgs on the stimulus-free 1 s pseudo-trials of each
state (blocks = windows), 25 and 200 ms PSTH-jitter, lags +-150 ms. Pairs are stored once (A, B) with A before B in
the sorted population list; weight > 0 = A leads. Pairs on the same probe are kept and flagged.

Outputs (git-ignored) in outputs/cortex_areas/: <subject>_<experiment>_areas.npz, pops.csv (one row per population),
manifest.csv. Run (process name ctxflow_carea):
    NUMPY_MADVISE_HUGEPAGE=0 nohup nice -n 19 ionice -c3 outputs/bin/ctxflow_carea -B \\
        scripts/cortex_area_pops.py --workers 3 > outputs/cortex_areas/run.log 2>&1 &

--hpc: the same, adding hippocampal populations (flowccg.data.HIPPOCAMPUS): one per subfield label on each probe with
>= MIN_UNITS units, plus one pooled population of all hippocampal units of the probe ("<probe>:HPC"). Only pairs that
involve hippocampus are computed (cortex x hippocampus, and subfield x subfield; the pooled population is not paired
with hippocampal populations), for every standard-cohort session with at least one probe; cortex x cortex pairs are
the ones above. Outputs in outputs/area_pops_hpc/ (<subject>_<experiment>_hpcareas.npz, pops.csv, manifest.csv).
Process name ctxflow_hpcareas.
"""
import argparse, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg.population import block_ccgs                       # noqa: E402

STATES = ["W", "N", "R"]
LS, KEEP, MIN_UNITS = (25, 200), 150, 5
OUT = ROOT / "outputs" / "cortex_areas"
OUT_HPC = ROOT / "outputs" / "area_pops_hpc"
CACHE, CACHE2 = ROOT / "outputs" / "cache", ROOT / "outputs" / "cache_extra"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def spikes_for(s, e, p, ids):
    for d in (CACHE, CACHE2):
        f = d / f"{s}_{e}_{p}_spikes.npz"
        if f.exists():
            z = np.load(f); have = set(int(c) for c in z["cluster_id"])
            if set(int(c) for c in ids) <= have:
                return {int(c): z[f"u{int(c)}"] for c in ids}
    sp = D.spike_times(s, e, p, ids)
    CACHE2.mkdir(parents=True, exist_ok=True)
    f = CACHE2 / f"{s}_{e}_{p}_spikes.npz"
    old = {}
    if f.exists():
        z = np.load(f); old = {int(c): z[f"u{int(c)}"] for c in z["cluster_id"]}
    old.update(sp)
    np.savez(f, cluster_id=np.array(sorted(old)), **{f"u{c}": t for c, t in old.items()})
    return sp


def one_session(s, e, probes, hpc=False):
    t0 = time.time()
    try:
        pops, prow, group = {}, [], {}
        for p in probes:
            u0 = D.probe_units(s, e, p)
            for grp in (("ctx", "hpc") if hpc else ("ctx",)):
                u = u0[u0.group == grp]
                if u.empty:
                    continue
                sets = [(area, g) for area, g in u.groupby("region_base")]
                if grp == "hpc":
                    sets.append(("HPC", u))                         # pooled hippocampus of this probe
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
        names = sorted(pops)
        if len(names) < 2:
            return s, e, "fewer than 2 area populations", prow, None
        ti = D.trial_info(s, e)
        res = {}
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        if hpc:
            pooled = lambda n: n.endswith(":HPC")
            pairs = [(a, b) for a, b in pairs
                     if (group[a] == "hpc") != (group[b] == "hpc")                       # cortex x hippocampus
                     or (group[a] == group[b] == "hpc" and not pooled(a) and not pooled(b))]  # subfield x subfield
            if not pairs:
                return s, e, "no hippocampal pairs", prow, None
        for st in STATES:
            lo, hi = D.state_windows(ti, st)
            blocks = [D.pseudo_trials([l], [h]) for l, h in zip(lo, hi)]
            blocks = [b for b in blocks if b.size]
            if sum(b.size for b in blocks) < 120:
                continue
            starts = np.concatenate(blocks)
            bstart = np.r_[0, np.cumsum([b.size for b in blocks])[:-1]]
            X = {n: D.bin_trials([pops[n]], starts, dtype=np.int32)[0] for n in names}
            for a, b in pairs:
                r = block_ccgs(X[a], X[b], bstart, LS, KEEP)
                for k, v in r.items():
                    if k != "lag":
                        res[f"{st}|{a}|{b}|{k}"] = v
                res["lag_ms"] = r["lag"]
        res["meta"] = np.array(json.dumps({"subject": s, "experiment": e, "pops": names, "pairs": pairs, "Ls": LS, "keep_ms": KEEP}))
        od = OUT_HPC if hpc else OUT
        od.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(od / (f"{s}_{e}_hpcareas.npz" if hpc else f"{s}_{e}_areas.npz"), **res)
        return s, e, f"ok ({len(names)} populations, {len(pairs)} pairs, {time.time() - t0:.0f} s)", prow, dict(subject=s, experiment=e, n_pops=len(names), n_pairs=len(pairs))
    except Exception as ex:
        return s, e, f"error: {ex!r} {traceback.format_exc(limit=2)}", [], None


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--hpc", action="store_true", help="add hippocampal populations (pairs involving hippocampus only)")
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
    jobs = [(s, e, ps, a.hpc) for (s, e), ps in sess.items() if len(ps) >= (1 if a.hpc else 2)]
    if a.only:
        jobs = [j for j in jobs if f"{j[0]}_{j[1]}" in a.only]
    log(f"{len(jobs)} sessions" + (" (with hippocampal populations)" if a.hpc else " with >= 2 probes"))
    P, M = [], []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_session, *j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            s, e, status, prow, mrow = fu.result()
            P += prow
            if mrow: M.append(mrow)
            log(f"[{k}/{len(jobs)}] {s} {e}: {status[:160]}")
    od = OUT_HPC if a.hpc else OUT
    od.mkdir(parents=True, exist_ok=True)
    tag = "" if not a.only else "_partial"
    pd.DataFrame(P).to_csv(od / f"pops{tag}.csv", index=False)
    pd.DataFrame(M).to_csv(od / f"manifest{tag}.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
