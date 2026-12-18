"""Cohort run: cortex x hippocampus POPULATION jitter-corrected CCGs, every eligible probe.

Eligible probe: >= 5 cortical and >= 5 hippocampal units in its per-probe PSTH parquet (the
curated unit set), animal in the `standard` cohort of the DisconFlow paper (cohort.py of
the manuscript repo: 28 animals on the standard 12-18 s stimulus schedule; the fast-ISI
animals have no stimulus-free gaps anyway).

Per probe and state (W, N, R): stimulus-free windows between consecutive same-state
stimuli, 1 s pseudo-trials (flowccg.data), populations = summed spike trains:
    cortex:      ctx (all cortical units); ctx:<area> per cortical area when the probe
                 has more than one area with >= 3 units
    hippocampus: hpc (all); CA1, CA3 (CA2+CA3), DG, FC (FC+IG), SUB (SUB/ProS/PRE/POST/PAR), each
                 when >= 3 units
    pairs:       ctx x every hippocampal population, and ctx:<area> x hpc
Raw and PSTH-jitter CCG sums are stored per window (flowccg.population.block_ccgs), for
jitter windows 25, 50, 100, 200 ms, lags +-200 ms. Positive lag = hippocampal population
fires after cortical.

Outputs (git-ignored): outputs/cohort/<subject>_<experiment>_<probe>_popccg.npz,
outputs/cohort/manifest.csv (one row per probe: status, unit counts, minutes per state).
Spike trains of the ctx + hpc units are cached in outputs/cache/ for reruns.

Run from the repo root, at low priority (memory settings: see scripts/pilot_one_probe.py):
    MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736 OPENBLAS_NUM_THREADS=1 \\
        nice -n 19 ionice -c3 python scripts/cohort_population_ccg.py --workers 4
    ... --only ANPIX43-Cerebellino_discoflow-day1_imec0     # one probe
"""
import argparse, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg.population import block_ccgs                       # noqa: E402

DISCO_CODE = Path(os.environ.get("DISCO_CODE", ROOT.parent / "manuscript" / "Disconnection" / "code"))
STATES = ["W", "N", "R"]
LS = (25, 50, 100, 200)
KEEP_MS = 200
MIN_GROUP, MIN_SUB = 5, 3
SUBFIELDS = {"CA1": lambda h: h == "CA1",
             "CA3": lambda h: h in ("CA2", "CA3"),
             "DG": lambda h: h.startswith("DG"),
             "FC": lambda h: h in ("FC", "IG"),
             "SUB": lambda h: h in ("SUB", "ProS", "PRE", "POST", "PAR")}
OUT = ROOT / "outputs" / "cohort"
CACHE = ROOT / "outputs" / "cache"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def eligible_probes():
    """[(sep, n_ctx, n_hpc)] for standard-cohort probes with >= MIN_GROUP of each."""
    os.environ["DISCO_COHORT"] = "standard"
    sys.path.insert(0, str(DISCO_CODE))
    import cohort                                                # manuscript repo, one definition
    rows = []
    for f in sorted(D.PSTH_DIR.glob("*_perCL_avg.parquet")):
        sep = f.name.replace("_perCL_avg.parquet", "")
        if not cohort.in_cohort(sep):
            continue
        s, e, p = sep.split("_")
        u = D.probe_units(s, e, p)
        nc, nh = int((u.group == "ctx").sum()), int((u.group == "hpc").sum())
        if nc >= MIN_GROUP and nh >= MIN_GROUP:
            rows.append((sep, nc, nh))
    return rows


def populations(u):
    ctx = {"ctx": u.index[u.group == "ctx"].to_list()}
    areas = u[u.group == "ctx"].groupby("region_base").groups
    big = {a: list(ix) for a, ix in areas.items() if len(ix) >= MIN_SUB}
    if len(big) > 1:
        ctx.update({f"ctx:{a}": ix for a, ix in big.items()})
    hpc = {"hpc": u.index[u.group == "hpc"].to_list()}
    hh = u[u.group == "hpc"]
    for name, test in SUBFIELDS.items():
        ix = hh.index[hh.histology.map(test).to_numpy(bool)].to_list()
        if len(ix) >= MIN_SUB:
            hpc[name] = ix
    pairs = [("ctx", h) for h in hpc] + [(c, "hpc") for c in ctx if c != "ctx"]
    return ctx, hpc, pairs


def load_spikes(s, e, p, u):
    f = CACHE / f"{s}_{e}_{p}_spikes.npz"
    if f.exists():
        z = np.load(f)
        if set(int(c) for c in z["cluster_id"]) >= set(int(c) for c in u.cluster_id):
            return {int(c): z[f"u{int(c)}"] for c in u.cluster_id}
    sp = D.spike_times(s, e, p, u.cluster_id)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, cluster_id=np.array(sorted(sp)), **{f"u{c}": t for c, t in sp.items()})
    return sp


def one_probe(sep):
    t0 = time.time()
    s, e, p = sep.split("_")
    row = {"sep": sep, "subject": s, "experiment": e, "probe": p}
    try:
        u = D.probe_units(s, e, p)
        u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
        sp = load_spikes(s, e, p, u)
        found = u.cluster_id.map(lambda c: int(c) in sp)
        row["n_missing_units"] = int((~found).sum())
        u = u[found].reset_index(drop=True)
        ctx, hpc, pairs = populations(u)
        row.update(n_ctx=len(ctx["ctx"]), n_hpc=len(hpc["hpc"]),
                   ctx_pops="|".join(ctx), hpc_pops="|".join(hpc))
        ti = D.trial_info(s, e)
        row["isi_median_s"] = float(np.median(np.diff(np.sort(ti.ephys_time.to_numpy(float)))))
        res = {"units_cluster_id": u.cluster_id.to_numpy(), "units_depth": u.depth.to_numpy(),
               "units_histology": u.histology.to_numpy().astype(str),
               "units_region_base": u.region_base.to_numpy().astype(str),
               "units_group": u.group.to_numpy().astype(str)}
        for name, ix in {**ctx, **hpc}.items():
            res[f"members|{name}"] = np.asarray(ix)
        trains = {name: np.sort(np.concatenate([sp[int(u.cluster_id[i])] for i in ix]))
                  for name, ix in {**ctx, **hpc}.items()}
        for st in STATES:
            lo, hi = D.state_windows(ti, st)
            blocks = [D.pseudo_trials([l], [h]) for l, h in zip(lo, hi)]
            blocks = [b for b in blocks if b.size]
            row[f"min_{st}"] = float(sum(b.size for b in blocks)) / 60.0
            row[f"windows_{st}"] = len(blocks)
            if not blocks:
                continue
            starts = np.concatenate(blocks)
            bstart = np.r_[0, np.cumsum([b.size for b in blocks])[:-1]]
            X = {name: D.bin_trials([tr], starts, dtype=np.int32)[0] for name, tr in trains.items()}
            for ca, hb in pairs:
                r = block_ccgs(X[ca], X[hb], bstart, LS, KEEP_MS)
                for k, v in r.items():
                    if k != "lag":
                        res[f"{st}|{ca}|{hb}|{k}"] = v
                res["lag_ms"] = r["lag"]
            res[f"{st}|window_lo"], res[f"{st}|window_hi"] = lo, hi
        res["meta"] = np.array(json.dumps({"sep": sep, "Ls": LS, "keep_ms": KEEP_MS,
                                           "pairs": pairs, "states": STATES}))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{sep}_popccg.npz", **res)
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
    probes = eligible_probes()
    log(f"eligible: {len(probes)} probes, {len({x[0].split('_')[0] for x in probes})} animals")
    todo = [x[0] for x in probes if not a.only or x[0] in a.only]
    rows = []
    # a fresh process per probe returns each probe's memory to the server when it finishes
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(one_probe, sep): sep for sep in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); rows.append(r)
            log(f"[{i}/{len(todo)}] {r['sep']}: {r['status']} ({r['seconds']} s)")
    man = pd.DataFrame(rows).sort_values("sep")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "manifest.csv" if not a.only else "manifest_partial.csv"
    man.to_csv(OUT / name, index=False)
    log(f"done: {(man.status == 'ok').sum()} ok, {(man.status != 'ok').sum()} failed -> {OUT / name}")


if __name__ == "__main__":
    main()
