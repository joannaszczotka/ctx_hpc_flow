"""NREM UP-state analysis: is the cortex-leads order UP-onset timing or something finer?

Probes: the population-run probes (outputs/cohort/manifest.csv) with >= 20 cortical units.
Cortical units, ordered by depth, are split into two interleaved halves:
    ctxA  detection half: UP onsets are found on its pooled spikes only
    ctxB  held-out half: its timing is what gets compared with hippocampus
so the measured cortex does not fire at the onset by construction.

UP onset = first ctxA spike after a silence of >= G (G = 50 ms; 80 ms as a check), inside
the same stimulus-free state windows as the other runs (flowccg.data.state_windows).
OFF-period rate and duration are recorded for W, N and R (detector sanity: NREM >> W, R).

For NREM, per probe and G:
    peth|<pop>        mean spike count per 1 ms bin, -300..+700 ms around UP onsets, for
                      ctxA, ctxB, hpc and hippocampal subfields (CA1, DG; >= 3 units)
    up|ctxB|<hpc>|... population CCG sums per window on UP-aligned trials (-0.3..+0.7 s;
                      trials may overlap), jitter L = 25 and 200 ms, both PSTH-jitter
                      (jit<L>: removes the trial-averaged UP-onset envelope) and uniform
                      jitter (jitflat<L>: keeps it, as in the all-NREM runs)
and, without UP alignment (baseline, same populations):
    base|ctxB|<hpc>|... all-NREM 1 s pseudo-trials, as in scripts/cohort_population_ccg.py
Positive lag = hippocampal population fires after cortical.

Outputs (git-ignored): outputs/upstates/<sep>_upccg.npz, outputs/upstates/manifest.csv.
Run from the repo root, at low priority (spike trains come from outputs/cache/):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 nice -n 19 ionice -c3 \\
        python scripts/nrem_upstate_ccg.py --workers 4
"""
import argparse, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                    # noqa: E402
from flowccg.population import block_ccgs                        # noqa: E402
from flowccg.upstates import off_periods, aligned_starts, bin_overlapping   # noqa: E402

GAPS = (0.05, 0.08)
LS = (25, 200)
KEEP_MS = 200
MIN_CTX, MIN_SUB = 20, 3
PRE, POST = 0.3, 0.7
SUBFIELDS = {"CA1": lambda h: h == "CA1", "DG": lambda h: h.startswith("DG")}
OUT = ROOT / "outputs" / "upstates"
CACHE = ROOT / "outputs" / "cache"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def one_probe(sep):
    t0 = time.time()
    s, e, p = sep.split("_")
    row = {"sep": sep, "subject": s}
    try:
        u = D.probe_units(s, e, p)
        u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
        z = np.load(CACHE / f"{sep}_spikes.npz")
        have = set(int(c) for c in z["cluster_id"])
        u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
        ctx = u[u.group == "ctx"].sort_values("depth").index.to_numpy()
        hpc = u[u.group == "hpc"]
        pops = {"ctxA": ctx[0::2], "ctxB": ctx[1::2], "hpc": hpc.index.to_numpy()}
        for name, test in SUBFIELDS.items():
            ix = hpc.index[hpc.histology.map(test).to_numpy(bool)].to_numpy()
            if ix.size >= MIN_SUB:
                pops[name] = ix
        row.update(n_ctxA=pops["ctxA"].size, n_ctxB=pops["ctxB"].size, n_hpc=pops["hpc"].size,
                   hpc_pops="|".join(k for k in pops if k not in ("ctxA", "ctxB")))
        trains = {k: np.sort(np.concatenate([z[f"u{int(u.cluster_id[i])}"] for i in ix]))
                  for k, ix in pops.items()}
        ti = D.trial_info(s, e)
        win = {st: D.state_windows(ti, st) for st in ("W", "N", "R")}
        res = {f"members|{k}": v for k, v in pops.items()}
        res["units_cluster_id"] = u.cluster_id.to_numpy()
        hb_pops = [k for k in pops if k not in ("ctxA", "ctxB")]

        # detector sanity: OFF rate and duration by state
        for G in GAPS:
            for st, (lo, hi) in win.items():
                minutes = float((hi - lo).sum()) / 60
                o_s, o_e, _ = off_periods(trains["ctxA"], lo, hi, G)
                row[f"off{int(G * 1000)}_per_min_{st}"] = o_s.size / minutes if minutes > 0 else np.nan
                row[f"off{int(G * 1000)}_dur_ms_{st}"] = float(np.median(o_e - o_s) * 1000) if o_s.size else np.nan

        lo, hi = win["N"]
        row["min_N"] = float((hi - lo).sum()) / 60
        if row["min_N"] < 2:
            raise RuntimeError("less than 2 min of NREM")

        # baseline: all-NREM pseudo-trials, held-out cortex x hippocampal populations
        blocks = [D.pseudo_trials([l], [h]) for l, h in zip(lo, hi)]
        blocks = [b for b in blocks if b.size]
        starts = np.concatenate(blocks)
        bstart = np.r_[0, np.cumsum([b.size for b in blocks])[:-1]]
        Xb = {k: D.bin_trials([trains[k]], starts, dtype=np.int32)[0] for k in ["ctxB"] + hb_pops}
        for hb in hb_pops:
            r = block_ccgs(Xb["ctxB"], Xb[hb], bstart, LS, KEEP_MS, flat=False)
            for k, v in r.items():
                if k != "lag":
                    res[f"base|ctxB|{hb}|{k}"] = v
            res["lag_ms"] = r["lag"]

        # UP-aligned trials
        for G in GAPS:
            tag = f"G{int(G * 1000)}"
            _, onset, wi = off_periods(trains["ctxA"], lo, hi, G)
            st_, wi_ = aligned_starts(onset, wi, lo, hi, PRE, POST)
            res[f"{tag}|n_up"] = np.int64(st_.size)
            row[f"n_up_{tag}"] = int(st_.size)
            if st_.size < 100:
                continue
            Xu = {k: bin_overlapping(trains[k], st_) for k in pops}
            for k, X in Xu.items():
                res[f"{tag}|peth|{k}"] = X.mean(axis=0).astype(np.float32)
            # blocks = the stimulus-free window each onset came from (for window bootstrap)
            bs = np.r_[0, np.flatnonzero(np.diff(wi_)) + 1]
            for hb in hb_pops:
                r = block_ccgs(Xu["ctxB"], Xu[hb], bs, LS, KEEP_MS, flat=True)
                for k, v in r.items():
                    if k != "lag":
                        res[f"{tag}|up|ctxB|{hb}|{k}"] = v
        res["meta"] = np.array(json.dumps({"sep": sep, "gaps": GAPS, "Ls": LS, "pre": PRE, "post": POST,
                                           "keep_ms": KEEP_MS, "hpc_pops": hb_pops}))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{sep}_upccg.npz", **res)
        row["status"] = "ok"
    except Exception as ex:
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
    man = man[(man.status == "ok") & (man.n_ctx >= MIN_CTX)]
    todo = man.sep.tolist() if not a.only else [x for x in man.sep if x in a.only]
    log(f"{len(todo)} probes, {man[man.sep.isin(todo)].subject.nunique()} animals")
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(one_probe, sep): sep for sep in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); rows.append(r)
            log(f"[{i}/{len(todo)}] {r['sep']}: {r['status']} ({r['seconds']} s)")
    out = pd.DataFrame(rows).sort_values("sep")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "manifest.csv" if not a.only else "manifest_partial.csv"
    out.to_csv(OUT / name, index=False)
    log(f"done: {(out.status == 'ok').sum()} ok, {(out.status != 'ok').sum()} failed -> {OUT / name}")


if __name__ == "__main__":
    main()
