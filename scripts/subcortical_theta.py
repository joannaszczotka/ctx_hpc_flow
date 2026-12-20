"""Septal and thalamic theta-related units against hippocampus and cortex, per state.

Groups (unit's own histology label): septum = lateral septum (LSc, LSr, LSv) + septofimbrial (SF) + triangular
septal (TRS); anterior thalamus = AD, AV, AM, IAD, LD; reuniens = RE, RH, Xi; supramammillary = SUM, MM.
(The medial septum / diagonal band, the theta pacemaker, is not sampled.)

Per session that has any of these units (every probe of the session, standard cohort):
  theta locking  every septal / thalamic / hippocampal / cortical unit, per state: spike phase of the session's
                 HC scoring channel (band = REM theta peak +-2 Hz; flowccg.theta), PPC1 across windows,
                 preferred phase, Rayleigh p, spike count
  directed order population trains pooled over probes; Jia et al.'s estimator via flowccg.population.block_ccgs
                 (stimulus-free 1 s pseudo-trials per state, blocks = windows, 25 and 200 ms PSTH-jitter):
                 <group> x hippocampus, <group> x cortex, <group> x RSP. Positive weight = <group> leads.
Outputs (git-ignored) in outputs/subcortical/: units_theta.csv, <subject>_<experiment>_pop.npz, manifest.csv.
Run (process name ctxflow_septum):
    NUMPY_MADVISE_HUGEPAGE=0 nohup nice -n 19 ionice -c3 outputs/bin/ctxflow_septum -B \\
        scripts/subcortical_theta.py --workers 3 > outputs/subcortical/run.log 2>&1 &
"""
import argparse, json, re, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg import theta as TH                                 # noqa: E402
from flowccg.population import block_ccgs                       # noqa: E402

GROUPS = {"septum": r"^(LS[crv]?|SF|TRS)$", "anterior thalamus": r"^(AD|AV|AMd|AMv|AM|IAD|LD)$",
          "reuniens": r"^(RE|RH|Xi)$", "supramammillary": r"^(SUM|MM)$"}
STATES = ["W", "N", "R"]
LS, KEEP, MIN_POP = (25, 200), 200, 3
OUT = ROOT / "outputs" / "subcortical"
CACHE = ROOT / "outputs" / "cache"
CACHE2 = ROOT / "outputs" / "cache_extra"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def group_of(h):
    for g, pat in GROUPS.items():
        if re.match(pat, str(h)):
            return g
    return None


def spikes_for(s, e, p, ids):
    for d in (CACHE, CACHE2):
        f = d / f"{s}_{e}_{p}_spikes.npz"
        if f.exists():
            z = np.load(f)
            have = set(int(c) for c in z["cluster_id"])
            if set(int(c) for c in ids) <= have:
                return {int(c): z[f"u{int(c)}"] for c in ids}
    sp = D.spike_times(s, e, p, ids)
    CACHE2.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE2 / f"{s}_{e}_{p}_spikes.npz", cluster_id=np.array(sorted(sp)), **{f"u{c}": t for c, t in sp.items()})
    return sp


def one_session(s, e, probes):
    t0 = time.time()
    urows = []
    try:
        units = []
        for p in probes:
            u = D.probe_units(s, e, p)
            u["probe"] = p
            u["tgroup"] = [group_of(h) for h in u.histology]
            u["role"] = np.where(u.tgroup.notna(), u.tgroup, np.where(u.group.isin(["ctx", "hpc"]), u.group, None))
            u = u[u.role.notna()]
            if len(u):
                sp = spikes_for(s, e, p, u.cluster_id.tolist())
                u = u[u.cluster_id.map(lambda c: int(c) in sp)].copy()
                u["spikes"] = [sp[int(c)] for c in u.cluster_id]
                units.append(u)
        U = pd.concat(units, ignore_index=True)
        ti = D.trial_info(s, e)
        W = {st: D.state_windows(ti, st) for st in STATES}
        # theta locking
        t0h, fs, x = TH.load_hc(s, e)
        f, P = TH.band_power(x, fs, *W["R"], t0h)
        f0 = TH.theta_peak(f, P)
        zz = TH.analytic(x, fs, (f0 - 2, f0 + 2))
        for r in U.itertuples():
            ph = TH.spike_phasors(zz, t0h, fs, r.spikes)
            for st in STATES:
                lo, hi = W[st]
                if lo.size == 0:
                    continue
                lk = TH.locking(ph, TH.window_of(r.spikes, lo, hi), lo.size)
                urows.append(dict(subject=s, experiment=e, probe=r.probe, cluster_id=int(r.cluster_id), role=r.role,
                                  histology=r.histology, region_base=r.region_base, state=st, f0=f0,
                                  minutes=float((hi - lo).sum() / 60), **lk))
        # population directed order
        pops = {g: U[U.role == g] for g in list(GROUPS) + ["hpc", "ctx"]}
        pops["RSP"] = U[(U.role == "ctx") & U.region_base.astype(str).str.startswith("RSP")]
        pops = {g: d for g, d in pops.items() if len(d) >= MIN_POP}
        trains = {g: np.sort(np.concatenate(d.spikes.to_list())) for g, d in pops.items()}
        res = {f"n_units|{g}": np.int64(len(d)) for g, d in pops.items()}
        pairs = [(g, t) for g in GROUPS if g in pops for t in ("hpc", "ctx", "RSP") if t in pops]
        pairs += [("hpc", "ctx")] if ("hpc" in pops and "ctx" in pops) else []
        for st in STATES:
            lo, hi = W[st]
            blocks = [D.pseudo_trials([l], [h]) for l, h in zip(lo, hi)]
            blocks = [b for b in blocks if b.size]
            if sum(b.size for b in blocks) < 120:
                continue
            starts = np.concatenate(blocks)
            bstart = np.r_[0, np.cumsum([b.size for b in blocks])[:-1]]
            X = {g: D.bin_trials([tr], starts, dtype=np.int32)[0] for g, tr in trains.items()}
            for a, b in pairs:
                r = block_ccgs(X[a], X[b], bstart, LS, KEEP)
                for k, v in r.items():
                    if k != "lag":
                        res[f"{st}|{a}|{b}|{k}"] = v
                res["lag_ms"] = r["lag"]
        res["meta"] = np.array(json.dumps({"subject": s, "experiment": e, "pairs": pairs, "Ls": LS, "keep_ms": KEEP, "f0": f0}))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{s}_{e}_pop.npz", **res)
        counts = U.role.value_counts().to_dict()
        return s, e, f"ok ({counts}, {time.time() - t0:.0f} s)", urows, dict(subject=s, experiment=e, status="ok", **{f"n_{k}": v for k, v in counts.items()})
    except Exception as ex:
        return s, e, f"error: {ex!r} {traceback.format_exc(limit=2)}", urows, dict(subject=s, experiment=e, status="error")


def main():
    import os, glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.environ["DISCO_COHORT"] = "standard"
    sys.path.insert(0, str(ROOT.parent / "manuscript" / "Disconnection" / "code"))
    import cohort
    import pyarrow.parquet as pq
    sess = {}
    for f in sorted(D.PSTH_DIR.glob("*_perCL_avg.parquet")):
        sep = f.name.replace("_perCL_avg.parquet", "")
        if not cohort.in_cohort(sep):
            continue
        s, e, p = sep.split("_")
        h = pq.read_table(f, columns=["histology"]).to_pandas().histology.astype(str).unique()
        sess.setdefault((s, e), {"probes": [], "has": False})
        sess[(s, e)]["probes"].append(p)
        if any(group_of(x) for x in h):
            sess[(s, e)]["has"] = True
    jobs = [(s, e, v["probes"]) for (s, e), v in sess.items() if v["has"]]
    log(f"{len(jobs)} sessions with septal / thalamic theta-related units")
    U, M = [], []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_session, *j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            s, e, status, urows, mrow = fu.result()
            U += urows; M.append(mrow)
            log(f"[{k}/{len(jobs)}] {s} {e}: {status[:200]}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(U).to_csv(OUT / "units_theta.csv", index=False)
    pd.DataFrame(M).to_csv(OUT / "manifest.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
