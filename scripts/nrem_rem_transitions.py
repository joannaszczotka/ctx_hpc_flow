"""Cortex -> hippocampus order across NREM -> REM transitions (and REM exits).

States are scored per stimulus (trial_info.csv). A REM ENTRY is the first stimulus of a run of >= MIN_R
REM-scored stimuli, preceded by >= MIN_N NREM stimuli within the PRE_SPAN stimuli before it, with only
intermediate labels (IS, T) between the last NREM and the first REM stimulus. A REM EXIT is the first
non-REM stimulus after a run of >= MIN_R REM stimuli.

Every stimulus-free gap (consecutive stimuli 12-18 s apart, 2 s margins, cut into 1 s pseudo-trials) gets
its position relative to each entry / exit: gap k lies between stimulus i+k-1 and i+k, so k = 0 is the gap
just before the first REM stimulus (the transition), k < 0 before, k > 0 after. Gaps keep the states of
their two bounding stimuli.

Per probe and gap (flowccg.population.block_ccgs, blocks = gaps): raw and PSTH-jitter (25 and 200 ms)
population CCG sums, cortex x hippocampus (and cortex x CA1, RSP x hippocampus when present), spike
counts; per session and gap: theta (5-10 Hz) / delta (1-4 Hz) power of the scoring HC channel.

Outputs (git-ignored): outputs/transitions/<sep>_trans.npz, outputs/transitions/gaps.csv, manifest.csv.
Run (process name ctxflow_trans):
    NUMPY_MADVISE_HUGEPAGE=0 nohup nice -n 19 ionice -c3 outputs/bin/ctxflow_trans -B \\
        scripts/nrem_rem_transitions.py --workers 3 > outputs/transitions/run.log 2>&1 &
"""
import argparse, itertools, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg import theta as TH                                 # noqa: E402
from flowccg.population import block_ccgs                       # noqa: E402

MIN_R, MIN_N, PRE_SPAN, K = 3, 3, 8, 8
ISI, MARGIN = (12.0, 18.0), 2.0
LS, KEEP = (25, 200), 150
INTERMEDIATE = {"IS", "T"}
OUT = ROOT / "outputs" / "transitions"
CACHE = ROOT / "outputs" / "cache"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def events(states):
    """Indices of REM entries and exits in the stimulus sequence."""
    ent, ex = [], []
    n = len(states)
    i = 0
    while i < n:
        if states[i] == "R":
            j = i
            while j < n and states[j] == "R":
                j += 1
            if j - i >= MIN_R:
                pre = states[max(0, i - PRE_SPAN):i]
                k = i - 1
                while k >= 0 and states[k] in INTERMEDIATE:
                    k -= 1
                if k >= 0 and states[k] == "N" and sum(s == "N" for s in pre) >= MIN_N:
                    ent.append(i)
                if j < n:
                    ex.append(j)
            i = j
        else:
            i += 1
    return ent, ex


def gap_table(ti):
    t = ti.sort_values("ephys_time").reset_index(drop=True)
    tm, st = t.ephys_time.to_numpy(float), t.state.astype(str).to_numpy()
    ent, ex = events(st)
    rows = []
    for g in range(len(tm) - 1):                                   # gap g between stimulus g and g+1
        isi = tm[g + 1] - tm[g]
        if not (ISI[0] <= isi <= ISI[1]):
            continue
        r = dict(gap=g, lo=tm[g] + MARGIN, hi=tm[g + 1] - MARGIN, state_before=st[g], state_after=st[g + 1])
        rows.append(r)
    G = pd.DataFrame(rows)
    out = []
    for kind, idx in (("entry", ent), ("exit", ex)):
        for eid, i in enumerate(idx):
            for k in range(-K, K + 1):
                g = i + k - 1                                       # gap between stimulus i+k-1 and i+k
                m = G.gap == g
                if m.any():
                    r = G[m].iloc[0].to_dict()
                    out.append(dict(r, kind=kind, event=eid, k=k))
    return G, pd.DataFrame(out), len(ent), len(ex)


def one_session(s, e, probes):
    t0 = time.time()
    rows = []
    try:
        ti = D.trial_info(s, e)
        G, A, n_ent, n_ex = gap_table(ti)
        if A.empty:
            return s, e, f"no events (entries {n_ent}, exits {n_ex})", pd.DataFrame(), rows
        # theta / delta of the HC scoring channel per gap
        try:
            t0h, fs, x = TH.load_hc(s, e)
            td = []
            for r in G.itertuples():
                f, P = TH.band_power(x, fs, [r.lo], [r.hi], t0h)
                td.append(P[(f >= 5) & (f <= 10)].mean() / P[(f >= 1) & (f <= 4)].mean() if f is not None else np.nan)
            G["theta_delta"] = td
        except Exception:
            G["theta_delta"] = np.nan
        A = A.merge(G[["gap", "theta_delta"]], on="gap", how="left")
        A.insert(0, "experiment", e); A.insert(0, "subject", s)
        gaps = np.sort(A.gap.unique())
        Gs = G.set_index("gap").loc[gaps]
        blocks = [D.pseudo_trials([r.lo], [r.hi]) for r in Gs.itertuples()]
        keep = [b.size > 0 for b in blocks]
        gaps = gaps[keep]; blocks = [b for b in blocks if b.size]
        starts = np.concatenate(blocks)
        bstart = np.r_[0, np.cumsum([b.size for b in blocks])[:-1]]
        for p in probes:
            sep = f"{s}_{e}_{p}"
            u = D.probe_units(s, e, p)
            u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
            z = np.load(CACHE / f"{sep}_spikes.npz")
            have = set(int(c) for c in z["cluster_id"])
            u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
            pops = {"ctx": u.index[u.group == "ctx"], "hpc": u.index[u.group == "hpc"],
                    "CA1": u.index[u.histology.astype(str) == "CA1"],
                    "RSP": u.index[(u.group == "ctx") & u.region_base.astype(str).str.startswith("RSP")]}
            pops = {k: v for k, v in pops.items() if len(v) >= 3}
            if "ctx" not in pops or "hpc" not in pops:
                continue
            tr = {k: np.sort(np.concatenate([z[f"u{int(u.cluster_id[i])}"] for i in ix])) for k, ix in pops.items()}
            X = {k: D.bin_trials([v], starts, dtype=np.int32)[0] for k, v in tr.items()}
            res = {"gaps": gaps, "block_starts": bstart, "ntr": np.diff(np.r_[bstart, starts.size])}
            for k, ix in pops.items():
                res[f"n_units|{k}"] = np.int64(len(ix))
            pairs = [("ctx", "hpc")] + [(a, b) for a, b in (("ctx", "CA1"), ("RSP", "hpc")) if a in pops and b in pops]
            for a, b in pairs:
                r = block_ccgs(X[a], X[b], bstart, LS, KEEP)
                for kk, v in r.items():
                    if kk != "lag":
                        res[f"{a}|{b}|{kk}"] = v
                res["lag_ms"] = r["lag"]
            res["meta"] = np.array(json.dumps({"sep": sep, "Ls": LS, "keep_ms": KEEP, "pairs": pairs}))
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / f"{sep}_trans.npz", **res)
            rows.append(dict(sep=sep, subject=s, experiment=e, probe=p, n_ctx=len(pops["ctx"]), n_hpc=len(pops["hpc"]),
                             pairs="|".join(f"{a}x{b}" for a, b in pairs), status="ok"))
        status = f"ok (entries {n_ent}, exits {n_ex}, gaps {len(gaps)}, probes {len(rows)}, {time.time() - t0:.0f} s)"
        return s, e, status, A, rows
    except Exception as ex:
        return s, e, f"error: {ex!r} {traceback.format_exc(limit=2)}", pd.DataFrame(), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"]
    jobs = [(s, e, list(g.probe)) for (s, e), g in man.groupby(["subject", "experiment"])]
    log(f"{len(jobs)} sessions")
    A_all, M = [], []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_session, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            s, e, status, A, rows = f.result()
            if len(A):
                A_all.append(A)
            M += rows
            log(f"[{k}/{len(jobs)}] {s} {e}: {status[:160]}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(A_all, ignore_index=True).to_csv(OUT / "gaps.csv", index=False)
    pd.DataFrame(M).to_csv(OUT / "manifest.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
