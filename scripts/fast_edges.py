"""Directed connections between single units, per session and condition, by one of two rules.

From the stored per-window / per-block terms of scripts/all_pairs.py. For each condition (stimulus-free windows of each state;
each stimulus type within each state), every pair of units gets Jia et al.'s directed weight (jitter-corrected CCG, mean over the
lag window, normalised by sqrt(fr_i fr_j) in Hz), from all blocks of the condition and from odd and even blocks separately.
  CTXFLOW_EDGE_RULE=top1 (default): both units >= 0.5 Hz; a pair is a connection if it is among the strongest TOP_PCT % (|weight|)
      in both the odd and the even blocks with the same sign. Noise control: pairs in the top TOP_PCT % of both halves with opposite
      signs. For the stimulus-free states the same counts are also computed with wake and NREM windows subsampled to the session's
      REM windows (matched). Outputs in outputs/fast_edges/ (L 25) or outputs/slow_edges/ (L 200).
  CTXFLOW_EDGE_RULE=jia: Jia et al.'s rule on all blocks of the condition: both units > 2 Hz and |weight| > 1e-6. Outputs in
      outputs/fast_edges_jia/ or outputs/slow_edges_jia/.
Leader = the unit that fires first (weight sign). Files: <session>_edges.parquet (one row per connection: condition, state, leader
and follower unit index, probe, region, division, cortical layer, |weight|), <session>_tested.parquet (tested pairs per condition and
unordered region pair) and <session>_counts.parquet (connections per condition). Timescale from the environment: CTXFLOW_EDGE_L=25
(default, Jia et al.'s 25 ms jitter, weight over +-13 ms), 100 (100 ms jitter, +-50 ms, from outputs/all_pairs_j100/, into
outputs/mid_edges/) or 200 (200 ms jitter, +-100 ms). CTXFLOW_EDGE_SRC=events: the persistent endogenous events as condition "event"
(1 s after onset, from outputs/all_pairs_events/), into outputs/event_<fast|mid|slow>_edges[_jia]/. Process name ctxflow_fastedge:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_fastedge -B \\
        scripts/fast_edges.py --workers 8 > outputs/fast_edges/run.log 2>&1
"""
import argparse, os, re, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                 # noqa: E402
L = int(os.environ.get("CTXFLOW_EDGE_L", "25"))
RULE = os.environ.get("CTXFLOW_EDGE_RULE", "top1")
EVENTS = os.environ.get("CTXFLOW_EDGE_SRC", "") == "events"                # persistent endogenous events as a stimulus-style condition
RUN = ROOT / "outputs" / ("all_pairs_events" if EVENTS else ("all_pairs_j100" if L == 100 else "all_pairs"))   # 100 ms: its own pass
OUT = ROOT / "outputs" / (("event_" if EVENTS else "") + {25: "fast_edges", 100: "mid_edges", 200: "slow_edges"}[L] + ("_jia" if RULE == "jia" else ""))
ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
STATES, MIN_HZ, TOP_PCT, JIA_HZ, JIA_THR = ["W", "N", "R"], 0.5, 1.0, 2.0, 1e-6
DIV = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]
SUBIC = {"SUB", "ProS", "PRE", "POST", "PAR"}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def labels(z):
    ST = pd.read_csv(ATLAS / "structures.csv")
    acr_id = dict(zip(ST.acronym, ST.id)); paths = {int(i): str(p) for i, p in zip(ST.id, ST.structure_id_path)}
    div_id = {d: acr_id[d] for d in DIV}; excl = {acr_id["fiber tracts"], acr_id["VS"]}
    def division(a):
        i = acr_id.get(a)
        if i is None: return "other"
        path = [int(x) for x in paths[i].strip("/").split("/") if x]
        if any(e in path for e in excl): return "other"
        return next((d for d in DIV if div_id[d] in path), "other")
    rb = z["units_region_base"].astype(str); hi = z["units_histology"].astype(str)
    cache = {}
    dv = np.array([cache.setdefault(a, division(a)) for a in rb])
    region = rb.copy()
    for k in np.flatnonzero(dv == "HPF"):
        h = hi[k]
        region[k] = next((s for s in ("CA1", "CA2", "CA3") if h.startswith(s)), "DG" if h.startswith("DG") else ("Subicular" if rb[k] in SUBIC else rb[k]))
    layer = np.full(rb.size, "", dtype=object)
    for k in np.flatnonzero(dv == "Isocortex"):
        m = re.search(r"(2/3|1|4|5|6a|6b)$", hi[k]); layer[k] = {"6a": "6", "6b": "6"}.get(m.group(1), m.group(1)) if m else ""
    return pd.DataFrame({"probe": z["units_probe"].astype(str), "cluster_id": z["units_cluster_id"].astype(int), "region": region,
                         "division": dv, "layer": layer, "depth": z["units_depth"].astype(float)})


def weights(d, spk, ntr, sel, ia, ib):
    fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]   # Jia et al.: mean over lags
    return w, fr


def detect(d, spk, ntr, sel, ia, ib):
    w_all, fr = weights(d, spk, ntr, sel, ia, ib)
    if RULE == "jia":
        ok = (fr[ia] > JIA_HZ) & (fr[ib] > JIA_HZ) & np.isfinite(w_all)
        if not ok.any(): return None
        return dict(ok=ok, same=np.flatnonzero(ok & (np.abs(w_all) > JIA_THR)), n_opp=0, w_all=w_all)
    w_o, _ = weights(d, spk, ntr, sel[1::2], ia, ib); w_e, _ = weights(d, spk, ntr, sel[0::2], ia, ib)
    ok = (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(w_o) & np.isfinite(w_e) & np.isfinite(w_all)
    if ok.sum() < 100: return None
    to, te = np.percentile(np.abs(w_o[ok]), 100 - TOP_PCT), np.percentile(np.abs(w_e[ok]), 100 - TOP_PCT)
    big = ok & (np.abs(w_o) >= to) & (np.abs(w_e) >= te)
    same = big & (np.sign(w_o) == np.sign(w_e)); opp = big & (np.sign(w_o) != np.sign(w_e))
    return dict(ok=ok, same=np.flatnonzero(same), n_opp=int(opp.sum()), w_all=w_all, w_o=w_o, w_e=w_e)


def one_session(f):
    t0 = time.time(); stem = f.stem
    try:
        z = np.load(f); U = labels(z); n = len(U); ia, ib = np.triu_indices(n, 1)
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        conds = []
        fs = z["free_state"].astype(str)
        for st in STATES:
            sel = np.flatnonzero(fs == st)
            if sel.size >= 4: conds.append(("free", st, sel))
        if "stim_state" in z.files and len(z["stim_state"]):
            for m in ("click", "flash", "puff", "event"):
                for st in STATES:
                    sel = np.flatnonzero((z["stim_state"] == st) & (z["stim_stimulus"] == m))
                    if sel.size >= 4: conds.append((m, st, sel))
        dF = z[f"free_d{L}"]; dS = z[f"stim_d{L}"] if "stim_state" in z.files and len(z["stim_state"]) else None
        edges, tested, counts = [], [], []
        ra, rb_ = U.region.to_numpy()[ia], U.region.to_numpy()[ib]
        A = np.where(ra <= rb_, ra, rb_); B = np.where(ra <= rb_, rb_, ra)
        for c, st, sel in conds:
            d, spk, ntr = (dF, z["free_spk"], z["free_ntr"]) if c == "free" else (dS, z["stim_spk"], z["stim_ntr"])
            r = detect(d, spk, ntr, sel, ia, ib)
            if r is None: continue
            t = pd.DataFrame({"A": A[r["ok"]], "B": B[r["ok"]]}).value_counts().rename("n").reset_index()
            tested.append(t.assign(cond=c, state=st))
            e = r["same"]; lead = np.where(r["w_all"][e] >= 0, ia[e], ib[e]); fol = np.where(r["w_all"][e] >= 0, ib[e], ia[e])
            Ed = pd.DataFrame({"cond": c, "state": st, "leader": lead, "follower": fol, "w_all": np.abs(r["w_all"][e])})
            if RULE != "jia":
                Ed["w_odd"] = r["w_o"][e] * np.sign(r["w_all"][e]); Ed["w_even"] = r["w_e"][e] * np.sign(r["w_all"][e])
            for k in ("probe", "region", "division", "layer"):
                Ed[f"lead_{k}"] = U[k].to_numpy()[lead]; Ed[f"fol_{k}"] = U[k].to_numpy()[fol]
            edges.append(Ed)
            counts.append(dict(cond=c, state=st, matched=False, n_tested=int(r["ok"].sum()), n_edges=len(e), n_opp=r["n_opp"], n_blocks=int(sel.size)))
        nR = int((fs == "R").sum())
        if nR >= 4 and RULE != "jia":
            for st in ("W", "N"):
                sel = np.flatnonzero(fs == st)
                if sel.size < nR: continue
                for rep in range(3):
                    r = detect(dF, z["free_spk"], z["free_ntr"], np.sort(rng.choice(sel, nR, replace=False)), ia, ib)
                    if r is not None:
                        counts.append(dict(cond="free", state=st, matched=True, rep=rep, n_tested=int(r["ok"].sum()), n_edges=len(r["same"]),
                                           n_opp=r["n_opp"], n_blocks=nR))
            r = detect(dF, z["free_spk"], z["free_ntr"], np.flatnonzero(fs == "R"), ia, ib)
            if r is not None:
                counts.append(dict(cond="free", state="R", matched=True, rep=0, n_tested=int(r["ok"].sum()), n_edges=len(r["same"]), n_opp=r["n_opp"], n_blocks=nR))
        OUT.mkdir(parents=True, exist_ok=True)
        for name, parts in (("edges", edges), ("tested", tested)):
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            df.assign(session=stem).to_parquet(OUT / f"{stem}_{name}.tmp.parquet"); os.replace(OUT / f"{stem}_{name}.tmp.parquet", OUT / f"{stem}_{name}.parquet")
        U.assign(session=stem).to_parquet(OUT / f"{stem}_units.parquet")
        pd.DataFrame(counts).assign(session=stem).to_parquet(OUT / f"{stem}_counts.parquet")
        return stem, f"ok ({n} units, {len(conds)} conditions, {sum(len(e) for e in edges):,} connections, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only: files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}_counts.parquet").exists()]
    log(f"{len(files)} sessions to do")
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); log(f"[{k}/{len(files)}] {stem}: {status[:200]}")
    log("done")


if __name__ == "__main__":
    main()
