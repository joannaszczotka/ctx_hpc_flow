"""Thalamic driver index per unit, condition and timescale, from the stored terms of scripts/all_pairs.py.

For every thalamic unit (Allen thalamus), its mean directed weight onto cortical units (> 0 = the thalamic unit leads), with
the cortical targets split into all isocortex, SSp and visual cortex (VISp and higher visual areas). Conditions: stimulus-free
windows of each state, and each stimulus type (click, flash, puff) within each state. Pairs with both units >= MIN_HZ in that
condition. Units are tagged with their nucleus and nucleus class (first-order relay, higher-order, intralaminar/midline,
motor, anterior, reticular / ventral).

Outputs (git-ignored): outputs/thal_driver/<session>.parquet, run.log. Process name ctxflow_thaldrv:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 setsid nohup nice -n 19 ionice -c3 outputs/bin/ctxflow_thaldrv -B \\
        scripts/thal_driver.py --workers 12 > outputs/thal_driver/run.log 2>&1 < /dev/null &
"""
import argparse, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "thal_driver"
STATES, LS, MIN_HZ = ["W", "N", "R"], (25, 200), 0.5
ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
CLASS = {**{k: "first-order" for k in ["VPM", "VPL", "VPMpc", "VPLpc", "LGd", "LGd-sh", "LGd-co", "LGd-ip", "MGv"]},
         **{k: "higher-order" for k in ["PO", "LP", "LD", "MD", "MGd", "MGm", "POL", "SGN", "Eth"]},
         **{k: "intralaminar/midline" for k in ["CL", "CM", "PF", "PCN", "PVT", "RE", "RH", "IMD", "SMT", "PT", "IAD", "IAM", "CM"]},
         **{k: "motor" for k in ["VAL", "VM", "VA"]},
         **{k: "anterior" for k in ["AV", "AD", "AM", "AMd", "AMv"]},
         **{k: "reticular/ventral" for k in ["RT", "LGv", "IGL", "ZI"]}}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def under(acr, root, ST):
    r = ST[ST.acronym == acr]
    return (not r.empty) and f"/{root}/" in str(r.structure_id_path.iloc[0])


def one_session(f):
    t0 = time.time()
    try:
        ST = pd.read_csv(ATLAS / "structures.csv")
        th_id, ctx_id = int(ST[ST.acronym == "TH"].id.iloc[0]), int(ST[ST.acronym == "Isocortex"].id.iloc[0])
        z = np.load(f); rb = z["units_region_base"].astype(str); n = rb.size
        cache = {}
        def isin(a, root):
            if (a, root) not in cache: cache[(a, root)] = under(a, root, ST)
            return cache[(a, root)]
        is_th = np.array([isin(a, th_id) for a in rb]); is_ctx = np.array([isin(a, ctx_id) for a in rb])
        if is_th.sum() == 0 or is_ctx.sum() == 0:
            return f.stem, "no thalamic or no cortical units"
        tgt = {"cortex": is_ctx, "SSp": is_ctx & (rb == "SSp"), "visual": is_ctx & np.char.startswith(rb, "VIS")}
        ia, ib = np.triu_indices(n, 1)
        m1 = is_th[ia] & is_ctx[ib]; m2 = is_ctx[ia] & is_th[ib]              # pairs thalamus-cortex (either order)
        keep = m1 | m2; pa, pb = ia[keep], ib[keep]; sgn = np.where(m1[keep], 1.0, -1.0)
        thu = np.where(m1[keep], pa, pb); cxu = np.where(m1[keep], pb, pa)     # thalamic unit, cortical unit
        conds = [("free", st) for st in STATES]
        if "stim_state" in z.files and len(z["stim_state"]):
            conds += [(m, st) for m in ("click", "flash", "puff") for st in STATES
                      if ((z["stim_state"] == st) & (z["stim_stimulus"] == m)).any()]
        rows = []
        for L in LS:
            dF = z[f"free_d{L}"][:, keep]; dS = z[f"stim_d{L}"][:, keep] if "stim_state" in z.files and len(z["stim_state"]) else None
            for c, st in conds:
                if c == "free": d, ntr, spk, sel = dF, z["free_ntr"], z["free_spk"], np.flatnonzero(z["free_state"] == st)
                else: d, ntr, spk, sel = dS, z["stim_ntr"], z["stim_spk"], np.flatnonzero((z["stim_state"] == st) & (z["stim_stimulus"] == c))
                if sel.size == 0 or (c == "free" and sel.size < 4): continue
                D = d[sel].sum(0, dtype=np.float64); N = ntr[sel].sum(); fr = spk[sel].sum(0) / N
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = sgn * D / N / np.sqrt(fr[pa] * fr[pb]) / {25: 13, 200: 100}[L]   # Jia et al.: mean over lags
                ok = np.isfinite(w) & (fr[pa] >= MIN_HZ) & (fr[pb] >= MIN_HZ)
                df = pd.DataFrame({"unit": thu[ok], "cx": cxu[ok], "w": w[ok]})
                for name, mask in tgt.items():
                    q = df[mask[df.cx.to_numpy()]]
                    if q.empty: continue
                    g = q.groupby("unit").w.agg(["mean", "size"]).reset_index()
                    rows.append(g.assign(target=name, cond=c, state=st, L=L))
            del dF, dS
        out = pd.concat(rows, ignore_index=True)
        out["nucleus"] = rb[out.unit.to_numpy()]; out["nclass"] = out.nucleus.map(CLASS).fillna("other thalamus")
        out["probe"] = z["units_probe"][out.unit.to_numpy()]; out["cluster_id"] = z["units_cluster_id"][out.unit.to_numpy()]
        out["session"] = f.stem; out["subject"] = f.stem.split("_")[0]
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f"{f.stem}.tmp.parquet"; out.to_parquet(tmp); os.replace(tmp, OUT / f"{f.stem}.parquet")
        return f.stem, f"ok ({int(is_th.sum())} thalamic units, {len(conds)} conditions, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return f.stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only: files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}.parquet").exists()]
    log(f"{len(files)} sessions to do")
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); log(f"[{k}/{len(files)}] {stem}: {status[:200]}")
    log("done")


if __name__ == "__main__":
    main()
