"""Region-pair and division-pair directed weights per session, state and timescale (stimulus-free), from the stored block terms.

Timescales 25 and 200 ms jitter from outputs/all_pairs/, 50 ms from outputs/all_pairs_j50/ (scripts/all_pairs.py with
CTXFLOW_ALLPAIRS_LS=50), all computed here the same way: per state (W, N, R), units >= MIN_HZ in the state, each pair's weight
(Jia et al.'s normalisation, mean over lags), averaged over the unit pairs of a region pair (regional label; hippocampal units by
subfield from histology: CA1, CA2, CA3, DG, Subicular) or of a major-division pair (Allen divisions). Orientation: regions in
alphabetical order, divisions in DIV order; > 0 = the first-named region fires first. Writes
outputs/region_pairs/<session>.parquet (level, A, B, L, state, mean, size).
Process name ctxflow_regpairs:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_regpairs -B \\
        scripts/region_pairs.py --workers 8 > outputs/region_pairs/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, RUN50, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "all_pairs_j50", ROOT / "outputs" / "region_pairs"
STATES, LS, MIN_HZ = ["W", "N", "R"], [25, 50, 200], 0.5
DIV = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]
ST = pd.read_csv(Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2" / "structures.csv")
_ID = dict(zip(ST.acronym, ST.id)); _PATH = {int(i): str(p) for i, p in zip(ST.id, ST.structure_id_path)}
EXCL = [_ID["fiber tracts"], _ID["VS"]]


def division(acr):
    i = _ID.get(acr)
    if i is None or any(f"/{e}/" in _PATH[int(i)] for e in EXCL): return "other"
    return next((d for d in DIV if f"/{_ID[d]}/" in _PATH[int(i)]), "other")


def subfield(h):
    h = str(h)
    for k in ("CA1", "CA2", "CA3"):
        if h.startswith(k): return k
    if h.startswith("DG"): return "DG"
    if h.split("-")[0] in ("SUB", "ProS", "PRE", "POST", "PAR"): return "Subicular"
    return None


def one_session(f):
    try:
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        st, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        rb, hist = z["units_region_base"].astype(str), z["units_histology"].astype(str)
        div = np.array([division(r) for r in rb])
        reg = np.array([(subfield(h) or "HPF, other") if d == "HPF" else r for r, h, d in zip(rb, hist, div)])
        dord = {d: i for i, d in enumerate(DIV + ["other"])}
        z50 = np.load(RUN50 / f.name) if (RUN50 / f.name).exists() else None
        # orientation per pair
        ra, rb_ = reg[ia], reg[ib]; flip_r = ra > rb_
        A_r, B_r = np.where(flip_r, rb_, ra), np.where(flip_r, ra, rb_)
        da, db = div[ia], div[ib]; flip_d = np.array([dord[x] > dord[y] for x, y in zip(da, db)])
        A_d, B_d = np.where(flip_d, db, da), np.where(flip_d, da, db)
        rows = []
        for L in LS:
            src = z50 if L == 50 else z
            if src is None: continue
            d = src[f"free_d{L}"]
            for s in STATES:
                sel = np.flatnonzero(st == s)
                if not len(sel): continue
                fr = spk[sel].sum(0) / ntr[sel].sum()
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
                ok = (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(w)
                for level, A, B, flip in (("region", A_r, B_r, flip_r), ("division", A_d, B_d, flip_d)):
                    keep = ok & (A != B) & (A != "other") & (B != "other")
                    if level == "region": keep &= (A != "HPF, other") & (B != "HPF, other")
                    t = pd.DataFrame(dict(A=A[keep], B=B[keep], w=np.where(flip[keep], -w[keep], w[keep])))
                    g = t.groupby(["A", "B"]).w.agg(["mean", "size"]).reset_index()
                    rows.append(g.assign(level=level, L=L, state=s))
        out = pd.concat(rows, ignore_index=True).assign(session=f.stem, subject=f.stem.split("_")[0])
        out.to_parquet(OUT / f"{f.stem}.parquet")
        return f.stem, f"ok ({'with' if z50 is not None else 'without'} 50 ms)"
    except Exception:
        return f.stem, "ERROR " + traceback.format_exc()[-400:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
