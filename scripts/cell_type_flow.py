"""Directed weights by putative cell type: narrow-spiking (putative interneurons) vs broad-spiking (putative pyramidal) units.

Cell type from the sorting's waveform trough-to-peak time (peak_to_valley): narrow < NARROW_MS, broad >= NARROW_MS (as in
scripts/mono_pairs.py). Pair weights from the stored all-pairs terms (scripts/all_pairs.py), stimulus-free windows of each state,
Jia et al.'s mean over lags (25 ms jitter / +-13 ms and 200 ms jitter / +-100 ms); units >= MIN_HZ in the state. Per session, state
and timescale, mean weight of the unit pairs of each class:
  between divisions  "<div A>:<type> -> <div B>:<type>", A before B in the division order (positive = the A unit fires first),
                     for isocortex, hippocampal formation, thalamus; hippocampal units also by subfield (histology)
  within a division  "<div>: broad -> narrow" (positive = the broad unit fires first)
A short-latency trough (inhibition) gives the opposite sign to a peak: a unit that inhibits its partner appears to follow it.
Outputs (git-ignored) in outputs/cell_types/: <session>_units.parquet (cell type per unit) and <session>_classes.parquet.
Process name ctxflow_celltype:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_celltype -B \\
        scripts/cell_type_flow.py --workers 8 > outputs/cell_types/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from theta_pairs import atlas_division, subfield, DIV                     # noqa: E402

RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "cell_types"
STATES, LS, MIN_HZ, NARROW_MS, MIN_PAIRS = ["W", "N", "R"], {25: 13, 200: 100}, 0.5, 0.4, 20
KEEP_DIV = ["Isocortex", "HPF", "TH"]


def waveform_ptv(s, e, p):
    import wisc_ecephys_tools as wet
    from ecephys.wne.sglx.utils import load_singleprobe_sorting
    s3 = wet.get_sglx_project("shared")
    sk = load_singleprobe_sorting(sglxSortingProject=s3, sglxSubject=wet.get_sglx_subject(s), experiment=e, probe=p,
                                  alias="full", sorting="sorting", postprocessing="postpro", wneAnatomyProject=s3,
                                  allow_no_sync_file=True)
    pr = sk.properties
    return dict(zip(pr.cluster_id.astype(int), pr.peak_to_valley.astype(float) * 1000))


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        division = atlas_division()
        z = np.load(f)
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        reg, hist = z["units_region_base"].astype(str), z["units_histology"].astype(str)
        ptv = {}
        for p in dict.fromkeys(probes):
            ptv[p] = waveform_ptv(s, e, p)
        ms = np.array([ptv[p].get(int(c), np.nan) for p, c in zip(probes, cids)])
        typ = np.where(ms < NARROW_MS, "narrow", np.where(ms >= NARROW_MS, "broad", "?"))
        div = np.array([division(r) for r in reg])
        sub = np.array([subfield(h) if d == "HPF" else "" for d, h in zip(div, hist)])
        U = pd.DataFrame(dict(unit=np.arange(len(reg)), probe=probes, cluster_id=cids, region=reg, division=div, subfield=sub, ptv_ms=ms, type=typ))
        n = len(reg); ia, ib = np.triu_indices(n, 1)
        oi = np.array([DIV.index(d) if d in DIV else 99 for d in div])
        fst, fnt, fsp = z["free_state"], z["free_ntr"], z["free_spk"]
        rows = []
        for L, W in LS.items():
            d = z[f"free_d{L}"]
            for st in STATES:
                b = np.flatnonzero(fst == st)
                if b.size < 4:
                    continue
                fr = fsp[b].sum(0) / fnt[b].sum()
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = d[b].sum(0, dtype=np.float64) / fnt[b].sum() / np.sqrt(fr[ia] * fr[ib]) / W
                ok = (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(w) & (typ[ia] != "?") & (typ[ib] != "?")
                # orient: earlier division first; within a division broad first
                sw = (oi[ia] > oi[ib]) | ((oi[ia] == oi[ib]) & (typ[ia] == "narrow") & (typ[ib] == "broad"))
                a_, b_ = np.where(sw, ib, ia), np.where(sw, ia, ib); ww = np.where(sw, -w, w)
                da, db, ta, tb, sa, sb = div[a_], div[b_], typ[a_], typ[b_], sub[a_], sub[b_]
                keep = ok & np.isin(da, KEEP_DIV) & np.isin(db, KEEP_DIV)
                lab_between = np.char.add(np.char.add(np.char.add(np.char.add(da, ":"), ta), " → "), np.char.add(np.char.add(db, ":"), tb))
                lab_within = np.char.add(da, ": broad → narrow")
                df = pd.DataFrame(dict(w=ww[keep], cls=np.where((da == db)[keep], np.where(((ta == "broad") & (tb == "narrow"))[keep], lab_within[keep], ""), lab_between[keep])))
                df = df[df.cls != ""]
                g = df.groupby("cls").w.agg(["mean", "size"]).reset_index()
                rows.append(g[g["size"] >= MIN_PAIRS].assign(L=L, state=st))
                # cortex -> hippocampal subfield by type
                m = keep & (da == "Isocortex") & (db == "HPF")
                if m.any():
                    lab = np.char.add(np.char.add(np.char.add(np.char.add("Isocortex:", ta[m]), " → "), np.char.add(np.char.add(sb[m], ":"), tb[m])), "")
                    g2 = pd.DataFrame(dict(w=ww[m], cls=lab)).groupby("cls").w.agg(["mean", "size"]).reset_index()
                    rows.append(g2[g2["size"] >= MIN_PAIRS].assign(L=L, state=st))
            del d
        OUT.mkdir(parents=True, exist_ok=True)
        U.assign(session=stem).to_parquet(OUT / f"{stem}_units.parquet")
        pd.concat(rows, ignore_index=True).assign(session=stem, subject=s).to_parquet(OUT / f"{stem}_classes.parquet")
        return stem, f"ok ({n} units, {(typ == 'narrow').sum()} narrow, {(typ == 'broad').sum()} broad, {(typ == '?').sum()} unknown, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only:
        files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}_classes.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {stem}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
