"""How much of each state's reproducible pair order is shared with the other states? All unit pairs, per session.

Stimulus-free windows of each state (scripts/all_pairs.py free_* blocks = windows) split into odd and even windows. For pairs of
units >= MIN_HZ in wake, NREM and REM: Spearman correlation across pairs of the directed weights of
  one state's two halves (split-half reliability, rel_X), and of two states using independent halves (cross_XY = mean of
  r(X_odd, Y_even) and r(X_even, Y_odd)); shared order = cross_XY / sqrt(rel_X rel_Y) (1 = same order up to noise, 0 = none),
  reported when both reliabilities exceed MIN_REL.
Also the theta-phase prediction of every pair (outputs/theta_pairs/<session>_units.parquet: resultant vector m and rate per
unit and state; pred = sqrt(fr_i fr_j) Im(conj(m_i) m_j)) compared across states (pred_XY = Spearman r between the states'
predictions). Pair classes as in scripts/theta_pairs.py (major divisions; hippocampal subfields from histology).
Outputs (git-ignored): outputs/cross_state/<session>.parquet. Process name ctxflow_crossstate:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_crossstate -B \\
        scripts/cross_state_pairs.py --workers 8 > outputs/cross_state/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from theta_pairs import atlas_division, subfield, DIV                     # noqa: E402

RUN, TP, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "theta_pairs", ROOT / "outputs" / "cross_state"
STATES, LS, MIN_HZ, MIN_PAIRS, MIN_REL = ["W", "N", "R"], (25, 200), 0.5, 50, 0.05


def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[ok], b[ok])[0]) if ok.sum() >= MIN_PAIRS else np.nan


def one_session(f):
    t0 = time.time(); stem = f.stem
    try:
        division = atlas_division()
        z = np.load(f)
        reg, hist = z["units_region_base"].astype(str), z["units_histology"].astype(str)
        divs = np.array([division(r) for r in reg]); cls = np.array([("HPF " + subfield(h)) if d == "HPF" else d for d, h in zip(divs, hist)])
        n = len(reg); ia, ib = np.triu_indices(n, 1)
        fst, fnt, fsp = z["free_state"], z["free_ntr"], z["free_spk"]
        blk = {st: np.flatnonzero(fst == st) for st in STATES}
        if any(b.size < 8 for b in blk.values()):
            return stem, "a state with fewer than 8 stimulus-free windows"
        halves = {st: (b[1::2], b[0::2]) for st, b in blk.items()}
        fr_all = {st: fsp[b].sum(0) / fnt[b].sum() for st, b in blk.items()}
        ok_u = np.all([fr_all[st] >= MIN_HZ for st in STATES], axis=0)
        okp = ok_u[ia] & ok_u[ib]
        order = {c: i for i, c in enumerate(DIV + ["other"])}
        da, db = divs[ia], divs[ib]
        sw = np.array([order.get(a_, 99) > order.get(b_, 99) for a_, b_ in zip(da, db)])
        dcls = np.where(sw, np.char.add(np.char.add(db, " × "), da), np.char.add(np.char.add(da, " × "), db))
        groups = {"all": okp}
        for c in np.unique(dcls[okp]):
            groups[c] = okp & (dcls == c)
        hp = okp & (da == "HPF") & (db == "HPF")
        hc = np.char.add(np.char.add(cls[ia], " × "), cls[ib])
        for c in np.unique(hc[hp]):
            groups["HPF: " + c] = hp & (hc == c)
        groups = {g: m for g, m in groups.items() if m.sum() >= MIN_PAIRS}
        # theta-phase predictions per state (full data)
        pred = {}
        fu = TP / f"{stem}_units.parquet"
        if fu.exists():
            T = pd.read_parquet(fu)
            for st in STATES:
                q = T[T.state == st].set_index("unit").reindex(np.arange(n))
                m = q.R.to_numpy() * np.exp(1j * q.phase.to_numpy()); fr = q.fr.to_numpy()
                pred[st] = np.sqrt(fr[ia] * fr[ib]) * np.imag(np.conj(m[ia]) * m[ib])
        rows = []
        for L in LS:
            d = z[f"free_d{L}"]
            Wt = {}
            for st, (h1, h2) in halves.items():
                for k, b in (("a", h1), ("b", h2)):
                    frb = fsp[b].sum(0) / fnt[b].sum()
                    with np.errstate(divide="ignore", invalid="ignore"):
                        Wt[(st, k)] = d[b].sum(0, dtype=np.float64) / fnt[b].sum() / np.sqrt(frb[ia] * frb[ib]) / {25: 13, 200: 100}[L]
            del d
            for g, m_ in groups.items():
                r = dict(L=L, group=g, n_pairs=int(m_.sum()))
                for st in STATES:
                    r[f"rel_{st}"] = sp(Wt[(st, "a")][m_], Wt[(st, "b")][m_])
                for x, y in (("W", "R"), ("N", "R"), ("W", "N")):
                    c = np.nanmean([sp(Wt[(x, "a")][m_], Wt[(y, "b")][m_]), sp(Wt[(x, "b")][m_], Wt[(y, "a")][m_])])
                    r[f"cross_{x}{y}"] = c
                    rx, ry = r[f"rel_{x}"], r[f"rel_{y}"]
                    r[f"shared_{x}{y}"] = c / np.sqrt(rx * ry) if (rx > MIN_REL and ry > MIN_REL) else np.nan
                    if pred:
                        r[f"pred_{x}{y}"] = sp(pred[x][m_], pred[y][m_])
                rows.append(r)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).assign(session=stem, subject=stem.split("_")[0]).to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok ({n} units, {int(okp.sum())} pairs, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only:
        files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {stem}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
