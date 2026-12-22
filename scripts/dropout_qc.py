"""Which probes lose their spikes for a moment, and do the other probes lose theirs at the same time?

A population-wide silence is physiological only if it is seen on every probe. One that appears on a single probe while the
others keep firing is a recording dropout, and its recovery looks to any co-activation detector exactly like an ensemble event.
Per session, state (W, Nup, R) and probe with at least MIN_U active units, this counts the GAP_MS windows in which that probe's
whole population is silent, and reports for each such window how many OTHER probes were silent at the same time. A probe whose
silences are its own, with the rest of the brain firing, is flagged.
Output (git-ignored): outputs/dropout_qc/<session>.parquet, one row per session x state x probe.
Process name ctxflow_dropqc:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_dropqc -B \\
        scripts/dropout_qc.py --workers 8 > outputs/dropout_qc/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from transmission_controls import state_epochs                            # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "dropout_qc"
GAP_MS, MIN_U, MIN_HZ = 100, 10, 1.0
CONDS = ("W", "Nup", "R")


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet"); div = U_.division.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if not EP: return stem, "no conditions"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        act = np.all([rate[c] >= MIN_HZ for c in EP], axis=0)
        pr_u = {p: np.flatnonzero(act & (probes == p)) for p in dict.fromkeys(probes)}
        pr_u = {p: v for p, v in pr_u.items() if len(v) >= MIN_U}
        if len(pr_u) < 2: return stem, f"only {len(pr_u)} probes with >= {MIN_U} active units"
        bs = GAP_MS / 1000; rows = []
        for cond, (lo, hi) in EP.items():
            nb = np.floor((hi - lo) / bs).astype(int); keep = nb >= 1
            lo_, hi_, nb_ = lo[keep], hi[keep], nb[keep]
            if nb_.sum() < 100: continue
            off = np.r_[0, np.cumsum(nb_)]; tot = int(off[-1])
            C = {}
            for p, uu in pr_u.items():
                x = np.zeros(tot)
                for u in uu:
                    t = train[u]
                    a, b = np.searchsorted(t, lo_), np.searchsorted(t, hi_)
                    for k in range(len(lo_)):
                        if b[k] <= a[k]: continue
                        bi = ((t[a[k]:b[k]] - lo_[k]) / bs).astype(np.int64)
                        bi = bi[bi < nb_[k]] + off[k]
                        np.add.at(x, bi, 1.0)
                C[p] = x
            SIL = {p: (v < 0.5) for p, v in C.items()}
            for p, sil in SIL.items():
                others = [q for q in SIL if q != p]
                both = np.mean([SIL[q][sil].mean() for q in others]) if sil.any() and others else np.nan
                rows.append(dict(session=stem, subject=s, cond=cond, probe=p, units=len(pr_u[p]),
                                 windows=tot, frac_silent=float(sil.mean()),
                                 rate_hz=float(C[p].sum() / max(tot * bs * len(pr_u[p]), 1e-9)),
                                 other_probes=len(others),
                                 frac_others_silent_too=float(both) if both == both else np.nan))
        if not rows: return stem, "no usable condition"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(pr_u)} probes, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if a.force or not (OUT / f"{f.stem}.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
