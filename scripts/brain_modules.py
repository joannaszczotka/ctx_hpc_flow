"""Jia et al.'s functional module clustering on the brain-wide single-unit matrices of scripts/all_pairs.py.

Per session, state (W, N, R; stimulus-free windows) and timescale (25 ms jitter, the paper's setting; 200 ms jitter), the
directed weight matrix of all units >= MIN_HZ in that state (row unit -> column unit, from the stored per-window terms;
antisymmetric) is clustered with flowccg.modules.jia_clusters (k = 3; k-means stopped at convergence, identical labels to the fixed-iteration port; modules named driver / weak / driven by mean outgoing
weight, as in the paper). Null: N_NULL copies of the matrix with its pair weights shuffled across pairs (antisymmetry kept),
clustered the same way, for the driver - driven separation. Sessions need >= MIN_UNITS units.

Outputs (git-ignored) in outputs/brain_modules/: <session>.parquet (one row per unit x state x timescale: unit index in the
session file, probe, cluster_id, region_base, histology, module, mean outgoing weight) and <session>_summary.json; run.log.
Run (process name ctxflow_brainmod):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 setsid nohup nice -n 19 ionice -c3 outputs/bin/ctxflow_brainmod -B \\
        scripts/brain_modules.py --workers 12 > outputs/brain_modules/run.log 2>&1 < /dev/null &
"""
import argparse, json, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.modules import jia_clusters                                 # noqa: E402

RUN = ROOT / "outputs" / "all_pairs"
OUT = ROOT / "outputs" / "brain_modules"
STATES, LS = ["W", "N", "R"], (25, 200)
MIN_HZ, MIN_UNITS, N_NULL, N_BOOT = 0.5, 30, 5, 100


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def shuffled(W, rng):
    n = W.shape[0]; iu = np.triu_indices(n, 1)
    v = W[iu].copy(); rng.shuffle(v)
    S = np.zeros_like(W); S[iu] = v
    return S - S.T


def separation(W, labels, names):
    inv = {v: k for k, v in names.items()}
    out = {nm: float(np.nanmean(W[labels == lab])) for lab, nm in names.items()}
    return out.get("driver", np.nan) - out.get("driven", np.nan)


def one_session(f):
    t0 = time.time(); stem = f.stem
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    try:
        z = np.load(f)
        units = pd.DataFrame({k[6:]: z[k] for k in ("units_probe", "units_cluster_id", "units_region_base", "units_histology")})
        n = len(units); ia, ib = np.triu_indices(n, 1)
        st_, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        rows, summ = [], []
        for L in LS:
            d = z[f"free_d{L}"]
            for st in STATES:
                sel = np.flatnonzero(st_ == st)
                if sel.size < 4: continue
                D = d[sel].sum(0, dtype=np.float64); N = ntr[sel].sum(); fr = spk[sel].sum(0) / N
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = D / N / np.sqrt(fr[ia] * fr[ib]) / {25: 13, 200: 100}[L]   # Jia et al.: mean over lags
                ok = fr >= MIN_HZ
                if ok.sum() < MIN_UNITS: continue
                Wf = np.zeros((n, n)); Wf[ia, ib] = np.nan_to_num(w); Wf[ib, ia] = -Wf[ia, ib]
                idx = np.flatnonzero(ok); W = Wf[np.ix_(idx, idx)]
                labels, names, out_w, n_pc = jia_clusters(W, k=3, n_boot=N_BOOT, seed=int(rng.integers(1 << 31)), fast=True)
                sep = separation(W, labels, names)
                null = []
                for _ in range(N_NULL):
                    S = shuffled(W, rng); l2, n2, _, _ = jia_clusters(S, k=3, n_boot=N_BOOT, seed=int(rng.integers(1 << 31)), fast=True)
                    null.append(separation(S, l2, n2))
                outdeg = W.mean(axis=1)
                for j, u in enumerate(idx):
                    rows.append(dict(session=stem, unit=int(u), state=st, L=L, module=names[labels[j]], out_w=float(outdeg[j]),
                                     fr=float(fr[u])))
                summ.append(dict(session=stem, state=st, L=L, n_units=int(idx.size), n_pc=int(n_pc), separation=sep,
                                 null_mean=float(np.mean(null)), null_sd=float(np.std(null)),
                                 sizes={names[c]: int((labels == c).sum()) for c in names}))
            del d
        if not rows:
            return stem, "too few units", None
        df = pd.DataFrame(rows).merge(units.reset_index().rename(columns={"index": "unit"}), on="unit")
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f"{stem}.tmp.parquet"; df.to_parquet(tmp); os.replace(tmp, OUT / f"{stem}.parquet")
        (OUT / f"{stem}_summary.json").write_text(json.dumps(summ))
        return stem, f"ok ({len(summ)} state x timescale, {n} units, {time.time() - t0:.0f} s)", summ
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only: files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}.parquet").exists()]
    log(f"{len(files)} sessions to do")
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_session, f) for f in files]
        for k, fu in enumerate(as_completed(futs), 1):
            stem, status, _ = fu.result()
            log(f"[{k}/{len(files)}] {stem}: {status[:200]}")
    log("done")


if __name__ == "__main__":
    main()
