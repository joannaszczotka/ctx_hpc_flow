"""Jia et al.'s module clustering on every probe x state x window (outputs/modules/*_wmat.npz).

Units > 2 Hz in that state and window; probes need >= 20 such units with >= 5 cortical and >= 5
hippocampal. Clustering: flowccg.modules.jia_clusters (k = 3, as in the paper). Null: the same
clustering on N_NULL copies of the matrix with its pair weights shuffled across pairs (antisymmetry
kept), to compare the driver-driven separation (mean outgoing weight, driver minus driven) with what
noise alone produces.

Outputs (git-ignored): outputs/modules/clusters.csv (one row per unit x state x window) and
outputs/modules/cluster_summary.csv (one row per probe x state x window); with --responsive, only
stimulus-responsive units (outputs/responsive/units.csv) enter, written to *_responsive.csv.
Run (polite, process name ctxflow_modules):
    nohup nice -n 19 outputs/bin/ctxflow_modules -B scripts/jia_modules_cluster.py --workers 3 > outputs/modules/cluster.log 2>&1 &
"""
import argparse, json, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.modules import jia_clusters                         # noqa: E402

OUT = ROOT / "outputs" / "modules"
THR, MIN_UNITS, MIN_GROUP, N_NULL = 2.0, 20, 5, 5


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def shuffled(W, rng):
    n = W.shape[0]
    iu = np.triu_indices(n, 1)
    v = W[iu].copy()
    rng.shuffle(v)
    S = np.zeros_like(W)
    S[iu] = v
    return S - S.T


RESP = None                                                       # set of (sep, cluster_id) if --responsive


def one_probe(f, resp=None):
    sep = f.name.replace("_wmat.npz", "")
    z = np.load(f)
    rows, summ = [], []
    rng = np.random.default_rng(zlib.crc32(sep.encode()))
    try:
        g, h, rb, cid = z["units_group"], z["units_histology"], z["units_region_base"], z["units_cluster_id"]
        for key in [k for k in z.files if k.startswith("W_")]:
            _, st, win = key.split("_")
            ok = z[f"fr_{st}_{win}"] > THR
            if resp is not None:
                ok &= np.array([(sep, int(c)) in resp for c in cid])
            if ok.sum() < MIN_UNITS or (g[ok] == "ctx").sum() < MIN_GROUP or (g[ok] == "hpc").sum() < MIN_GROUP:
                continue
            W = z[key].astype(float)[np.ix_(ok, ok)]
            lab, names, outw, n_pc = jia_clusters(W, seed=int(rng.integers(1 << 31)))
            sep_obs = outw[[c for c in names if names[c] == "driver"][0]] - outw[[c for c in names if names[c] == "driven"][0]]
            nulls = []
            for _ in range(N_NULL):
                l2, n2, o2, _ = jia_clusters(shuffled(W, rng), seed=int(rng.integers(1 << 31)))
                nulls.append(o2[[c for c in n2 if n2[c] == "driver"][0]] - o2[[c for c in n2 if n2[c] == "driven"][0]])
            idx = np.flatnonzero(ok)
            for i, l in zip(idx, lab):
                rows.append(dict(sep=sep, subject=sep.split("_")[0], state=st, win=win, cluster_id=int(cid[i]),
                                 group=g[i], histology=h[i], region_base=rb[i], label=int(l), module=names[l],
                                 out_weight=float(np.nanmean(W[np.flatnonzero(idx == i)[0]]))))
            summ.append(dict(sep=sep, subject=sep.split("_")[0], state=st, win=win, n_units=int(ok.sum()),
                             n_ctx=int((g[ok] == "ctx").sum()), n_hpc=int((g[ok] == "hpc").sum()), n_pc=n_pc,
                             separation=sep_obs, null_mean=float(np.mean(nulls)), null_max=float(np.max(nulls)),
                             **{f"w_{names[c]}": v for c, v in outw.items()},
                             **{f"n_{names[c]}": int((lab == c).sum()) for c in names}))
        status = "ok"
    except Exception as ex:
        status = f"error: {ex!r} {traceback.format_exc(limit=2)}"
    return sep, status, rows, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--responsive", action="store_true", help="only stimulus-responsive units (outputs/responsive/units.csv)")
    a = ap.parse_args()
    resp = None
    if a.responsive:
        r = pd.read_csv(ROOT / "outputs" / "responsive" / "units.csv")
        resp = set(zip(r[r.responsive].sep, r[r.responsive].cluster_id.astype(int)))
    files = sorted(OUT.glob("*_wmat.npz"))
    log(f"{len(files)} probes")
    R, S = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one_probe, f, resp) for f in files]
        for i, fu in enumerate(as_completed(futs), 1):
            sep, status, rows, summ = fu.result()
            R += rows; S += summ
            log(f"[{i}/{len(files)}] {sep}: {status[:120]} ({len(summ)} state-windows)")
    tag = "_responsive" if a.responsive else ""
    pd.DataFrame(R).to_csv(OUT / f"clusters{tag}.csv", index=False)
    pd.DataFrame(S).to_csv(OUT / f"cluster_summary{tag}.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
