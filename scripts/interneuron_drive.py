"""Which populations lead cortical narrow- and broad-spiking neurons, per state.

Per session: directed weights of scripts/all_pairs.py (stimulus-free windows, all windows of a state; jitter 25, 50 and 200 ms,
Jia et al.'s weight = mean over lags), every unit with >= MIN_HZ in the state. For every cortical neuron (target) and every source
group (division of the source neuron; cortical sources split into same probe and other probes), the mean weight from the group's
neurons to the target, signed so that > 0 = the source fires first ("lead"), and the number of sources.
Output (git-ignored): outputs/interneuron_drive/<session>.parquet, one row per target x state x timescale x source group.
Process name ctxflow_indrive:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_indrive -B \\
        scripts/interneuron_drive.py --workers 6 > outputs/interneuron_drive/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, RUN50, SR, CT, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "all_pairs_j50", "sequence_raster", "cell_types", "interneuron_drive"))
MIN_HZ = 1.0


def one_session(f):
    t0 = time.time()
    try:
        z = np.load(f); n = len(z["units_probe"]); probes = z["units_probe"].astype(str); st_b = z["free_state"].astype(str)
        spk, ntr = z["free_spk"].astype(np.float64), z["free_ntr"].astype(np.float64)
        U = pd.read_parquet(SR / f"{f.stem}_units.parquet"); div = U.division.to_numpy().astype(object)
        ct = pd.read_parquet(CT / f"{f.stem}_units.parquet").set_index("unit").type if (CT / f"{f.stem}_units.parquet").exists() else pd.Series(dtype=object)
        typ = np.array([ct.get(u, None) for u in range(n)], dtype=object)
        tgt = np.flatnonzero((div == "Isocortex") & np.isin(typ, ["narrow", "broad"]))
        if len(tgt) < 5: return f.stem, "too few cortical targets"
        ia, ib = np.triu_indices(n, 1)
        D = {25: z["free_d25"], 200: z["free_d200"]}
        f50 = RUN50 / f.name
        if f50.exists(): D[50] = np.load(f50)["free_d50"]
        groups = [g for g in pd.unique(div) if g != "Isocortex"]
        rows = []
        for st in ("W", "N", "R"):
            sel = st_b == st
            if sel.sum() == 0: continue
            T = ntr[sel].sum(); fr = spk[sel].sum(0) / max(T, 1); ok = fr >= MIN_HZ
            for L, d in D.items():
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = d[sel].sum(0, dtype=np.float64) / T / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
                M = np.full((n, n), np.nan); M[ia, ib] = w; M[ib, ia] = -w            # M[i, j] > 0 = i leads j
                M[~ok, :] = np.nan; M[:, ~ok] = np.nan; np.fill_diagonal(M, np.nan)
                Mt = M[:, tgt]                                                       # sources x targets
                src = {g: div == g for g in groups}
                src["cortex same probe"] = (div == "Isocortex")[:, None] & (probes[:, None] == probes[tgt][None, :])
                src["cortex other probe"] = (div == "Isocortex")[:, None] & (probes[:, None] != probes[tgt][None, :])
                for g, m in src.items():
                    mm = m if m.ndim == 2 else np.broadcast_to(m[:, None], Mt.shape)
                    V = np.where(mm & np.isfinite(Mt), Mt, 0.0); cnt = (mm & np.isfinite(Mt)).sum(0)
                    if cnt.max() == 0: continue
                    rows.append(pd.DataFrame(dict(session=f.stem, subject=f.stem.split("_")[0], target=tgt, target_region=U.region.to_numpy()[tgt],
                                                  target_type=typ[tgt], target_rate=fr[tgt], state=st, L=L, source=g,
                                                  lead=np.where(cnt > 0, V.sum(0) / np.maximum(cnt, 1), np.nan), n_src=cnt)))
        out = pd.concat(rows, ignore_index=True); out = out[out.n_src > 0]; OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{f.stem}.parquet")
        return f.stem, f"ok, {len(tgt)} cortical targets, L {sorted(D)} ({time.time() - t0:.0f} s)"
    except Exception:
        return f.stem, "ERROR " + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
