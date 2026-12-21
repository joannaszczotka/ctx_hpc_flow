"""Split-half reliability of the directed weight as a function of the distance between the two units.

Per session (stimulus-free windows, scripts/all_pairs.py terms), state (W, N) and timescale (25, 50, 200 ms jitter; 50 ms from
outputs/all_pairs_j50/), units >= MIN_HZ:
each pair's weight on odd and on even windows of the state (Jia et al.'s normalisation, mean over lags); pairs binned by
probe (same / different) and, for same-probe pairs, by the depth separation of the two units; and by whether both units sit
in the same region (regional label). Reliability = Pearson correlation between the odd- and even-window weights in a bin; also
the noise-free spread of the weights, sqrt(mean(odd x even)). Writes outputs/reliability_distance/bins.csv.
Process name ctxflow_reldist:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_reldist -B \\
        scripts/reliability_distance.py --workers 6 > outputs/reliability_distance/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, RUN50, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "all_pairs_j50", ROOT / "outputs" / "reliability_distance"
MIN_HZ, EDGES = 0.5, [0, 100, 200, 400, 800, 1600, 4000]


def half_w(d, spk, ntr, sel, ia, ib, L):
    fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L], fr


def one_session(f):
    try:
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        st, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        probe, depth, reg = z["units_probe"], z["units_depth"].astype(float), z["units_region_base"]
        same_p = probe[ia] == probe[ib]; dist = np.abs(depth[ia] - depth[ib]); same_r = reg[ia] == reg[ib]
        dbin = np.where(same_p, np.digitize(dist, EDGES) - 1, -1)
        rows = []
        for s in ("W", "N"):
            sel = np.flatnonzero(st == s)
            if len(sel) < 10: continue
            for L in (25, 50, 200):
                if L == 50 and not (RUN50 / f.name).exists(): continue
                d = (np.load(RUN50 / f.name) if L == 50 else z)[f"free_d{L}"]
                wo, fo = half_w(d, spk, ntr, sel[0::2], ia, ib, L); we, fe = half_w(d, spk, ntr, sel[1::2], ia, ib, L)
                ok = (np.minimum(fo, fe)[ia] >= MIN_HZ) & (np.minimum(fo, fe)[ib] >= MIN_HZ) & np.isfinite(wo) & np.isfinite(we)
                for b in range(-1, len(EDGES) - 1):
                    for sr in (True, False):
                        m = ok & (dbin == b) & (same_r == sr)
                        if m.sum() < 200: continue
                        x, y = wo[m], we[m]
                        rows.append(dict(session=f.stem, state=s, L=L, probe="different" if b < 0 else "same",
                                         dist_bin=("across probes" if b < 0 else f"{EDGES[b]}-{EDGES[b + 1]}"), same_region=sr, pairs=int(m.sum()),
                                         rel=float(np.corrcoef(x, y)[0, 1]), spread=float(np.sqrt(max(np.mean(x * y), 0)))))
        return f.stem, rows, "ok"
    except Exception:
        return f.stem, [], "ERROR " + traceback.format_exc()[-300:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz")); rows = []
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, r, msg = fu.result(); rows += r; print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "bins.csv", index=False); print("wrote", len(rows), "rows")


if __name__ == "__main__":
    main()
