"""Fast synchrony between neurons on the same probe, per state.

Per session: single units of scripts/all_pairs.py; pairs on the same probe MIN_UM..MAX_UM apart, both >= MIN_HZ over the pooled
stimulus-free windows of W, N and R. Raw cross-correlograms per state (-50..+50 ms, 1 ms bins; scripts/transmission_states.py) and
their partially hollow Gaussian baselines. Stored per pair and state: counts and baseline at lag 0 (c0, b0), at lags 1..3 ms either
side (c3, b3), counts at lags 1..10 ms either side (c10) and at 25..50 ms either side (cflank), spikes of both units.
Fast synchrony = (c3 - b3) / b3; broad synchrony = per-bin c10 / per-bin cflank.
Output (git-ignored): outputs/synchrony_states/<session>.parquet, one row per pair.
Process name ctxflow_sync:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_sync -B \\
        scripts/synchrony_states.py --workers 8 > outputs/synchrony_states/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from transmission_states import ccg_pairs, baseline, MAXLAG                # noqa: E402

RUN, SR, CT, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "sequence_raster", "cell_types", "synchrony_states"))
MIN_UM, MAX_UM, MIN_HZ = 25, 1000, 1.0
C0 = MAXLAG; L3 = np.r_[C0 - 3:C0, C0 + 1:C0 + 4]; L10 = np.r_[C0 - 10:C0, C0 + 1:C0 + 11]; LF = np.r_[C0 - 50:C0 - 24, C0 + 25:C0 + 51]


def one_session(f):
    t0 = time.time(); s, e = f.stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        depth = z["units_depth"].astype(float); U = pd.read_parquet(SR / f"{f.stem}_units.parquet")
        ti = D.trial_info(s, e); win = {}
        for st in ("W", "N", "R"):
            lo, hi = D.state_windows(ti, st)
            if len(lo): win[st] = (lo, hi)
        if not win: return f.stem, "no windows"
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = {}; dur = {st: float(np.sum(hi - lo)) for st, (lo, hi) in win.items()}
        for st, (lo, hi) in win.items():
            tr = []
            for u in range(n):
                t = np.asarray(SP[probes[u]][int(cids[u])], float); a = np.searchsorted(t, lo); b = np.searchsorted(t, hi)
                tr.append(np.concatenate([t[i:j] for i, j in zip(a, b)]) * 1000.0)
            trains[st] = tr
        rate_all = np.array([sum(len(trains[st][u]) for st in trains) for u in range(n)]) / sum(dur.values())
        ia, ib = np.triu_indices(n, 1); dd = np.abs(depth[ia] - depth[ib])
        m = (probes[ia] == probes[ib]) & (dd >= MIN_UM) & (dd <= MAX_UM) & (rate_all[ia] >= MIN_HZ) & (rate_all[ib] >= MIN_HZ)
        ia, ib = ia[m], ib[m]
        if len(ia) < 10: return f.stem, "too few pairs"
        ct = pd.read_parquet(CT / f"{f.stem}_units.parquet").set_index("unit").type if (CT / f"{f.stem}_units.parquet").exists() else pd.Series(dtype=object)
        typ = np.array([ct.get(u, None) for u in range(n)], dtype=object)
        d = dict(session=f.stem, subject=s, a=ia, b=ib, probe=probes[ia], dist_um=np.abs(depth[ia] - depth[ib]),
                 region_a=U.region.to_numpy()[ia], region_b=U.region.to_numpy()[ib], div_a=U.division.to_numpy()[ia], div_b=U.division.to_numpy()[ib],
                 type_a=typ[ia], type_b=typ[ib])
        for st, tr in trains.items():
            starts = np.r_[0, np.cumsum([len(x) for x in tr])].astype(np.int64); times = np.concatenate(tr) if starts[-1] else np.zeros(0)
            C = ccg_pairs(times, starts, ia.astype(np.int64), ib.astype(np.int64), MAXLAG); B = baseline(C)
            d[f"c0_{st}"], d[f"b0_{st}"] = C[:, C0], B[:, C0]; d[f"c3_{st}"], d[f"b3_{st}"] = C[:, L3].sum(1), B[:, L3].sum(1)
            d[f"c10_{st}"], d[f"cflank_{st}"] = C[:, L10].sum(1), C[:, LF].sum(1)
            na = np.array([len(tr[u]) for u in range(n)]); d[f"n_a_{st}"], d[f"n_b_{st}"] = na[ia], na[ib]; d[f"dur_{st}"] = np.full(len(ia), dur[st])
        out = pd.DataFrame(d); OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{f.stem}.parquet")
        return f.stem, f"ok, {len(ia):,} pairs ({time.time() - t0:.0f} s)"
    except Exception:
        return f.stem, "ERROR " + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
