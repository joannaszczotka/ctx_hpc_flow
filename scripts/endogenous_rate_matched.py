"""Endogenous event rates at an equal number of units, so that areas and states can be compared directly.

The event rate of a population grows with the number of units it is detected from (more units, cleaner co-activation, more
peaks over the shuffled threshold). Here every cortical region x probe population of `scripts/detect_endogenous_events.py` is
re-detected from exactly K_UNITS of its units, drawn at random N_DRAW times, with the same rule (co-activation over the
99.9th percentile of the circularly shifted quantity, peaks >= SEP_MS apart, guard on both sides, stimulus-free windows of W,
NREM UP and REM, the whole state; units >= MIN_HZ in W and R). The rate per state is averaged over draws.
Output (git-ignored): outputs/endogenous_rate_matched/<session>.parquet, one row per population x draw x state.
Process name ctxflow_ratematch:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_ratematch -B \\
        scripts/endogenous_rate_matched.py --workers 6 > outputs/endogenous_rate_matched/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import detect_endogenous_events as DE                                    # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t                                        # noqa: E402
from spont_cosine import smooth                                           # noqa: E402
from pattern_peaks import find_peaks                                      # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "endogenous_rate_matched"
K_UNITS, N_DRAW = 10, 10


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet"); div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in DE.CONDS}
        if not all(c in EP for c in DE.FLOOR_STATES):
            return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.flatnonzero(np.all([rate[c] >= DE.MIN_HZ for c in DE.FLOOR_STATES], axis=0))
        cells = {}
        for u in active[div[active] == "Isocortex"]:
            cells.setdefault((str(reg[u]), str(probes[u])), []).append(u)
        cells = {k: np.array(v) for k, v in cells.items() if len(v) >= 2 * DE.MIN_HALF}   # the detector's populations
        if not cells:
            return stem, "no population"
        bs, sg = DE.BIN_MS / 1000, DE.SMOOTH_MS / DE.BIN_MS
        sep, guard = int(DE.SEP_MS / DE.BIN_MS), int(DE.GUARD_MS / DE.BIN_MS)
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        for (rg, pr), uu in cells.items():
            for draw in range(N_DRAW):
                A = np.sort(rng.choice(uu, K_UNITS, replace=False))
                tA = [train[u] for u in A]; tg = np.concatenate(tA); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
                o = np.argsort(tg, kind="stable"); tg, ug = tg[o], ug[o]
                for cond, (lo, hi) in EP.items():
                    X, eid, tmid = binned_t(tg, ug, len(A), lo, hi, bs, DE.CAP)
                    if X is None or X.shape[1] < 4 * guard:
                        continue
                    R_ = smooth(X, sg); Dd = R_ - R_.mean(1, keepdims=True); mr = max(float(R_.mean(1).mean()), 1e-12)
                    co = Dd.mean(0) / mr
                    Dn = np.stack([np.roll(Dd[i], int(rng.integers(Dd.shape[1]))) for i in range(len(A))])
                    thr = float(np.percentile(Dn.mean(0) / mr, DE.NULL_PCT))
                    cand = find_peaks(np.where(co > 0, co, -np.inf), eid, sep, guard)
                    cand = cand[(cand >= guard) & (eid[cand] == eid[np.maximum(cand - guard, 0)])]
                    n_ev = int((co[cand] >= thr).sum())
                    rows.append(dict(session=stem, subject=s, region=rg, probe=pr, n_units_pop=len(uu), draw=draw, cond=cond,
                                     n_events=n_ev, state_s=dur[cond], rate_per_min=n_ev / dur[cond] * 60))
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(cells)} populations, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(RUN.glob("*.npz"))
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
