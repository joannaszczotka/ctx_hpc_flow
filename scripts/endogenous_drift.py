"""How fast does a cortical population's pattern drift, per state, and is an endogenous event's persistence more than that drift?

For every population and fold of `scripts/detect_endogenous_events.py`, on its HELD-OUT units only: the pattern is each unit's
smoothed rate z-scored within the state, demeaned over units and scaled to unit length (the detector's vectors). The cosine
between the pattern at an anchor moment and the pattern LAGS_MS later, inside the same stimulus-free epoch, is averaged over
three kinds of anchor:
  event     the endogenous events
  random    moments drawn uniformly from the same epochs
  matched   non-event moments (at least SEP_MS from any event) whose held-out pattern is as strong as at the events - the length
            of the demeaned z vector before scaling, matched in quantile bins - because a strongly expressed pattern is less noisy
            and so looks more persistent whatever its origin
Beside each, the same on held-out units each circularly shifted by its own amount (what every unit's own autocorrelation gives).
W, NREM UP and REM; the whole state.
Output (git-ignored): outputs/endogenous_drift/<session>.parquet, one row per population x fold x state x anchor x lag.
Process name ctxflow_drift:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_drift -B \\
        scripts/endogenous_drift.py --workers 6 > outputs/endogenous_drift/run.log 2>&1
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
from pattern_dwell import binned_t, unitise                               # noqa: E402

RUN, EV, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "endogenous_events", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "endogenous_drift"
LAGS_MS = (10, 20, 50, 100, 200, 500, 1000, 2000, 4000)
CONDS, N_RANDOM, N_QBINS, SEP_MS = ("W", "Nup", "R"), 3000, 20, 300


def curve(V, Vs, eid, A, lags):
    n = V.shape[1]; out = []
    for l in lags:
        ok = (A + l < n); A2 = A[ok]; ok2 = eid[A2 + l] == eid[A2]; A2 = A2[ok2]
        if len(A2) < 5:
            out.append((np.nan, np.nan, len(A2))); continue
        out.append((float((V[:, A2] * V[:, A2 + l]).sum(0).mean()), float((Vs[:, A2] * Vs[:, A2 + l]).sum(0).mean()), len(A2)))
    return out


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        ef = EV / f"{stem}.parquet"
        if not ef.exists():
            return stem, "no endogenous events"
        E, UT = pd.read_parquet(ef), pd.read_parquet(EV / f"{stem}_units.parquet")
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        div = pd.read_parquet(SR / f"{stem}_units.parquet").division.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        bs, sg = DE.BIN_MS / 1000, DE.SMOOTH_MS / DE.BIN_MS; sep = int(SEP_MS / DE.BIN_MS)
        lags = [int(round(l / DE.BIN_MS)) for l in LAGS_MS]
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        for (rg, pr, fold), ut in UT.groupby(["region", "probe", "fold"]):
            held = ut[ut.role == "held"].unit.astype(int).to_numpy()
            tA = [train[u] for u in held]; tg = np.concatenate(tA); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
            o = np.argsort(tg, kind="stable"); tg, ug = tg[o], ug[o]
            for cond, (lo, hi) in EP.items():
                X, eid, tmid = binned_t(tg, ug, len(held), lo, hi, bs, DE.CAP)
                if X is None or X.shape[1] < 1000:
                    continue
                n = X.shape[1]
                Z = DE.pattern(X, sg); Zd = Z - Z.mean(0, keepdims=True); mag = np.linalg.norm(Zd, axis=0)
                V = unitise(Z); Vs = unitise(np.stack([np.roll(Z[i], int(rng.integers(n))) for i in range(len(held))]))
                te = E[(E.region == rg) & (E.probe == pr) & (E.fold == fold) & (E.cond == cond) & (E.kind == "event")].t.to_numpy()
                if len(te) < 10:
                    continue
                Aev = np.unique(np.clip(np.searchsorted(tmid, te), 0, n - 1))
                near = np.zeros(n, bool)
                for b in Aev:
                    near[max(b - sep, 0): b + sep + 1] = True
                Ar = np.sort(rng.choice(n, min(N_RANDOM, n), replace=False))
                cand = np.flatnonzero(~near)
                qs = np.quantile(mag[Aev], np.linspace(0, 1, N_QBINS + 1)); qs[0], qs[-1] = -np.inf, np.inf
                eb = np.clip(np.searchsorted(qs, mag[Aev], side="right") - 1, 0, N_QBINS - 1)
                cb = np.clip(np.searchsorted(qs, mag[cand], side="right") - 1, 0, N_QBINS - 1)
                Am = []
                for b in range(N_QBINS):
                    need, pool = int((eb == b).sum()), cand[cb == b]
                    if need and len(pool):
                        Am.append(rng.choice(pool, min(need, len(pool)), replace=False))
                Am = np.sort(np.concatenate(Am)) if Am else np.array([], int)
                base = dict(session=stem, subject=s, region=rg, probe=pr, fold=int(fold), cond=cond, n_held=len(held), state_s=n * bs)
                for kind, A in (("event", Aev), ("random", Ar), ("matched", Am)):
                    if len(A) < 10:
                        continue
                    for l_ms, (c_, f_, na) in zip(LAGS_MS, curve(V, Vs, eid, A, lags)):
                        rows.append(dict(base, anchor=kind, lag_ms=l_ms, cos=c_, floor=f_, n=na, mean_mag=float(mag[A].mean())))
        if not rows:
            return stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({R[['region', 'probe', 'fold']].drop_duplicates().shape[0]} population-folds, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if (EV / f"{f.stem}.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
