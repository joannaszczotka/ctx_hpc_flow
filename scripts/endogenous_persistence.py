"""Persistence of endogenous events, measured as Disconnection's build_cosine measures cosine retention.

Events and matched control moments are those of `scripts/detect_endogenous_events.py`. For every population (one cortical
area on one probe) ALL of its units are used, in both folds; each fold's events are measured separately. As in Disconnection
(code/preprocessing/build_cosine.py on the prep_PSTHs rates):
  rates     spikes in BIN_MS bins, smoothed with a CAUSAL half-Gaussian of SD SIGMA_MS cut at CUT_SIG SDs (so a spike only
            raises the rate after it), in Hz
  baseline  per unit and per event, the mean rate in BASE_MS before the event, subtracted
  template  the population vector at the bin of largest population norm within TMPL_WIN of the event (build_cosine takes the
            peak norm of the early response; here the event's own peak, since there is no stimulus onset)
  retention the cosine between the template and the population vector at each lag in LAGS_MS after the template bin, no
            z-scoring and no removal of the mean over units, as there
  floor     build_cosine's shuffle_units null: the same cosine with unit identity permuted in the template, mean of N_PERM
            permutations (the same permutations for every event of a population)
Control moments are measured identically, so events can be set against random moments of the same epochs. The window reaches
PRE_MS before and POST_MS after the event (plus the kernel's warm-up), slightly beyond the detector's guard.
With CTXFLOW_ENDO_ALL=1 it reads the all-units events and writes outputs/endogenous_persistence_all/ (with CTXFLOW_ENDO_MINU=n,
the _u<n> versions).
Output (git-ignored): outputs/endogenous_persistence/<session>.parquet, one row per event or control moment and fold, with
t_tmpl_ms (template bin relative to the event), tmpl_norm (Hz), n_units, cos_<lag> and floor_<lag> (lag in ms from the template).
Process name ctxflow_persist:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_persist -B \\
        scripts/endogenous_persistence.py --workers 8 > outputs/endogenous_persistence/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

ALL = os.environ.get("CTXFLOW_ENDO_ALL", "") == "1"     # the events of the all-units detector
RUN = ROOT / "outputs" / "all_pairs"
_SUF = (f"_u{os.environ['CTXFLOW_ENDO_MINU']}" if os.environ.get("CTXFLOW_ENDO_MINU", "16") != "16" else "")
EV = ROOT / "outputs" / (("endogenous_events_all" + _SUF) if ALL else "endogenous_events")
OUT = ROOT / "outputs" / (("endogenous_persistence_all" + _SUF) if ALL else "endogenous_persistence")
BIN_MS, SIGMA_MS, CUT_SIG = 5, 25, 5
PRE_MS, POST_MS, BASE_MS, TMPL_WIN = 500, 500, (-300, -100), (-50, 100)
LAGS_MS = tuple(range(-50, 401, 25))
N_PERM, CHUNK = 20, 400

KER = np.exp(-0.5 * (np.arange(CUT_SIG * SIGMA_MS // BIN_MS + 1) * BIN_MS / SIGMA_MS) ** 2); KER /= KER.sum()
WARM = len(KER) - 1                                   # bins needed before the window for full kernel support
NB = (PRE_MS + POST_MS) // BIN_MS
T_MS = (np.arange(NB) + 0.5) * BIN_MS - PRE_MS        # bin centres relative to the event
OFFS = np.arange(-(PRE_MS + WARM * BIN_MS), POST_MS + 1, BIN_MS) / 1000
BASE = (T_MS >= BASE_MS[0]) & (T_MS < BASE_MS[1])
TW = np.flatnonzero((T_MS >= TMPL_WIN[0]) & (T_MS <= TMPL_WIN[1]))
LAG_B = np.array([l // BIN_MS for l in LAGS_MS])


def cosine(a, b):
    na, nb_ = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((na > 1e-10) & (nb_ > 1e-10), (a * b).sum(0) / (na * nb_), np.nan)


def measure(trains, T, perms):
    """Per moment: template bin (ms), template norm, and cosine / shuffle floor at every lag."""
    edges = T[:, None] + OFFS[None, :]
    X = np.stack([np.diff(np.searchsorted(tr, edges), axis=1) for tr in trains]).astype(np.float32)
    X = lfilter(KER, 1.0, X, axis=2)[:, :, WARM:] / (BIN_MS / 1000)          # causal smoothing, Hz
    X = X - X[:, :, BASE].mean(2, keepdims=True)
    ne = len(T); e = np.arange(ne)
    k = TW[np.argmax(np.linalg.norm(X[:, :, TW], axis=0), axis=1)]
    tmpl = X[:, e, k]
    cos, flo = np.full((ne, len(LAG_B)), np.nan), np.full((ne, len(LAG_B)), np.nan)
    for j, lb in enumerate(LAG_B):
        idx = k + lb; ok = (idx >= 0) & (idx < NB)
        V = X[:, e[ok], idx[ok]]
        cos[ok, j] = cosine(tmpl[:, ok], V)
        flo[ok, j] = np.nanmean([cosine(tmpl[p][:, ok], V) for p in perms], axis=0)
    return T_MS[k], np.linalg.norm(tmpl, axis=0), cos, flo


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        E, UT = pd.read_parquet(EV / f"{stem}.parquet"), pd.read_parquet(EV / f"{stem}_units.parquet")
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        rows = []
        for (rg, pr), ut in UT.groupby(["region", "probe"]):
            units = np.sort(ut.unit.astype(int).unique())
            sp = AP.spikes_for(s, e, pr, [int(cids[u]) for u in units])
            trains = [np.asarray(sp[int(cids[u])], float) for u in units]
            rng = np.random.default_rng(zlib.crc32(f"{stem}_{rg}_{pr}".encode()))
            perms = [rng.permutation(len(units)) for _ in range(N_PERM)]
            ev = E[(E.region == rg) & (E.probe == pr)].reset_index(drop=True)
            for i in range(0, len(ev), CHUNK):
                part = ev.iloc[i:i + CHUNK]
                tt, nrm, cos, flo = measure(trains, part.t.to_numpy(), perms)
                out = part[["session", "subject", "region", "probe", "fold", "cond", "kind", "t", "height"]].copy()
                out["n_units"] = len(units); out["t_tmpl_ms"] = tt; out["tmpl_norm"] = nrm
                for j, l in enumerate(LAGS_MS):
                    out[f"cos_{l}"] = cos[:, j]; out[f"floor_{l}"] = flo[:, j]
                rows.append(out)
        if not rows:
            return stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.concat(rows, ignore_index=True)
        tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(R)} moments, {UT.groupby(['region', 'probe']).ngroups} populations, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if (EV / f"{f.stem}_units.parquet").exists() and a.only in f.stem]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
