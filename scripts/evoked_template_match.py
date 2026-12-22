"""Does spontaneous activity re-express the wake evoked ensemble pattern?

A template is one vector over the recorded units: each unit contributes its own evoked deviation (trial mean minus that trial's
pre-stimulus baseline) at one post-stimulus latency, so the template lives in the same unit-space as the spontaneous population
vectors of scripts/pattern_recurrence.py. One template per latency (BIN_MS steps to LAT_MAX_MS) and per stimulus (click, flash,
puff; never pooled), built from WAKE trials only, at least MIN_TR of them; the 195-220 ms switching artefact is zeroed for click
and puff as in scripts/all_pairs.py.
Each template is matched by cosine to every stimulus-free population vector of a condition (W, Nup, R; scripts/
transmission_controls.state_epochs), with both sides put in the same space: every unit is divided by its own standard deviation
over that condition's spontaneous bins, and the mean over units is then removed from each vector, so that a template cannot match
simply because the stimulus and a busy moment both raise every neuron at once.
Three numbers make the match interpretable:
  reliability  cosine between templates built from odd and from even trials, in the same normalisation: the ceiling, since a
               template no more reliable than this cannot be matched better than this
  shuffle      the same match against a control in which every unit's spontaneous series is circularly shifted by its own random
               amount: the floor
  match        mean and upper quantiles of the cosine over the condition's bins, and the share of bins above the floor's 99.9th
               percentile; wake's own spontaneous activity is the positive control for REM and NREM
Output (git-ignored): outputs/evoked_template_match/<session>.parquet, long format.
Process name ctxflow_tmatch:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_tmatch -B \\
        scripts/evoked_template_match.py --workers 6 > outputs/evoked_template_match/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402
from pattern_recurrence import binned                                     # noqa: E402

RUN, SR, OUT = (ROOT / "outputs" / d for d in ("all_pairs", "sequence_raster", "evoked_template_match"))
BIN_MS, PRE_MS, LAT_MAX_MS, MIN_TR, MIN_HZ, MIN_UNITS, MAXBINS = 25, 200, 200, 5, 1.0, 20, 40000
MASK_STIMS, MASK_MS = {"click", "puff", "fast_isi_click"}, (195, 220)
CONDS = ("W", "Nup", "R")
QS = [99, 99.9]


def unitise(V):
    """Remove each vector's mean over units and scale it to unit length (V: units x vectors)."""
    V = V - V.mean(0, keepdims=True)
    return V / np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-9)


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet"); div = U_.division.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        EP = state_epochs(s, e, stem, train, div)
        EP = {c: v for c, v in EP.items() if c in CONDS}
        if "R" not in EP or "W" not in EP: return stem, f"missing conditions ({sorted(EP)})"
        ti = D.trial_info(s, e); tw = ti[ti.state == "W"]
        stims = [st for st, k in tw.groupby("stimulus").size().items() if k >= MIN_TR]
        if not stims: return stem, "no wake stimulus with enough trials"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9) for c, (lo, hi) in EP.items()}
        active = np.all([rate[c] >= MIN_HZ for c in EP], axis=0)
        pops = {"cortex": np.flatnonzero(active & (div == "Isocortex")), "all": np.flatnonzero(active)}
        nlat = LAT_MAX_MS // BIN_MS; npre = PRE_MS // BIN_MS
        rows = []; rng = np.random.default_rng(zlib.crc32(stem.encode()))
        for pname, uu in pops.items():
            if len(uu) < MIN_UNITS: continue
            tr_u = [train[u] for u in uu]
            tg_ = np.concatenate(tr_u); ug_ = np.concatenate([np.full(len(t), i) for i, t in enumerate(tr_u)])
            o = np.argsort(tg_, kind="stable"); tg_, ug_ = tg_[o], ug_[o]
            SPON = {}
            for cond, (lo, hi) in EP.items():
                X, _ = binned(tg_, ug_, len(uu), lo, hi, BIN_MS / 1000, MAXBINS)
                if X is None or X.shape[1] < 200: continue
                sd = np.maximum(X.std(1), 1e-9)
                Xs = np.stack([np.roll(X[i], int(rng.integers(X.shape[1]))) for i in range(X.shape[0])])
                SPON[cond] = (unitise((X - X.mean(1, keepdims=True)) / sd[:, None]), unitise((Xs - Xs.mean(1, keepdims=True)) / sd[:, None]), sd, X.shape[1])
            if "R" not in SPON: continue
            for stim in stims:
                t_on = tw[tw.stimulus == stim].ephys_time.to_numpy(float)
                Xb = D.bin_trials(tr_u, t_on - PRE_MS / 1000, trial_s=(PRE_MS + LAT_MAX_MS) / 1000, dtype=np.uint8)   # units x trials x ms
                if stim in MASK_STIMS: Xb[:, :, PRE_MS + MASK_MS[0]:PRE_MS + MASK_MS[1]] = 0
                nb = Xb.shape[2] // BIN_MS
                B = Xb[:, :, :nb * BIN_MS].reshape(Xb.shape[0], Xb.shape[1], nb, BIN_MS).sum(3).astype(np.float64)    # units x trials x bins
                base = B[:, :, :npre].mean(2, keepdims=True); Dv = B - base                                            # evoked deviation
                halves = {"odd": np.arange(1, B.shape[1], 2), "even": np.arange(0, B.shape[1], 2)}
                for k in range(nlat):
                    j = npre + k
                    T_all = Dv[:, :, j].mean(1)
                    T_h = {h: Dv[:, idx, j].mean(1) for h, idx in halves.items() if len(idx) >= 2}
                    for cond, (Us, Ush, sd, nbins) in SPON.items():
                        tv = unitise((T_all / sd)[:, None])[:, 0]
                        cos = tv @ Us; cs = tv @ Ush
                        thr = np.percentile(cs, 99.9)
                        rel = np.nan
                        if len(T_h) == 2:
                            a, b = (unitise((T_h[h] / sd)[:, None])[:, 0] for h in ("odd", "even")); rel = float(a @ b)
                        base_r = dict(session=stem, subject=s, pop=pname, stimulus=stim, latency_ms=k * BIN_MS, cond=cond,
                                      units=len(uu), trials=int(B.shape[1]), bins=nbins, reliability=rel)
                        rows.append(dict(base_r, stat="mean", value=float(cos.mean()), shuffled=float(cs.mean())))
                        for q in QS:
                            rows.append(dict(base_r, stat=f"p{q}", value=float(np.percentile(cos, q)), shuffled=float(np.percentile(cs, q))))
                        rows.append(dict(base_r, stat="frac_above_shuffle", value=float((cos > thr).mean()), shuffled=0.001))
        if not rows: return stem, "no usable populations"
        out = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok, stimuli {stims}, conditions {sorted(EP)} ({time.time() - t0:.0f} s)"
    except Exception:
        return stem, "ERROR " + traceback.format_exc()[-700:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
