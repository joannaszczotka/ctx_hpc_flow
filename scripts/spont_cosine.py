"""Cosine retention from a spontaneous peak ensemble, with the Disconnection build_cosine method.

Disconnection's code/preprocessing/build_cosine.py takes as its template the cortical population vector at the time of the
largest population norm in the early window of a trial-averaged response, and reports the cosine between that template and the
population vector at every later bin, averaged over trials. Everything here follows it except the anchor: the template is found
the same way but in stimulus-free activity, so no stimulus defines when to look.

Per session, condition (scripts/transmission_controls.state_epochs: W, Wq, Wa, Nup, R) and REGION x PROBE cell of cortical units
(build_cosine's unit of analysis, MIN_UNITS of them), spikes are binned at BIN_MS, smoothed with a SMOOTH_MS Gaussian and
baseline-subtracted, giving a population vector per bin. The peak ensembles are the local maxima of that vector's norm at which
the population is above its baseline - a firing-rate peak of the ensemble - at least SEP_MS apart and far enough inside an epoch.
A bare argmax of the norm would return the top of the noise; build_template does not, because it reads a trial-averaged response,
where the noise is already averaged away. With no stimulus to average over, the equivalent demand is made on each candidate
instead: its co-activation (the mean deviation over units, in units of the ensemble's mean rate) must exceed the NULL_PCT percentile
of the same quantity for the SAME units with each one's series circularly shifted - the bar being what these units produce with
their own rates and autocorrelation but no co-activation. Two signals are used for this, each against its own null: the mean deviation over units, and the FRACTION of units above
their own baseline. The second is the more direct reading of "an ensemble event" and cannot be moved by one unit bursting,
but decoupled units already sit near 0.5 on it, so its bar has to come from the null rather than from a round number.
Four selections are written - "frac_up", "mean_dev", "both", and "top" with no bar at all - so the criterion's effect is
measured rather than assumed.
Each peak vector is one template, as a trial-averaged evoked peak is one template there. The retention curve is
    cos(template, v(peak + Delta)),  Delta from -PRE_MS to +POST_MS
averaged over peaks, with the number of peaks matched across the conditions of a cell so that no state is read from more events
than another (build_cosine's match_trials, exact here rather than by subsampling). Normalisation is build_cosine's: no z-scoring
and no removal of the mean over units, so the population's shared component counts toward the cosine as it does there.
Three baselines, as build_cosine varies its own (base_100 / base_50 / base_none): the unit's mean over the condition, a window
before the peak, and none.
Two nulls:
  shuffle_units   build_cosine's: permute unit identity in the template. Destroys the correspondence, keeps both magnitude
                  distributions. Answers whether the match is to THIS ensemble.
  circshift       roll every unit's series by its own random amount. Keeps each unit's own autocorrelation, destroys only
                  co-activation. Answers whether anything survives that single units alone could not produce.
Each curve is computed twice: on the full vectors, as build_cosine does, and on vectors with the mean over units removed from
every bin, so that the uniform component - every unit moving together, which carries no information about WHICH units - can be
told apart from a preserved pattern. The uniform component's share of the vector is reported against lag alongside.
Output (git-ignored): outputs/spont_cosine/<session>.parquet, long format (cell, cond, baseline, selection, vectors, series, lag_ms).
Process name ctxflow_spcos:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_spcos -B \\
        scripts/spont_cosine.py --workers 8 > outputs/spont_cosine/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t                                        # noqa: E402
from pattern_peaks import find_peaks                                      # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "spont_cosine"
BIN_MS, SMOOTH_MS, PRE_MS, POST_MS, SEP_MS = 10, 20, 300, 400, 300
PRE_BASE = (-500, -300)                      # the "before the peak" baseline variant
MIN_UNITS, MIN_EVENTS, MAX_PK, MIN_HZ = 5, 20, 1500, 1.0   # 3 events, build_cosine's MIN_TRIALS, is too few without a stimulus
NULL_PCT = 99.9   # a peak ensemble must beat the decoupled null's co-activation at this percentile
# A fixed "fraction of units above baseline" bar was tried and dropped: with 80+ units in a 10 ms bin most cells are silent
# whatever is happening, so it rejects on sparsity rather than on co-activation, and it is redundant - a high mean deviation
# over units already means many of them are up. It is reported per event instead of being used as a filter.
MAXBINS = 150000
CONDS = ("W", "Wq", "Wa", "Nup", "R")
BASES = ("cond_mean", "pre_peak", "none")


def smooth(X, sigma_bins):
    if sigma_bins <= 0: return X.astype(float)
    k = np.arange(-int(4 * sigma_bins), int(4 * sigma_bins) + 1)
    w = np.exp(-0.5 * (k / sigma_bins) ** 2); w /= w.sum()
    return np.apply_along_axis(lambda r: np.convolve(r, w, mode="same"), 1, X.astype(float))


def cos_curve(T, V, pk, lags):
    """Cosine between each peak's template T[:, j] and the vector `lag` bins away, averaged over peaks."""
    Tn = T[:, pk] / np.maximum(np.linalg.norm(T[:, pk], axis=0, keepdims=True), 1e-12)
    out = np.full(len(lags), np.nan)
    for i, L in enumerate(lags):
        W_ = V[:, pk + L]
        W_ = W_ / np.maximum(np.linalg.norm(W_, axis=0, keepdims=True), 1e-12)
        out[i] = float(np.clip((Tn * W_).sum(0), -1.0, 1.0).mean())
    return out


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet")
        div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if "R" not in EP or "W" not in EP: return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.all([rate[c] >= MIN_HZ for c in EP], axis=0) & (div == "Isocortex")
        cells = {}
        for u in np.flatnonzero(active):
            cells.setdefault((str(reg[u]), str(probes[u])), []).append(u)
        cells = {k: np.array(v) for k, v in cells.items() if len(v) >= MIN_UNITS}
        if not cells: return stem, "no region x probe cell with enough cortical units"
        bs, sg = BIN_MS / 1000, SMOOTH_MS / BIN_MS
        sep, pre_b, post_b = int(SEP_MS / BIN_MS), int(PRE_MS / BIN_MS), int(POST_MS / BIN_MS)
        lags = np.arange(-pre_b, post_b + 1)
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        for (rg, pr), uu in cells.items():
            tr_u = [train[u] for u in uu]
            tg_ = np.concatenate(tr_u); ug_ = np.concatenate([np.full(len(t), i) for i, t in enumerate(tr_u)])
            o = np.argsort(tg_, kind="stable"); tg_, ug_ = tg_[o], ug_[o]
            CELL = {}
            for cond, (lo, hi) in EP.items():
                X, eid, _ = binned_t(tg_, ug_, len(uu), lo, hi, bs, MAXBINS)
                if X is None or X.shape[1] < 10 * (pre_b + post_b): continue
                CELL[cond] = (smooth(X, sg), eid)
            if "W" not in CELL or "R" not in CELL: continue
            for base in BASES:
                PK, ST = {}, {}
                for cond, (Rm, eid) in CELL.items():
                    D_ = Rm - Rm.mean(1, keepdims=True)
                    V = D_ if base != "none" else Rm.astype(float)
                    nrm = np.linalg.norm(V, axis=0)
                    # Selection is on CO-ACTIVATION, not on the norm: ||v||^2 = sum_i v_i^2 is the RMS of individual
                    # deviations and is almost unchanged by decoupling the units, so thresholding it cannot tell an
                    # ensemble event from a few variable cells. The mean over units can: decoupling shrinks its spread
                    # by about sqrt(n). The template is still the population vector at that moment, as build_template's is.
                    mr = np.maximum(Rm.mean(1).mean(), 1e-12)
                    co, frac_up = D_.mean(0) / mr, (D_ > 0).mean(0)
                    Dn = np.stack([np.roll(D_[i], int(rng.integers(D_.shape[1]))) for i in range(D_.shape[0])])
                    thr_co = float(np.percentile(Dn.mean(0) / mr, NULL_PCT))
                    thr_fu = float(np.percentile((Dn > 0).mean(0), NULL_PCT))   # decoupled units already sit near 0.5, so the
                    # bar for "many units above baseline" has to come from this null, not from a round number.
                    cand = find_peaks(np.where(co > 0, co, -np.inf), eid, sep, post_b)
                    cand = cand[(cand >= pre_b) & (eid[cand] == eid[np.maximum(cand - pre_b, 0)])]
                    cfu = find_peaks(np.where(frac_up > 0, frac_up, -np.inf), eid, sep, post_b)
                    cfu = cfu[(cfu >= pre_b) & (eid[cfu] == eid[np.maximum(cfu - pre_b, 0)])]
                    PK[cond] = {"top": cand,
                                "mean_dev": cand[co[cand] >= thr_co],
                                "frac_up": cfu[frac_up[cfu] >= thr_fu],
                                "both": cand[(co[cand] >= thr_co) & (frac_up[cand] >= thr_fu)]}
                    ST[cond] = dict(V=V, Rm=Rm, nrm=nrm, co=co, thr=thr_co, thr_fu=thr_fu, frac_up=frac_up,
                                    rank={"frac_up": frac_up}, dur=Rm.shape[1] * bs)
                for sel in ("both", "mean_dev", "frac_up", "top"):
                    npk = min((len(PK[c][sel]) for c in PK), default=0)
                    if npk < MIN_EVENTS: continue
                    npk = min(npk, MAX_PK)
                    for cond in PK:
                        st = ST[cond]; V, Rm, nrm = st["V"], st["Rm"], st["nrm"]
                        p_all = PK[cond][sel]
                        rk = st["rank"].get(sel, st["co"])              # rank by the signal that selected them
                        pk = np.sort(p_all[np.argsort(-rk[p_all], kind="stable")][:npk])
                        if base == "pre_peak":
                            a_, b_ = int(PRE_BASE[0] / BIN_MS), int(PRE_BASE[1] / BIN_MS)
                            Vp = Rm - np.stack([Rm[:, pk + k].mean(1) for k in range(a_, b_)]).mean(0)[:, None]
                        else:
                            Vp = V
                        bb = dict(session=stem, subject=s, region=rg, probe=pr, units=len(uu), cond=cond, baseline=base,
                                  selection=sel, n_peaks=len(pk), n_found=len(p_all), events_per_s=len(p_all) / max(st["dur"], 1e-9))
                        rows.append(dict(bb, series="meta", stat="null_thr_meandev", lag_ms=np.nan, value=st["thr"]))
                        rows.append(dict(bb, series="meta", stat="null_thr_fracup", lag_ms=np.nan, value=st["thr_fu"]))
                        rows.append(dict(bb, series="meta", stat="fracup_over_thr", lag_ms=np.nan,
                                         value=float(np.median(st["frac_up"][pk]) / max(st["thr_fu"], 1e-12))))
                        rows.append(dict(bb, series="meta", stat="coactivation_over_thr", lag_ms=np.nan,
                                         value=float(np.median(st["co"][pk]) / max(st["thr"], 1e-12))))
                        rows.append(dict(bb, series="meta", stat="peak_coactivation", lag_ms=np.nan, value=float(np.median(st["co"][pk]))))
                        rows.append(dict(bb, series="meta", stat="frac_units_up_at_peak", lag_ms=np.nan,
                                         value=float(np.median(st["frac_up"][pk]))))
                        perm = rng.permutation(len(uu))
                        # "full" keeps the uniform component (every unit moving together), as build_cosine does; "demeaned"
                        # removes it, so only who is up RELATIVE TO THE REST counts. Comparing the two on the SAME events
                        # separates sustained population elevation from a preserved pattern.
                        for vlab, Vv in (("full", Vp), ("demeaned", Vp - Vp.mean(0, keepdims=True))):
                            Vs = np.stack([np.roll(Vv[i], int(rng.integers(Vv.shape[1]))) for i in range(Vv.shape[0])])
                            for lab, T_, V_ in (("observed", Vv, Vv), ("shuffle_units", Vv[perm], Vv), ("circshift", Vs, Vs)):
                                c_ = cos_curve(T_, V_, pk, lags)
                                for i, L in enumerate(lags):
                                    rows.append(dict(bb, vectors=vlab, series=lab, stat="cos", lag_ms=float(L * BIN_MS), value=float(c_[i])))
                        # how much of the vector is the uniform component, at the peak and after it
                        for L in lags[::5]:
                            M_ = Vp[:, pk + L]; ssq = np.maximum((M_ ** 2).sum(0), 1e-12)
                            rows.append(dict(bb, vectors="full", series="meta", stat="uniform_frac", lag_ms=float(L * BIN_MS),
                                             value=float(np.median(len(uu) * M_.mean(0) ** 2 / ssq))))
        if not rows: return stem, "no cell x condition had enough peak ensembles"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(cells)} cells, {time.time() - t0:.0f}s)"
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
