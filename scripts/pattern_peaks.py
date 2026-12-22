"""Does the pattern that follows a spontaneous firing-rate peak persist in REM as it does in wake?

scripts/pattern_dwell.py anchors its yardstick at the peak of a wake evoked response, which is a selected, stimulus-driven,
wake moment; its spontaneous curves are anchored at every bin instead, so the two sides are not selected the same way. This
script removes the stimulus from the anchor and keeps the selection: inside each condition it finds moments that look like an
evoked peak but follow nothing, and asks how long the population pattern at that moment survives.

Per session and condition (scripts/transmission_controls.state_epochs: W, Wq, Wa, Nup, R), spikes of the chosen population are
binned at BIN_MS inside the condition's epochs and each unit is centred on its own mean in that condition. Two scalings:
"sdW" divides every condition by the unit's WAKE standard deviation, which is what the evoked yardstick uses, so peak heights
and vectors are on one scale across conditions; "sdown" divides by the condition's own, as the hold curves of
scripts/pattern_dwell.py do. Two definitions of a peak, both taken before the mean over units is removed:
    up    mean over units of the signed deviation - a population firing-rate maximum
    abs   mean over units of its absolute value - the quantity the evoked anchor maximises
Peaks are the local maxima of that signal, at least SEP_MS apart, with the whole WIN_MS window after them inside one epoch.
The strongest NPK of them are kept, NPK matched across the conditions of a session so that no condition is read from more
anchors than another. For each peak the population vector is demeaned over units and scaled to unit length, and the profile is
the cosine between the vector at the peak and the vector Delta later, averaged over peaks: the same quantity as the evoked
profile and the hold curve, differing only in where it starts.
  peak_profile  cosine against Delta, per condition, scaling, peak definition and peak-height band (BAND_PCT of the wake
                distribution, so a band is the same height in every condition), with the circularly shifted control alongside
  hold          the same from every bin rather than from a peak, which is what the profile is gained against
  peak_stats    how many peaks were found and kept, and their height, per condition
  event_stats   whether a peak is a discrete event at all: the spread, skew and kurtosis of the population signal, how far a peak
                rises above it in its own standard deviations, how much more often it passes three of them than a Gaussian signal
                would, and - at peaks against ordinary bins - how much of the deviation is a uniform rise of every unit, how many
                units carry it, and how much peaks resemble each other
Output (git-ignored): outputs/pattern_peaks/<session>.parquet, long format. CTXFLOW_PEAKS_POP restricts the population to one
division (written to outputs/pattern_peaks_<pop>/), CTXFLOW_PEAKS_BIN sets the bin in ms.
Process name ctxflow_peaks:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_peaks -B \\
        scripts/pattern_peaks.py --workers 6 > outputs/pattern_peaks/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t, unitise                               # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
BIN_MS = int(os.environ.get("CTXFLOW_PEAKS_BIN", 25))
POP = os.environ.get("CTXFLOW_PEAKS_POP", "all")
OUT = ROOT / "outputs" / ("pattern_peaks" if POP == "all" else f"pattern_peaks_{POP.lower()}")
MIN_HZ, MIN_UNITS, MAXBINS = 1.0, 20, 40000
SEP_MS, WIN_MS, MAX_PK, MIN_PK = 300, 400, 2000, 40
BAND_PCT = (50, 75, 90, 95, 99)          # peak-height bands, as percentiles of the WAKE signal
CONDS = ("W", "Wq", "Wa", "Nup", "R")


def find_peaks(g, eid, sep, win):
    """Local maxima of g, at least `sep` bins apart, with `win` bins after them inside the same epoch, strongest first."""
    n = len(g)
    loc = np.flatnonzero((g[1:-1] >= g[:-2]) & (g[1:-1] > g[2:])) + 1
    if not len(loc): return loc
    ok = (loc + win < n); loc = loc[ok]
    loc = loc[eid[loc] == eid[np.minimum(loc + win, n - 1)]]
    if not len(loc): return loc
    order = loc[np.argsort(-g[loc], kind="stable")]       # greedy: take the strongest, drop everything within `sep`
    keep, taken = [], np.zeros(n, bool)
    for p in order:
        a, b = max(p - sep, 0), min(p + sep + 1, n)
        if taken[a:b].any(): continue
        keep.append(p); taken[p] = True
    return np.array(sorted(keep), int)


def profile(U, pk, nlag):
    """Mean cosine between the vector at each peak and the vector `d` bins later, d = 0..nlag."""
    return np.array([float((U[:, pk] * U[:, pk + d]).sum(0).mean()) for d in range(nlag + 1)])


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); n = len(z["units_probe"]); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet"); div = U_.division.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if "R" not in EP or "W" not in EP: return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.all([rate[c] >= MIN_HZ for c in EP], axis=0)
        uu = np.flatnonzero(active if POP == "all" else (active & (div == POP)))
        if len(uu) < MIN_UNITS: return stem, f"only {len(uu)} active {POP} units"
        tr_u = [train[u] for u in uu]
        tg_ = np.concatenate(tr_u); ug_ = np.concatenate([np.full(len(t), i) for i, t in enumerate(tr_u)])
        o = np.argsort(tg_, kind="stable"); tg_, ug_ = tg_[o], ug_[o]
        bs = BIN_MS / 1000; rng = np.random.default_rng(zlib.crc32(stem.encode()))
        sep, nlag = int(round(SEP_MS / BIN_MS)), int(round(WIN_MS / BIN_MS))

        BIN = {}                                                   # condition -> (centred counts, epoch id)
        for cond, (lo, hi) in EP.items():
            X, eid, _ = binned_t(tg_, ug_, len(uu), lo, hi, bs, MAXBINS)
            if X is None or X.shape[1] < 400: continue
            BIN[cond] = (X - X.mean(1, keepdims=True), np.maximum(X.std(1), 1e-9), eid)
        if "W" not in BIN or "R" not in BIN: return stem, f"too few bins ({sorted(BIN)})"
        sd_W = BIN["W"][1]

        rows, base0 = [], dict(session=stem, subject=s, units=len(uu), bin_ms=BIN_MS)
        for scal in ("sdW", "sdown"):
            Zc, SIG, EID = {}, {}, {}
            for cond, (Xc, sd_c, eid) in BIN.items():
                Z = Xc / (sd_W if scal == "sdW" else sd_c)[:, None]
                Zc[cond] = Z; EID[cond] = eid
                SIG[cond] = {"up": Z.mean(0), "abs": np.abs(Z).mean(0)}
            for sig in ("up", "abs"):
                edges = np.percentile(SIG["W"][sig], BAND_PCT)                  # bands fixed on wake, so a band is one height everywhere
                PK = {c: find_peaks(SIG[c][sig], EID[c], sep, nlag) for c in Zc}
                npk = min((len(v) for v in PK.values()), default=0)
                if npk < MIN_PK: continue
                npk = min(npk, MAX_PK)
                for cond, Z in Zc.items():
                    g = SIG[cond][sig]; pk_all = PK[cond]
                    pk = np.sort(pk_all[np.argsort(-g[pk_all], kind="stable")][:npk])    # the strongest, same count in every condition
                    U = unitise(Z)
                    Zs = np.stack([np.roll(Z[i], int(rng.integers(Z.shape[1]))) for i in range(Z.shape[0])])
                    Us = unitise(Zs)
                    b_ = dict(base0, cond=cond, scaling=scal, signal=sig)
                    rows.append(dict(b_, kind="peak_stats", stat="n_found", value=float(len(pk_all)), n=len(pk_all)))
                    rows.append(dict(b_, kind="peak_stats", stat="n_used", value=float(len(pk)), n=len(pk)))
                    rows.append(dict(b_, kind="peak_stats", stat="height_median", value=float(np.median(g[pk])), n=len(pk)))
                    rows.append(dict(b_, kind="peak_stats", stat="height_all_median", value=float(np.median(g)), n=len(g)))
                    # is a peak a discrete event, or just the top of a smoothly varying signal?
                    nbz, gm, gs = Z.shape[1], float(np.median(g)), float(max(g.std(), 1e-12))
                    c3 = float(np.mean(g > gm + 3 * gs))                      # a Gaussian signal gives 0.00135
                    rows.append(dict(b_, kind="event_stats", stat="g_sd", value=gs, n=nbz))
                    rows.append(dict(b_, kind="event_stats", stat="g_skew", value=float(((g - g.mean()) ** 3).mean() / gs ** 3), n=nbz))
                    rows.append(dict(b_, kind="event_stats", stat="g_kurtosis", value=float(((g - g.mean()) ** 4).mean() / gs ** 4 - 3.0), n=nbz))
                    rows.append(dict(b_, kind="event_stats", stat="frac_over_3sd", value=c3, n=nbz))
                    rows.append(dict(b_, kind="event_stats", stat="excess_over_gaussian", value=c3 / 0.0013499, n=nbz))
                    rows.append(dict(b_, kind="event_stats", stat="height_sd_units", value=float(np.median((g[pk] - gm) / gs)), n=len(pk)))
                    rows.append(dict(b_, kind="event_stats", stat="peaks_per_s", value=float(len(pk_all) / max(nbz * (BIN_MS / 1000), 1e-9)), n=len(pk_all)))
                    # how differentiated is the population at a peak: uniform rise of everybody, or a specific subset?
                    rnd = rng.choice(nbz, size=min(len(pk), nbz), replace=False)
                    for lab_, idx_ in (("peak", pk), ("allbins", rnd)):
                        M_ = Z[:, idx_]; ssq = np.maximum((M_ ** 2).sum(0), 1e-12)
                        rows.append(dict(b_, kind="event_stats", stat=f"uniform_frac_{lab_}",
                                         value=float(np.median(len(uu) * M_.mean(0) ** 2 / ssq)), n=len(idx_)))
                        rows.append(dict(b_, kind="event_stats", stat=f"participation_{lab_}",
                                         value=float(np.median(np.abs(M_).sum(0) ** 2 / (len(uu) * ssq))), n=len(idx_)))
                        V_ = U[:, idx_] if lab_ == "peak" else unitise(Z)[:, idx_]
                        C_ = V_.T @ V_; off = ~np.eye(len(idx_), dtype=bool)   # do peaks resemble each other more than ordinary moments do?
                        rows.append(dict(b_, kind="event_stats", stat=f"self_similarity_{lab_}", value=float(C_[off].mean()), n=len(idx_)))
                    pr, prs = profile(U, pk, nlag), profile(Us, pk, nlag)
                    for d in range(nlag + 1):
                        rows.append(dict(b_, kind="peak_profile", band="all", lag_ms=d * BIN_MS, value=pr[d], shuffled=prs[d], n=len(pk)))
                    m_ = EID[cond][nlag:] == EID[cond][:-nlag] if nlag < Z.shape[1] else None
                    for d in range(1, nlag + 1):                                         # every bin, for the gain the anchor buys
                        mm = EID[cond][d:] == EID[cond][:-d]
                        if mm.any(): rows.append(dict(b_, kind="hold", band="all", lag_ms=d * BIN_MS,
                                                      value=float((U[:, d:] * U[:, :-d]).sum(0)[mm].mean()),
                                                      shuffled=float((Us[:, d:] * Us[:, :-d]).sum(0)[mm].mean()), n=int(mm.sum())))
                    bi = np.searchsorted(edges, g[pk_all])                                # height-matched bands, all peaks
                    for k_ in range(len(BAND_PCT) + 1):
                        sel = np.sort(pk_all[bi == k_])
                        if len(sel) < MIN_PK: continue
                        lab = f"<p{BAND_PCT[0]}" if k_ == 0 else (f">p{BAND_PCT[-1]}" if k_ == len(BAND_PCT) else f"p{BAND_PCT[k_-1]}-{BAND_PCT[k_]}")
                        pb = profile(U, sel, nlag)
                        for d in range(nlag + 1):
                            rows.append(dict(b_, kind="peak_profile", band=lab, lag_ms=d * BIN_MS, value=pb[d], n=len(sel)))
        if not rows: return stem, "no condition had enough peaks"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(uu)} units, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--force", action="store_true")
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
