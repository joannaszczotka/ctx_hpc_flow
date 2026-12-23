"""Which cortical layers move first: at a spontaneous ensemble event, and after a stimulus.

Two groups only, supragranular (layers 1 and 2/3) and infragranular (layers 5 and 6), compared inside the same region x probe
population, so that area, probe and events are shared and only depth differs. Layer 4 is left out: a finer division rests on
layer boundaries the histology does not place reliably enough, and the agranular areas have little layer 4 to time.

Spontaneous events are detected as in `scripts/event_drivers.py` - local maxima of the population's co-activation above the
99.9th percentile of the same quantity with every unit circularly shifted - in two folds: each layer group is split in half, one half of
each group detects the events and the other halves are timed around them, then the roles swap, so every unit is timed once
and never at events it helped to detect. Inside the detector each group carries half of the co-activation signal however
many units it has, so neither group sets the event time more than the other. Stimuli: the same kind of population timed around
onset, click, flash and puff separately, with trials matched in number across states.

Each group's profile is the mean over units of the count around the event against the unit's own baseline (BASE_MS), in that
baseline's spread, and its half-rise is read off within PEAK_EVENT_MS or the stimulus's early-response window PEAK_STIM_MS. The two groups are timed on the same
number of units, drawn N_DRAW times from the larger group, so neither is timed more precisely for having more units.
diff = infragranular minus supragranular half-rise, and xlag = the shift that best aligns the infragranular profile with
the supragranular one over the rise (the more robust of the two when a group has few units); negative, the deep layers
move first.
Controls: event times shuffled uniformly within the same epochs; layer labels permuted among the timed units (one draw per
population, so that its spread across mice is a null for the cohort test).
Output (git-ignored): outputs/laminar_onset/<session>.parquet, long format.
Process name ctxflow_laminar:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_laminar -B \\
        scripts/laminar_onset.py --workers 8 > outputs/laminar_onset/run.log 2>&1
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
from pattern_dwell import binned_t                                        # noqa: E402
from spont_cosine import smooth, find_peaks, MAXBINS                      # noqa: E402
from peak_drivers import peri                                             # noqa: E402

RUN, SR, FE = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster", ROOT / "outputs" / "fast_edges"
OUT = ROOT / "outputs" / "laminar_onset"
SUPRA, INFRA = {"1", "2/3"}, {"5", "6"}
DET_BIN_MS, SMOOTH_MS, SEP_MS, NULL_PCT = 10, 20, 300, 99.9
BIN_MS, PRE_MS, POST_MS = 5, 400, 200
BASE_MS = (-400, -300)
PEAK_EVENT_MS = (-200, 60)
# The early response only: over a longer window the highest point is sometimes a late rebound, and the half-rise then
# times the wrong component.
PEAK_STIM_MS = {"click": (0, 80), "puff": (0, 80), "flash": (0, 120)}
MIN_HZ = 0.5                            # superficial units fire sparsely; a 1 Hz floor would thin that group the most
MIN_BASE_SPK = MIN_HZ * BIN_MS / 1000   # the same floor on the baseline itself, per bin and event
SMOOTH_BINS = 3                         # boxcar on each group profile before timing; the same for both groups
MAXLAG_MS = 40                          # the profile-alignment lag is searched within +/- this
XC_EVENT_MS = (-150, 60)                # stretch of the profile the alignment uses; stimuli use (-20, end of their window)
MIN_EV, MAX_EV, MIN_TR = 20, 1500, 10
MIN_STIM_LAYER = 5                      # units per layer group a population needs, in both arms
N_DRAW = 20
MASK_STIMS, MASK_MS = {"click", "puff", "fast_isi_click"}, (195, 220)
CONDS = ("W", "Nup", "R"); SMAP = {"W": "W", "Nup": "N", "R": "R"}
STIMS = ("click", "flash", "puff")


def half_rise(p, t_ms, win):
    p = np.convolve(p, np.ones(SMOOTH_BINS) / SMOOTH_BINS, mode="same")
    sel = np.flatnonzero((t_ms >= win[0]) & (t_ms <= win[1]))
    yy = p[sel]; k = int(np.argmax(yy))
    if yy[k] <= 0:
        return np.nan, np.nan
    below = np.flatnonzero(yy[: k + 1] < yy[k] / 2.0)
    if not len(below):                   # already above half at the window's start: no onset inside it
        return np.nan, float(yy[k])
    return float(t_ms[sel[below[-1]]]), float(yy[k])


def xlag(a, b, t_ms, win):
    """Lag (ms) at which profile b best matches profile a over `win`; positive, b comes later.

    Uses the whole rising shape rather than one threshold crossing, so it does not depend on either profile's height and
    is far less fragile than a half-rise when a group has few units.
    """
    k_ = np.ones(SMOOTH_BINS) / SMOOTH_BINS
    a = np.convolve(a, k_, mode="same"); b = np.convolve(b, k_, mode="same")
    sel = (t_ms >= win[0]) & (t_ms <= win[1]); x, y = a[sel], b[sel]; n = len(x)
    L = int(MAXLAG_MS // BIN_MS); cc = np.full(2 * L + 1, np.nan)
    for j, k in enumerate(range(-L, L + 1)):
        xs, ys = (x[: n - k], y[k:]) if k >= 0 else (x[-k:], y[: n + k])
        if len(xs) > 3 and xs.std() > 1e-9 and ys.std() > 1e-9:
            cc[j] = np.corrcoef(xs, ys)[0, 1]
    if not np.isfinite(cc).any():
        return np.nan
    j = int(np.nanargmax(cc)); off = 0.0
    if j == 0 or j == 2 * L:             # best at the edge of the search: no alignment inside it
        return np.nan
    if np.isfinite(cc[j - 1]) and np.isfinite(cc[j + 1]):
        den = cc[j - 1] - 2 * cc[j] + cc[j + 1]
        if abs(den) > 1e-12:
            off = 0.5 * (cc[j - 1] - cc[j + 1]) / den
    return float((j - L + off) * BIN_MS)


def unit_profiles(units, T, train, nb, t_ms, bsel, mask):
    Z = np.zeros((len(units), nb)); keep = np.ones(len(units), bool)
    msel = (t_ms >= MASK_MS[0]) & (t_ms < MASK_MS[1])
    for i, u in enumerate(units):
        c_ = peri(train[u], T, PRE_MS / 1000, POST_MS / 1000, BIN_MS / 1000, nb)
        if mask:
            c_ = c_.astype(float); c_[msel] = np.nan
            c_ = pd.Series(c_).interpolate(limit_direction="both").to_numpy()
        b_ = c_[bsel]
        if b_.mean() < MIN_BASE_SPK * len(T):
            keep[i] = False
        sd = max(b_.std(), np.sqrt(max(b_.mean(), 1e-9)), 1e-6)
        Z[i] = (c_ - b_.mean()) / sd
    return Z[keep]


def timed(Zs, Zi, t_ms, win, rng, xwin, n_draw=N_DRAW):
    """Half-rise of each group, and the lag aligning them, on equal numbers of units (larger group subsampled n_draw times)."""
    m = min(len(Zs), len(Zi))
    if m < 3:
        return None
    hs, hi_, ps, pi_, xl = (np.empty(n_draw) for _ in range(5))
    for j in range(n_draw):
        a = Zs[rng.choice(len(Zs), m, replace=False)].mean(0)
        b = Zi[rng.choice(len(Zi), m, replace=False)].mean(0)
        hs[j], ps[j] = half_rise(a, t_ms, win); hi_[j], pi_[j] = half_rise(b, t_ms, win)
        xl[j] = xlag(a, b, t_ms, xwin)
    ok = np.isfinite(hs) & np.isfinite(hi_)
    return dict(xlag=float(np.nanmedian(xl)) if np.isfinite(xl).any() else np.nan,
                hr_supra=float(np.nanmedian(hs)) if np.isfinite(hs).any() else np.nan,
                hr_infra=float(np.nanmedian(hi_)) if np.isfinite(hi_).any() else np.nan,
                diff=float(np.median(hi_[ok] - hs[ok])) if ok.any() else np.nan,
                pk_supra=float(np.nanmedian(ps)) if np.isfinite(ps).any() else np.nan,
                pk_infra=float(np.nanmedian(pi_)) if np.isfinite(pi_).any() else np.nan,
                nan_frac=float(1 - ok.mean()), m=m)


def permuted(Zs, Zi, t_ms, win, rng, xwin):
    Z = np.vstack([Zs, Zi]); o = rng.permutation(len(Z))
    return timed(Z[o[: len(Zs)]], Z[o[len(Zs):]], t_ms, win, rng, xwin, n_draw=5)


def emit(rows, bb, series, res):
    if res is None:
        return
    for k in ("xlag", "hr_supra", "hr_infra", "diff", "pk_supra", "pk_infra", "nan_frac"):
        rows.append(dict(bb, kind="timing", series=series, stat=k, lag_ms=np.nan, value=res[k], m=res["m"]))


def detect(ds, di, train, EP, bs, sg, sep, guard, rng):
    """Spontaneous events from units ds (supragranular) and di (infragranular), each group weighted to half of the signal.

    Co-activation is the weighted mean deviation of the units from their own means over the weighted mean rate; the threshold
    is the 99.9th percentile of the same quantity with every unit circularly shifted. Weighting by group rather than by unit
    keeps the larger group from setting the event time.
    """
    A = np.concatenate([ds, di])
    wt = np.concatenate([np.full(len(ds), 0.5 / len(ds)), np.full(len(di), 0.5 / len(di))])[:, None]
    tA = [train[u] for u in A]
    tg = np.concatenate(tA); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
    o = np.argsort(tg, kind="stable"); tg, ug = tg[o], ug[o]
    EV = {}
    for cond, (lo, hi) in EP.items():
        X, eid, tmid = binned_t(tg, ug, len(A), lo, hi, bs, MAXBINS)
        if X is None or X.shape[1] < 400:
            continue
        R_ = smooth(X, sg); Dd = R_ - R_.mean(1, keepdims=True); mr = max(float((wt * R_).sum(0).mean()), 1e-12)
        co = (wt * Dd).sum(0) / mr
        Dn = np.stack([np.roll(Dd[i], int(rng.integers(Dd.shape[1]))) for i in range(len(A))])
        thr = float(np.percentile((wt * Dn).sum(0) / mr, NULL_PCT))
        cand = find_peaks(np.where(co > 0, co, -np.inf), eid, sep, guard)
        cand = cand[(cand >= guard) & (eid[cand] == eid[np.maximum(cand - guard, 0)])]
        EV[cond] = (tmid[cand[co[cand] >= thr]], co[cand[co[cand] >= thr]])
    return EV


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet")
        div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        fu = pd.read_parquet(FE / f"{stem}_units.parquet")
        lmap = {(str(p), int(c)): str(l) for p, c, l in zip(fu.probe, fu.cluster_id, fu.layer)}
        lay = np.array([lmap.get((probes[u], int(cids[u])), "") for u in range(len(probes))])
        grp = np.where(np.isin(lay, list(SUPRA)), "supra", np.where(np.isin(lay, list(INFRA)), "infra", ""))
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if "R" not in EP or "W" not in EP:
            return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.flatnonzero(np.all([rate[c] >= MIN_HZ for c in EP], axis=0))
        ctx = active[(div[active] == "Isocortex") & (grp[active] != "")]
        cells = {}
        for u in ctx:
            cells.setdefault((str(reg[u]), str(probes[u])), []).append(u)
        cells = {k: np.array(v) for k, v in cells.items()
                 if min((grp[v] == "supra").sum(), (grp[v] == "infra").sum()) >= MIN_STIM_LAYER}
        if not cells:
            return stem, "no population with enough units in both layer groups"

        nb = (PRE_MS + POST_MS) // BIN_MS
        t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1])
        bs, sg = DET_BIN_MS / 1000, SMOOTH_MS / DET_BIN_MS
        sep, guard = int(SEP_MS / DET_BIN_MS), int(max(PRE_MS, POST_MS) / DET_BIN_MS)
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        ti = D.trial_info(s, e)

        for (rg, pr), uu in cells.items():
            sup, inf = uu[grp[uu] == "supra"], uu[grp[uu] == "infra"]
            base = dict(session=stem, subject=s, region=rg, probe=pr, n_supra=len(sup), n_infra=len(inf))

            # ---- spontaneous events: two folds, each detected by one half of both groups and timing the other half ----
            if min(len(sup), len(inf)) >= MIN_STIM_LAYER:
                ps_, pi_ = rng.permutation(sup), rng.permutation(inf)
                hs_, hi_ = len(ps_) // 2, len(pi_) // 2
                halves = [(ps_[:hs_], pi_[:hi_]), (ps_[hs_:], pi_[hi_:])]
                POOL = {}                    # (series, cond) -> {"supra": [...], "infra": [...]} per-unit profiles
                n_ev_tot, det_tot = {}, 0
                for f in (0, 1):
                    ds, di = halves[f]; ts, ti_ = halves[1 - f]
                    EV = detect(ds, di, train, EP, bs, sg, sep, guard, rng)
                    ok = {c: v for c, v in EV.items() if len(v[0]) >= MIN_EV}
                    if "W" not in ok or "R" not in ok:
                        continue
                    nev = min(min(len(v[0]) for v in ok.values()), MAX_EV); det_tot += len(ds) + len(di)
                    for cond, (T_all, h_all) in ok.items():
                        T = np.sort(T_all[np.argsort(-h_all)[:nev]])
                        lo, hi = EP[cond]
                        w = np.maximum(hi - lo, 0); w = w / max(w.sum(), 1e-12)
                        kk = rng.choice(len(lo), size=len(T), p=w)
                        Tsh = np.sort(lo[kk] + rng.uniform(0, 1, len(T)) * (hi - lo)[kk])
                        n_ev_tot[cond] = n_ev_tot.get(cond, 0) + len(T)
                        for tag, TT in (("observed", T), ("shuffled", Tsh)):
                            d_ = POOL.setdefault((tag, cond), {"supra": [], "infra": []})
                            d_["supra"].append(unit_profiles(ts, TT, train, nb, t_ms, bsel, False))
                            d_["infra"].append(unit_profiles(ti_, TT, train, nb, t_ms, bsel, False))
                for (tag, cond), d_ in POOL.items():
                    Zs, Zi = np.vstack(d_["supra"]), np.vstack(d_["infra"])
                    bb = dict(base, source="endogenous", cond=cond, n_events=n_ev_tot.get(cond, 0), det_units=det_tot)
                    emit(rows, bb, tag, timed(Zs, Zi, t_ms, PEAK_EVENT_MS, rng, XC_EVENT_MS))
                    if tag == "observed":
                        emit(rows, bb, "labelperm", permuted(Zs, Zi, t_ms, PEAK_EVENT_MS, rng, XC_EVENT_MS)
                             if min(len(Zs), len(Zi)) >= 3 else None)
                        for gname, Zg in (("supra", Zs), ("infra", Zi)):
                            if len(Zg):
                                pf = Zg.mean(0)
                                rows.extend(dict(bb, kind="profile", series="observed", stat=gname, lag_ms=float(t_ms[j]),
                                                 value=float(pf[j]), m=len(Zg)) for j in range(nb))

            # ---- stimuli: all of the population's units, timed around onset ----
            for stim in STIMS:
                g0 = ti[ti.stimulus == stim]
                per = {c: g0[g0.state == SMAP[c]].ephys_time.to_numpy(float) for c in EP}
                per = {c: v for c, v in per.items() if len(v) >= MIN_TR}
                if "W" not in per:
                    continue
                ntr = min(len(v) for v in per.values())
                for cond, T_all in per.items():
                    T = np.sort(T_all[:ntr]); mask = stim in MASK_STIMS
                    Zs = unit_profiles(sup, T, train, nb, t_ms, bsel, mask)
                    Zi = unit_profiles(inf, T, train, nb, t_ms, bsel, mask)
                    bb = dict(base, source=stim, cond=cond, n_events=len(T), det_units=0)
                    win = PEAK_STIM_MS[stim]; xwin = (-20, win[1])
                    emit(rows, bb, "observed", timed(Zs, Zi, t_ms, win, rng, xwin))
                    emit(rows, bb, "labelperm", permuted(Zs, Zi, t_ms, win, rng, xwin) if min(len(Zs), len(Zi)) >= 3 else None)
                    for gname, Zg in (("supra", Zs), ("infra", Zi)):
                        if len(Zg):
                            pf = Zg.mean(0)
                            rows.extend(dict(bb, kind="profile", series="observed", stat=gname, lag_ms=float(t_ms[j]),
                                             value=float(pf[j]), m=len(Zg)) for j in range(nb))
        if not rows:
            return stem, "no population produced a timing"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        n_ev = sum(1 for r in rows if r.get("source") == "endogenous" and r["kind"] == "timing")
        return stem, f"ok ({len(cells)} populations, endogenous rows {n_ev}, {time.time() - t0:.0f}s)"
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
