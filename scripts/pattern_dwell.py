"""How long a population pattern stays in place, how often it is replaced, and whether an evoked response looks the same.

Spontaneous activity of each condition (W, Wq, Wa, Nup, R; scripts/transmission_controls.state_epochs) is binned at BIN_MS and
normalised as in scripts/pattern_recurrence.py (each unit z-scored within the condition, the mean over units removed from every
bin, each bin scaled to unit length). The bins are then cut into pattern states: a state starts at a bin and takes in the next bin
while that bin's cosine to the state's running mean is at least THR. THR is set separately for each condition, as the THR_PCT
percentile of the cosines of that condition's own circularly shifted control, so that every condition is cut at the same point of
its own similarity distribution; a state also ends at the end of an epoch. Also reported, per condition, is the hold curve: the
mean cosine between bins Delta apart in the same epoch, which measures the same thing without a threshold. This gives:
  hold       mean cosine against the lag between the two bins, per condition
  dwell      distribution of state durations and the update rate (states per second), with the shifted control alongside
  halves     agreement between two disjoint halves of the units about WHEN the pattern is stable, against lag, with the same
             from the shifted data. Sharing no units, the two halves cannot be made to agree by any unit's own
             autocorrelation, which is what the plain similarity curve is made of
  boundary   autocorrelation of the state starts and its 2-12 Hz spectrum: whether the replacement is periodic, and at what rate
  phase      for conditions with theta (R, Wa), the resultant vector length of the hippocampal theta phase at the state starts
             against that of all bins: whether the replacement is clocked by theta
The yardstick is the evoked response itself: in single WAKE trials of each stimulus (never pooled, >= MIN_TR trials), the same
normalisation and the same threshold are applied from the peak of the trial-averaged response, giving
  evoked_profile   cosine between the pattern at the peak and the pattern Delta later, per trial, which is directly comparable to
                   the spontaneous "hold" curve because both come from the same code and normalisation
  evoked_dwell     how long the evoked pattern survives the same segmentation rule
so that a spontaneous state and an evoked response are measured on the same scale.
Output (git-ignored): outputs/pattern_dwell/<session>.parquet, long format.
Process name ctxflow_dwell:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_dwell -B \\
        scripts/pattern_dwell.py --workers 6 > outputs/pattern_dwell/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg import theta as TH                                           # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402
from theta_pairs import theta_band                                        # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
BIN_MS = int(os.environ.get("CTXFLOW_DWELL_BIN", 50))
POP = os.environ.get("CTXFLOW_DWELL_POP", "all")        # "all" or a division, e.g. Isocortex
PRE_MS, POST_MS, MIN_TR, MIN_HZ, MIN_UNITS, MAXBINS = 200, 500, 5, 1.0, 20, 40000
# the threshold is calibrated per condition so that the shifted control's mean dwell equals each TARGET_MS
MASK_STIMS, MASK_MS = {"click", "puff", "fast_isi_click"}, (195, 220)
OUT = ROOT / "outputs" / ("pattern_dwell" if POP == "all" else f"pattern_dwell_{POP.lower()}")
ACF_MS, DWELL_MAX_MS, TARGET_MS = 1000, 1000, (100, 200)
CONDS = ("W", "Wq", "Wa", "Nup", "R")


def binned_t(tg, ug, nu, lo, hi, bs, cap):
    """(X, epoch id, bin centre time) of counts in bs-second bins inside the epochs, at most `cap` bins."""
    nb = np.floor((hi - lo) / bs).astype(int); ok = nb >= 1
    lo, hi, nb = lo[ok], hi[ok], nb[ok]
    if nb.sum() == 0: return None, None, None
    if nb.sum() > cap:
        keep = np.zeros(len(nb), bool); c = 0
        for i in np.random.default_rng(0).permutation(len(nb)):
            if c + nb[i] > cap: continue
            keep[i] = True; c += nb[i]
        lo, hi, nb = lo[keep], hi[keep], nb[keep]
        if nb.sum() == 0: return None, None, None
    off = np.r_[0, np.cumsum(nb)]; tot = int(off[-1])
    A, B = np.searchsorted(tg, lo), np.searchsorted(tg, hi)
    flat = np.zeros(nu * tot, np.float32); eid = np.zeros(tot, np.int32); tmid = np.zeros(tot)
    for k in range(len(lo)):
        sl = slice(off[k], off[k + 1]); eid[sl] = k; tmid[sl] = lo[k] + (np.arange(nb[k]) + 0.5) * bs
        if B[k] <= A[k]: continue
        t_, u_ = tg[A[k]:B[k]], ug[A[k]:B[k]]
        bi = ((t_ - lo[k]) / bs).astype(np.int64); m = bi < nb[k]
        np.add.at(flat, u_[m] * tot + off[k] + bi[m], 1.0)
    return flat.reshape(nu, tot), eid, tmid


def unitise(V):
    V = V - V.mean(0, keepdims=True)
    return V / np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-9)


def segment(U, eid, thr):
    """Greedy pattern states: extend while the next bin matches the state's running mean. Returns (start bins, durations)."""
    n = U.shape[1]; starts, durs = [], []
    i = 0
    while i < n:
        acc = U[:, i].astype(np.float64).copy(); j = i + 1
        while j < n and eid[j] == eid[i]:
            m = acc / max(np.linalg.norm(acc), 1e-9)
            if float(m @ U[:, j]) >= thr: acc += U[:, j]; j += 1
            else: break
        starts.append(i); durs.append(j - i); i = j
    return np.array(starts), np.array(durs)


def calibrate(Us, eid, adj_s, target_ms):
    """Threshold at which the shifted control's mean dwell is target_ms, so that every condition is compared at the same null."""
    lo, hi = float(np.percentile(adj_s, 1)), float(np.percentile(adj_s, 99.9))
    for _ in range(12):
        mid = (lo + hi) / 2
        m = (segment(Us, eid, mid)[1] * BIN_MS).mean()
        if m > target_ms: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def acf_of(starts, n, maxlag):
    b = np.zeros(n); b[starts] = 1.0; b -= b.mean()
    if b.std() == 0: return np.zeros(maxlag + 1)
    f = np.fft.rfft(b, 2 * n); a = np.fft.irfft(f * np.conj(f))[: maxlag + 1]
    return a / a[0] if a[0] > 0 else np.zeros(maxlag + 1)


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
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9) for c, (lo, hi) in EP.items()}
        active = np.all([rate[c] >= MIN_HZ for c in EP], axis=0)
        uu = np.flatnonzero(active if POP == "all" else (active & (div == POP)))
        if len(uu) < MIN_UNITS: return stem, f"only {len(uu)} active {POP} units"
        tr_u = [train[u] for u in uu]
        tg_ = np.concatenate(tr_u); ug_ = np.concatenate([np.full(len(t), i) for i, t in enumerate(tr_u)])
        o = np.argsort(tg_, kind="stable"); tg_, ug_ = tg_[o], ug_[o]
        bs = BIN_MS / 1000; rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        PH = None
        try:
            t_0, fs, x = TH.load_hc(s, e); ti_ = D.trial_info(s, e); _, band = theta_band(s, e, x, fs, t_0, ti_)
            za = TH.analytic(x, fs, band); PH = (t_0, fs, np.angle(za))
        except Exception:
            pass
        sd_W = None; ADJ, STORE, SPEC = {}, {}, {}
        for cond, (lo, hi) in EP.items():
            X, eid, tmid = binned_t(tg_, ug_, len(uu), lo, hi, bs, MAXBINS)
            if X is None or X.shape[1] < 200: continue
            sd = np.maximum(X.std(1), 1e-9)
            if cond == "W": sd_W = sd
            Z = (X - X.mean(1, keepdims=True)) / sd[:, None]
            Z = Z - Z.mean(0, keepdims=True)              # remove the global component BEFORE shifting, so the control is a fair floor
            Uv = unitise(Z)
            Us = unitise(np.stack([np.roll(Z[i], int(rng.integers(Z.shape[1]))) for i in range(Z.shape[0])]))
            same = eid[:-1] == eid[1:]
            adj_s = (Us[:, :-1] * Us[:, 1:]).sum(0)[same]; adj_r = (Uv[:, :-1] * Uv[:, 1:]).sum(0)[same]
            # v(t).v(t+D) = sum_i z_i(t) z_i(t+D): every term is ONE unit at two times, so the similarity curve is a
            # weighted sum of single-unit autocorrelations and cannot report ensemble stability. The cross-unit measure is a
            # SPLIT-HALF AGREEMENT: give each disjoint half of the units its own stability-over-time, and ask whether the two
            # halves agree about WHEN the pattern is stable. Sharing no units, no unit's own autocorrelation can make them
            # agree. The lag at which the agreement is largest is the update timescale, with no threshold anywhere.
            SPEC[cond] = {}
            hA = rng.permutation(len(uu)); Ah, Bh = hA[: len(uu) // 2], hA[len(uu) // 2:]
            Zsh = np.stack([np.roll(Z[i], int(rng.integers(Z.shape[1]))) for i in range(Z.shape[0])])
            UA, UB = unitise(Z[Ah]), unitise(Z[Bh])
            SA, SB = unitise(Zsh[Ah]), unitise(Zsh[Bh])
            for lab, (Pa, Pb) in (("real", (UA, UB)), ("shuffled", (SA, SB))):
                for L2 in range(1, int(400 / BIN_MS) + 1):
                    m2 = eid[L2:] == eid[:-L2]
                    if m2.sum() < 200: continue
                    sa = (Pa[:, L2:] * Pa[:, :-L2]).sum(0)[m2]            # each half's own stability, bin by bin
                    sb = (Pb[:, L2:] * Pb[:, :-L2]).sum(0)[m2]
                    if sa.std() < 1e-12 or sb.std() < 1e-12: continue
                    SPEC[cond].setdefault(lab, []).append((L2 * BIN_MS, float(np.corrcoef(sa, sb)[0, 1]), int(m2.sum())))
            base = dict(session=stem, subject=s, cond=cond, units=len(uu), bins=X.shape[1], dur_s=dur[cond])
            ADJ[cond] = (adj_r, adj_s); STORE[cond] = (Uv, Us, eid, tmid, X.shape[1], base)
        if not STORE: return stem, "no usable conditions"
        for cond, (Uv, Us, eid, tmid, nbins, base) in STORE.items():
            adj_r, adj_s = ADJ[cond]
            rows.append(dict(base, kind="adjacent", stat="real_median", value=float(np.median(adj_r)), n=len(adj_r)))
            rows.append(dict(base, kind="adjacent", stat="shuffled_p99", value=float(np.percentile(adj_s, 99)), n=len(adj_s)))
            for lab, v_ in SPEC.get(cond, {}).items():
                for lag_, r_, n_ in v_:
                    rows.append(dict(base, kind="halves_agree", series=lab, stat="r", lag_ms=float(lag_), value=r_, n=n_))
            for L in range(1, int(DWELL_MAX_MS / BIN_MS) + 1):      # spontaneous self-similarity, same code path as the evoked profile
                if L >= Uv.shape[1]: break
                m_ = eid[L:] == eid[:-L]
                if m_.any(): rows.append(dict(base, kind="hold", lag_ms=L * BIN_MS, value=float((Uv[:, L:] * Uv[:, :-L]).sum(0)[m_].mean()),
                                              shuffled=float((Us[:, L:] * Us[:, :-L]).sum(0)[m_].mean()), n=int(m_.sum())))
            THR = {f"null{t}": calibrate(Us, eid, adj_s, t) for t in TARGET_MS}
            for pct, thr in THR.items():
                for lab, M in (("real", Uv), ("shuffled", Us)):
                    st_, du_ = segment(M, eid, thr)
                    d_ms = du_ * BIN_MS
                    b_ = dict(base, thr_rule=pct, series=lab, threshold=thr)
                    rows.append(dict(b_, kind="dwell_stat", stat="median_ms", value=float(np.median(d_ms)), n=len(du_)))
                    rows.append(dict(b_, kind="dwell_stat", stat="mean_ms", value=float(d_ms.mean()), n=len(du_)))
                    rows.append(dict(b_, kind="dwell_stat", stat="p90_ms", value=float(np.percentile(d_ms, 90)), n=len(du_)))
                    rows.append(dict(b_, kind="dwell_stat", stat="updates_per_s", value=float(len(du_) / max(nbins * bs, 1e-9)), n=len(du_)))
                    rows.append(dict(b_, kind="dwell_stat", stat="frac_bins_in_long", value=float(d_ms[d_ms >= 150].sum() / d_ms.sum()), n=len(du_)))
                    h, _ = np.histogram(d_ms, bins=np.arange(BIN_MS / 2, DWELL_MAX_MS + BIN_MS, BIN_MS))
                    for k_, v_ in enumerate(h): rows.append(dict(b_, kind="dwell_hist", dur_ms=(k_ + 1) * BIN_MS, value=float(v_ / max(h.sum(), 1)), n=int(h.sum())))
                    if lab == "real":
                        a_ = acf_of(st_, nbins, int(ACF_MS / BIN_MS))
                        for k_, v_ in enumerate(a_[1:], start=1): rows.append(dict(b_, kind="boundary_acf", lag_ms=k_ * BIN_MS, value=float(v_), n=len(st_)))
                        if PH is not None and cond in ("R", "Wa", "W"):
                            t0_, fs_, ph = PH; pos = np.clip(((tmid - t0_) * fs_).astype(int), 0, len(ph) - 1)
                            rv = lambda idx: float(np.abs(np.exp(1j * ph[pos[idx]]).mean()))
                            rows.append(dict(b_, kind="phase", stat="R_boundaries", value=rv(st_), n=len(st_)))
                            rows.append(dict(b_, kind="phase", stat="R_all_bins", value=rv(np.arange(len(pos))), n=len(pos)))
                            # Theta modulates firing, firing moves the cosine, so boundaries could be theta-locked for a reason
                            # that is not about patterns at all. The control takes the same NUMBER of bins, chosen for the
                            # largest population deviation instead of for being boundaries, and asks the same question of them.
                            dev = np.abs(Uv).sum(0)
                            top = np.argsort(-dev)[: len(st_)]
                            rows.append(dict(b_, kind="phase", stat="R_rate_matched", value=rv(top), n=len(top)))
                            rows.append(dict(b_, kind="phase", stat="R_random_matched",
                                             value=rv(rng.choice(len(pos), size=min(len(st_), len(pos)), replace=False)),
                                             n=min(len(st_), len(pos))))
        # ---- evoked yardstick, wake trials -------------------------------------------------------------------
        if sd_W is not None:
            ti = D.trial_info(s, e); tw = ti[ti.state == "W"]
            thrW = {}
            for r in rows:
                if r.get("cond") == "W" and r.get("kind") == "dwell_stat" and r.get("series") == "real": thrW[r["thr_rule"]] = r["threshold"]
            for stim, k in tw.groupby("stimulus").size().items():
                if k < MIN_TR: continue
                t_on = tw[tw.stimulus == stim].ephys_time.to_numpy(float)
                Xb = D.bin_trials(tr_u, t_on - PRE_MS / 1000, trial_s=(PRE_MS + POST_MS) / 1000, dtype=np.uint8)
                if stim in MASK_STIMS: Xb[:, :, PRE_MS + MASK_MS[0]:PRE_MS + MASK_MS[1]] = 0
                nb = Xb.shape[2] // BIN_MS; npre = PRE_MS // BIN_MS
                B = Xb[:, :, :nb * BIN_MS].reshape(Xb.shape[0], Xb.shape[1], nb, BIN_MS).sum(3).astype(np.float64)
                Dv = B - B[:, :, :npre].mean(2, keepdims=True)
                tmpl = Dv.mean(1)                                                     # units x bins
                pk = npre + int(np.argmax(np.abs(tmpl[:, npre:] / sd_W[:, None]).sum(0)))      # peak of the evoked deviation
                V = unitise(Dv.transpose(0, 2, 1).reshape(len(uu), -1) / sd_W[:, None]).reshape(len(uu), nb, B.shape[1])
                base_e = dict(session=stem, subject=s, cond="evoked", stimulus=stim, units=len(uu), trials=int(B.shape[1]), peak_ms=(pk - npre) * BIN_MS)
                for d_ in range(0, min(nb - pk, int(DWELL_MAX_MS / BIN_MS) + 1)):
                    c_ = (V[:, pk, :] * V[:, pk + d_, :]).sum(0)
                    rows.append(dict(base_e, kind="evoked_profile", lag_ms=d_ * BIN_MS, value=float(np.mean(c_)), n=int(B.shape[1])))
                for pct, thr in thrW.items():
                    du = []
                    for tr_i in range(B.shape[1]):
                        acc = V[:, pk, tr_i].astype(np.float64).copy(); j = pk + 1
                        while j < nb:
                            m = acc / max(np.linalg.norm(acc), 1e-9)
                            if float(m @ V[:, j, tr_i]) >= thr: acc += V[:, j, tr_i]; j += 1
                            else: break
                        du.append((j - pk) * BIN_MS)
                    du = np.array(du)
                    rows.append(dict(base_e, kind="evoked_dwell", thr_rule=pct, stat="median_ms", value=float(np.median(du)), n=len(du), threshold=thr))
                    rows.append(dict(base_e, kind="evoked_dwell", thr_rule=pct, stat="mean_ms", value=float(du.mean()), n=len(du), threshold=thr))
        if not rows: return stem, "nothing computed"
        out = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok, {len(uu)} units, conditions {sorted(EP)} ({time.time() - t0:.0f} s)"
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
