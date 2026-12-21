"""Per-unit lead/lag rank from the directed weights, and the same units' firing around population events, cross-validated.

Per session (all single units of scripts/all_pairs.py), the stimulus-free windows of each state (the same windows and order as
scripts/all_pairs.py) are split into alternate halves:
  half A  rank: each unit's mean directed weight to all simultaneously recorded units (>= MIN_HZ in the half), slow (200 ms
          jitter) and intermediate (50 ms, outputs/all_pairs_j50/) timescale, per state, and its percentile within the session
          (1 = fires earliest); REM plane-1 angle of the slow matrix (eigenvectors of iW, as scripts/skew_structure.py);
  half B  firing: NREM UP onsets (end of silences >= GAP_MS in the pooled train of one random half of the session's cortical
          units, applied to all units not in that half, and vice versa) -> peri-onset rate, -150..+400 ms, 5 ms bins (also on half A,
          'up_peth_A', for predictions that must not use one half only); REM
          theta phase of every spike (hippocampal scoring channel, REM theta peak from scripts/theta_pairs.py +/- 2 Hz) ->
          24-bin phase histogram (also on half A, 'theta_hist_A', to orient each session's REM plane without using half B).
Stimulus responses (separate data): wake trials of click, flash and puff (never pooled), peri-stimulus rate -200..+500 ms,
5 ms bins (click / puff spikes in 195-220 ms set to zero, as everywhere).
Outputs (git-ignored) in outputs/sequence_raster/<session>.npz (arrays per unit) and <session>_units.parquet.
Process name ctxflow_seqraster:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_seqraster -B \\
        scripts/sequence_raster.py --workers 8 > outputs/sequence_raster/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402
from flowccg.upstates import off_periods                                   # noqa: E402
from flowccg import theta as TH                                            # noqa: E402

RUN, RUN50, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "all_pairs_j50", ROOT / "outputs" / "sequence_raster"
STATES, MIN_HZ, GAP_MS, MIN_CTX = ["W", "N", "R"], 0.5, 50, 10
UP_WIN, STIM_WIN, BIN = (-0.15, 0.40), (-0.20, 0.50), 0.005
MASK = (0.195, 0.220)
DIV = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]


def atlas():
    st = pd.read_csv(Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2" / "structures.csv")
    i_ = dict(zip(st.acronym, st.id)); p_ = {int(i): str(p) for i, p in zip(st.id, st.structure_id_path)}
    excl = [i_["fiber tracts"], i_["VS"]]
    def division(a):
        i = i_.get(a)
        if i is None or any(f"/{e}/" in p_[int(i)] for e in excl): return "other"
        return next((d for d in DIV if f"/{i_[d]}/" in p_[int(i)]), "other")
    return division


def peth(train, events, win, mask=None):
    """Mean rate (Hz) of one spike train around events, BIN bins over win."""
    edges = np.arange(win[0], win[1] + BIN / 2, BIN)
    if not len(events): return np.full(len(edges) - 1, np.nan)
    a = np.searchsorted(train, events + win[0]); b = np.searchsorted(train, events + win[1])
    rel = np.concatenate([train[i:j] - e for i, j, e in zip(a, b, events)]) if len(events) else np.zeros(0)
    h = np.histogram(rel, edges)[0] / len(events) / BIN
    if mask is not None:
        c = (edges[:-1] + BIN / 2); h[(c >= mask[0]) & (c < mask[1])] = np.nan
    return h


def rank_and_angle(d, spk, ntr, sel, L, n, ia, ib):
    fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
    ok = fr >= MIN_HZ
    M = np.full((n, n), np.nan); M[ia, ib] = w; M[ib, ia] = -w
    M[~ok, :] = np.nan; M[:, ~ok] = np.nan; np.fill_diagonal(M, np.nan)
    score = np.where(ok, np.nanmean(M, axis=1), np.nan)
    pct = np.full(n, np.nan); v = np.flatnonzero(ok & np.isfinite(score))
    if len(v) > 1: pct[v] = (np.argsort(np.argsort(score[v])) / (len(v) - 1))
    ang, rad = np.full(n, np.nan), np.full(n, np.nan)
    if len(v) >= 10:
        Mv = np.nan_to_num(M[np.ix_(v, v)]); lam, V = np.linalg.eigh(1j * Mv); x = V[:, np.argmax(lam)]
        a_, b_ = x.real, x.imag; a_ /= np.linalg.norm(a_); b_ = b_ - (a_ @ b_) * a_; b_ /= np.linalg.norm(b_)
        ang[v], rad[v] = np.arctan2(b_, a_), np.hypot(a_, b_)
    return score, pct, ang, rad, fr


def one_session(f):
    t0_ = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        division = atlas()
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        reg, hist = z["units_region_base"].astype(str), z["units_histology"].astype(str)
        div = np.array([division(r) for r in reg])
        st_, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        z50 = np.load(RUN50 / f.name) if (RUN50 / f.name).exists() else None
        U = pd.DataFrame(dict(session=stem, subject=s, unit=np.arange(n), probe=probes, cluster_id=cids, region=reg, histology=hist, division=div))
        out = {}
        # ---- ranks on half A ----
        half = {}
        for stt in STATES:
            blk = np.flatnonzero(st_ == stt)
            if not len(blk): continue
            half[stt] = (blk[0::2], blk[1::2])
            for L, src in ((200, z), (50, z50)):
                if src is None: continue
                sc, pc, an, ra, fr = rank_and_angle(src[f"free_d{L}"], spk, ntr, half[stt][0], L, n, ia, ib)
                U[f"score{L}_{stt}"], U[f"pct{L}_{stt}"] = sc, pc
                if L == 200: U[f"angle_{stt}"], U[f"radius_{stt}"], U[f"rateA_{stt}"] = an, ra, fr
        # ---- spikes and windows (same order as all_pairs) ----
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        ti = D.trial_info(s, e); wins = {}
        for stt in half:
            lo, hi = D.state_windows(ti, stt)
            keep = [i for i, (l, h) in enumerate(zip(lo, hi)) if D.pseudo_trials([l], [h]).size]
            lo, hi = lo[keep], hi[keep]
            if len(lo) != (st_ == stt).sum(): return stem, f"window mismatch in {stt}: {len(lo)} vs {(st_ == stt).sum()}"
            wins[stt] = (lo, hi)
        # ---- NREM UP onsets on half B ----
        up = np.full((n, int(round((UP_WIN[1] - UP_WIN[0]) / BIN))), np.nan); upA = up.copy(); n_on = 0
        ctx = np.flatnonzero(div == "Isocortex")
        if "N" in half and len(ctx) >= MIN_CTX:
            rng = np.random.default_rng(zlib.crc32(stem.encode())); p_ = rng.permutation(ctx); halves = [p_[: len(p_) // 2], p_[len(p_) // 2:]]
            for arr, par in ((up, 1), (upA, 0)):
                bi = np.arange((st_ == "N").sum())[par::2]; lo, hi = wins["N"][0][bi], wins["N"][1][bi]
                for k_ in (0, 1):
                    det = halves[k_]; dtrain = np.sort(np.concatenate([train[u] for u in det]))
                    ss, ee, _ = off_periods(dtrain, lo, hi, GAP_MS / 1000)
                    wi = np.searchsorted(lo, ee, side="right") - 1
                    okw = (wi >= 0) & (ee + UP_WIN[0] >= lo[np.maximum(wi, 0)]) & (ee + UP_WIN[1] <= hi[np.maximum(wi, 0)])
                    ev = ee[okw]
                    if par == 1: n_on += len(ev)
                    targets = np.setdiff1d(np.arange(n), det) if k_ == 0 else halves[0]
                    for u in targets: arr[u] = peth(train[u], ev, UP_WIN)
            U["up_onsets"] = n_on // 2
        out["up_peth"] = up.astype(np.float32); out["up_peth_A"] = upA.astype(np.float32)
        # ---- REM theta phase on half B ----
        th = np.full((n, 24), np.nan); thA = np.full((n, 24), np.nan); U["theta_f"] = np.nan
        if "R" in half:
            tp = ROOT / "outputs" / "theta_pairs" / f"{stem}_units.parquet"
            ft = pd.read_parquet(tp) if tp.exists() else None
            f_th = float(ft[ft.state == "R"].f_theta.median()) if ft is not None and (ft.state == "R").any() else 7.0
            try:
                t0, fs, x = TH.load_hc(s, e)
                zc = TH.analytic(x, fs, (max(f_th - 2, 4.0), f_th + 2)); U["theta_f"] = f_th
                for arr, par in ((th, 1), (thA, 0)):
                    bi = np.arange((st_ == "R").sum())[par::2]; lo, hi = wins["R"][0][bi], wins["R"][1][bi]
                    for u in range(n):
                        t = train[u]; a = np.searchsorted(t, lo); b = np.searchsorted(t, hi)
                        ts = np.concatenate([t[i:j] for i, j in zip(a, b)]) if len(lo) else np.zeros(0)
                        if len(ts) < 20: continue
                        ph = np.angle(TH.spike_phasors(zc, t0, fs, ts)); ph = ph[np.isfinite(ph)]
                        arr[u] = np.histogram(ph, np.linspace(-np.pi, np.pi, 25))[0] / max(len(ph), 1) * 24
                U["theta_ok"] = True
            except Exception as ex:
                U["theta_ok"] = False; U["theta_err"] = repr(ex)[:120]
        out["theta_hist"] = th.astype(np.float32); out["theta_hist_A"] = thA.astype(np.float32)
        # ---- wake stimulus PSTHs (separate trials) ----
        for m in ("click", "flash", "puff"):
            ev = ti[(ti.state == "W") & (ti.stimulus == m)].ephys_time.to_numpy(float)
            mk = MASK if m in ("click", "puff") else None
            out[f"psth_{m}"] = np.stack([peth(train[u], np.sort(ev), STIM_WIN, mk) for u in range(n)]).astype(np.float32) if len(ev) >= 5 else np.full((n, int(round((STIM_WIN[1] - STIM_WIN[0]) / BIN))), np.nan, np.float32)
            U[f"n_{m}"] = len(ev)
        np.savez_compressed(OUT / f"{stem}.npz", **out); U.to_parquet(OUT / f"{stem}_units.parquet")
        return stem, f"ok, {n} units, {n_on // 2} UP onsets, theta {'ok' if U.get('theta_ok', pd.Series([False])).all() else 'missing'} ({time.time() - t0_:.0f} s)"
    except Exception:
        return stem, "ERROR " + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
