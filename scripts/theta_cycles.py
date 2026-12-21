"""Theta-cycle-resolved order of unit pairs in REM and active wake: within a cycle vs across cycles.

Per session: hippocampal LFP (scoring 'HC' channel), band = REM theta peak +- 2 Hz (as scripts/theta_pairs.py); Hilbert phase,
unwrapped. Per state, cycles are cut at the phase of least firing (the circular mean phase of all included units' spikes + pi), so
that units firing near the population's preferred phase fall inside a cycle; within-cycle phase runs from -pi to pi with the
population's preferred phase at 0. Windows: stimulus-free REM windows, and "active wake" = the
stimulus-free wake windows in the top third of HC theta/delta (5-10 Hz / 1-4 Hz Welch power) of the session. Units: isocortex,
hippocampal formation and thalamus, >= MIN_SPIKES spikes in the state's windows. Per cycle, each unit's mean phase (if it fires).
  within-cycle order  for a pair (i, j), mean over cycles in which both fire of (phase_j - phase_i), radians (> 0: i fires earlier
                      in the cycle)
  across-cycle order  (M_ij - M_ji) / (M_ij + M_ji), M_ij = cycles in which i fires and j fires in the next cycle (> 0: i tends
                      to fire one cycle before j); for a half, the first cycle of each consecutive pair is in that half
  preferred-phase     angle(exp(i(phi_j - phi_i))) from each unit's circular mean phase over all its spikes in the state
Alternate stimulus-free windows give independent split halves (cycles keep the window they fall in). Spearman correlations across pairs (pairs with >= MIN_CO co-active cycles in each half):
reliability per state; REM vs active wake with independent halves, reliability-corrected (shared = cross / sqrt(rel_R rel_W));
within vs across order; within-cycle order vs preferred-phase difference. Per pair class (major divisions).
Outputs (git-ignored): outputs/theta_cycles/<session>.parquet. Process name ctxflow_thetacyc:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_thetacyc -B \\
        scripts/theta_cycles.py --workers 8 > outputs/theta_cycles/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                            # noqa: E402
from flowccg import theta as TH                                          # noqa: E402
from theta_pairs import atlas_division, theta_band, DIV                    # noqa: E402

RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "theta_cycles"
KEEP_DIV, MIN_SPIKES, MIN_CO, MIN_PAIRS, MIN_REL = ["Isocortex", "HPF", "TH"], 200, 10, 50, 0.05


def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[ok], b[ok])[0]) if ok.sum() >= MIN_PAIRS else np.nan


def cycle_matrices(trains, lo, hi, tl, Phi):
    """Per-cycle activity (B, cycles x units) and mean within-cycle phase (P), with each cycle's window id."""
    rows_c, rows_u, rows_p, rows_w = [], [], [], []
    for u, ts in enumerate(trains):
        w = TH.window_of(ts, lo, hi); keep_ = w >= 0; ts, w = ts[keep_], w[keep_]
        if ts.size == 0: continue
        ph = np.interp(ts, tl, Phi)                                      # unwrapped phase at spikes
        cyc = np.floor((ph + np.pi) / (2 * np.pi)).astype(np.int64)      # cycle edges at +-pi
        rows_c.append(cyc); rows_u.append(np.full(cyc.size, u)); rows_p.append(ph - 2 * np.pi * cyc); rows_w.append(w)
    if not rows_c: return None
    c, u, p, wspk = np.concatenate(rows_c), np.concatenate(rows_u), np.concatenate(rows_p), np.concatenate(rows_w)
    cyc_ids, ci = np.unique(c, return_inverse=True)
    wid = np.zeros(cyc_ids.size, np.int64); wid[ci] = wspk                # window of each cycle
    key = ci * len(trains) + u
    k, inv = np.unique(key, return_inverse=True)
    mean_p = np.bincount(inv, weights=p) / np.bincount(inv)
    B = np.zeros((cyc_ids.size, len(trains)), np.float32); P = np.zeros_like(B)
    B[k // len(trains), k % len(trains)] = 1.0; P[k // len(trains), k % len(trains)] = mean_p
    return cyc_ids, B, P, wid


def orders(cyc_ids, B, P, sel, wid):
    """Within-cycle mean phase difference W, co-activity N, across-cycle order X; `sel` marks the (first) cycles used."""
    Bs, Ps = B[sel], P[sel]; Q = Bs * Ps
    N = Bs.T @ Bs; S = Bs.T @ Q - Q.T @ Bs
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(N >= MIN_CO, S / N, np.nan)
    first = np.flatnonzero(sel[:-1] & (np.diff(cyc_ids) == 1) & (np.diff(wid) == 0))   # c in the selection, c+1 in the same window
    M = B[first].T @ B[first + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.where(M + M.T >= MIN_CO, (M - M.T) / (M + M.T), np.nan)
    return W, X, N


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        division = atlas_division()
        z = np.load(f)
        probes, cids, reg = z["units_probe"].astype(str), z["units_cluster_id"].astype(int), z["units_region_base"].astype(str)
        div = np.array([division(r) for r in reg]); keep = np.flatnonzero(np.isin(div, KEEP_DIV))
        if keep.size < 10: return stem, "fewer than 10 units in cortex, hippocampus and thalamus"
        t_0, fs, x = TH.load_hc(s, e); ti = D.trial_info(s, e)
        f0, band = theta_band(s, e, x, fs, t_0, ti)
        za = TH.analytic(x, fs, band); Phi = np.unwrap(np.angle(za)); tl = t_0 + np.arange(len(x)) / fs
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes[keep])}
        trains = [SP[probes[u]][int(cids[u])] for u in keep]
        wins = {}
        lo, hi = D.state_windows(ti, "R"); wins["R"] = (lo, hi)
        lo, hi = D.state_windows(ti, "W")
        if lo.size >= 6:
            td = []
            for a, b in zip(lo, hi):
                fq, P_ = TH.band_power(x, fs, [a], [b], t_0)
                td.append(np.nan if fq is None else P_[(fq >= 5) & (fq <= 10)].mean() / P_[(fq >= 1) & (fq <= 4)].mean())
            td = np.array(td); thr = np.nanpercentile(td, 200 / 3)
            wins["Wact"] = (lo[td >= thr], hi[td >= thr])
        res = {}
        for st, (lo, hi) in wins.items():
            if lo.size < 4: continue
            nsp = np.array([(TH.window_of(ts, lo, hi) >= 0).sum() for ts in trains]); good = np.flatnonzero(nsp >= MIN_SPIKES)
            if good.size < 10: continue
            pooled = np.concatenate([trains[g][TH.window_of(trains[g], lo, hi) >= 0] for g in good])
            phi_pop = np.angle(np.exp(1j * np.interp(pooled, tl, Phi)).mean())
            Phis = Phi - phi_pop                                           # cycle edges (+-pi) at phi_pop + pi; preferred phase -> 0
            cm = cycle_matrices([trains[g] for g in good], lo, hi, tl, Phis)
            if cm is None: continue
            cyc_ids, B, P, wid = cm
            # preferred phase per unit (all spikes in windows)
            pref = np.full(good.size, np.nan)
            for k_, g in enumerate(good):
                ts = trains[g][TH.window_of(trains[g], lo, hi) >= 0]
                pref[k_] = np.angle(np.exp(1j * np.interp(ts, tl, Phis)).mean())
            odd, even = (wid % 2 == 1), (wid % 2 == 0)
            res[st] = dict(units=keep[good], halves=[orders(cyc_ids, B, P, m, wid) for m in (odd, even)], full=orders(cyc_ids, B, P, np.ones(len(cyc_ids), bool), wid),
                           pref=pref, n_cycles=int(len(cyc_ids)), phi_pop=float(phi_pop))
        if not res: return stem, "no state with enough windows and units"
        rows = []
        common = np.intersect1d(res["R"]["units"], res["Wact"]["units"]) if {"R", "Wact"} <= set(res) else np.array([], int)
        def take(st, k, idx, which):                                    # matrix entries for unit list idx (upper triangle)
            pos = {u: i for i, u in enumerate(res[st]["units"])}; ii = np.array([pos[u] for u in idx])
            M = (res[st]["halves"][which] if which in (0, 1) else res[st]["full"])[k][np.ix_(ii, ii)]
            iu = np.triu_indices(len(idx), 1); return M[iu]
        for st in res:
            idx = res[st]["units"]; iu = np.triu_indices(len(idx), 1)
            dA, dB = div[idx][iu[0]], div[idx][iu[1]]
            oA = np.array([DIV.index(d_) for d_ in dA]); oB = np.array([DIV.index(d_) for d_ in dB]); cls = np.where(oA <= oB, np.char.add(np.char.add(dA, " × "), dB), np.char.add(np.char.add(dB, " × "), dA))
            Wo, We, Wf = take(st, 0, idx, 0), take(st, 0, idx, 1), take(st, 0, idx, 2)
            Xo, Xe, Xf = take(st, 1, idx, 0), take(st, 1, idx, 1), take(st, 1, idx, 2)
            pr = res[st]["pref"]; dpref = np.angle(np.exp(1j * (pr[iu[1]] - pr[iu[0]])))
            for g in ["all"] + sorted(set(cls)):
                m = np.ones(len(cls), bool) if g == "all" else (cls == g)
                if m.sum() < MIN_PAIRS: continue
                rows.append(dict(kind="state", state=st, group=g, n_pairs=int(m.sum()), n_cycles=res[st]["n_cycles"],
                                 rel_within=sp(Wo[m], We[m]), rel_across=sp(Xo[m], Xe[m]), within_vs_across=sp(Wf[m], Xf[m]),
                                 within_vs_pref=sp(Wf[m], dpref[m]), across_vs_pref=sp(Xf[m], dpref[m])))
        if common.size >= 10:
            iu = np.triu_indices(common.size, 1); dA, dB = div[common][iu[0]], div[common][iu[1]]
            oA = np.array([DIV.index(d_) for d_ in dA]); oB = np.array([DIV.index(d_) for d_ in dB]); cls = np.where(oA <= oB, np.char.add(np.char.add(dA, " × "), dB), np.char.add(np.char.add(dB, " × "), dA))
            for k, name in ((0, "within"), (1, "across")):
                Ro, Re, Wo, We = (take("R", k, common, 0), take("R", k, common, 1), take("Wact", k, common, 0), take("Wact", k, common, 1))
                for g in ["all"] + sorted(set(cls)):
                    m = np.ones(len(cls), bool) if g == "all" else (cls == g)
                    if m.sum() < MIN_PAIRS: continue
                    rR, rW = sp(Ro[m], Re[m]), sp(Wo[m], We[m]); cross = np.nanmean([sp(Ro[m], We[m]), sp(Re[m], Wo[m])])
                    rows.append(dict(kind=f"R_vs_Wact_{name}", state="R|Wact", group=g, n_pairs=int(m.sum()), rel_R=rR, rel_W=rW, cross=cross,
                                     shared=cross / np.sqrt(rR * rW) if (rR > MIN_REL and rW > MIN_REL) else np.nan))
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).assign(session=stem, subject=s, f_theta=f0).to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(keep)} units; states {list(res)}; cycles {[res[k]['n_cycles'] for k in res]}; {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only: files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {stem}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
