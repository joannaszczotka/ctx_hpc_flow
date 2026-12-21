"""Is the weight-derived order replayed event by event? NREM UP onsets and REM theta cycles, held-out data.

Per session, ranks and angles from half A of the stimulus-free windows (outputs/sequence_raster/, scripts/sequence_raster.py);
events from half B (the other alternate windows):
  NREM  UP onsets detected as in scripts/sequence_raster.py (end of silences >= GAP_MS in the pooled train of one random half of the
        cortical units, applied to the other units, and vice versa). Per onset, each neuron's first spike within 0..WIN_MS; for onsets
        with >= MIN_ACTIVE active neurons: Spearman rho between first-spike latency and NREM rank (half A), and the partial rho
        controlling for the neuron's UP-state rate (half-A UP-locked profile, 50..300 ms) — first-spike latency shortens with rate
        by chance. Null: ranks shuffled across the event's neurons (N_SHUF times).
  REM   theta cycles of the hippocampal scoring channel (unwrapped phase of the REM-theta-band analytic signal); per cycle, each
        neuron's first spike phase; for cycles with >= MIN_ACTIVE active neurons: resultant length of (spike phase - predicted
        phase), predicted phase = the neuron's REM plane angle oriented to half-A theta phase (sign and offset per session, as in
        notebooks/brain_sequence.ipynb); neurons in the upper half of plane participation. Null: angles shuffled across the
        cycle's neurons.
Ceiling (perfectly stereotyped events with spike noise): per event, each active neuron's first-spike latency drawn from its own
half-A UP-locked profile (inhomogeneous Poisson, conditional on a spike in the window), or its theta phase drawn from its half-A
theta-phase histogram; the same statistic computed on the draw ('rho_model', 'R_model').
Outputs (git-ignored) in outputs/sequence_stereotypy/: <session>_nrem.parquet, <session>_rem.parquet.
Process name ctxflow_stereo:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_stereo -B \\
        scripts/sequence_stereotypy.py --workers 8 > outputs/sequence_stereotypy/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg.upstates import off_periods                                   # noqa: E402
from flowccg import theta as TH                                            # noqa: E402

RUN, SR, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster", ROOT / "outputs" / "sequence_stereotypy"
GAP_MS, WIN_MS, MIN_ACTIVE, N_SHUF, MIN_CTX = 50, 200, 10, 20, 10
T_UP = np.arange(-0.15, 0.40, 0.005) + 0.0025


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y); rx -= rx.mean(); ry -= ry.mean()
    return float((rx @ ry) / np.sqrt((rx @ rx) * (ry @ ry)))


def partial_spearman(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z)); Z = np.c_[np.ones_like(rz), rz]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]; ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float((ex @ ey) / np.sqrt((ex @ ex) * (ey @ ey)))


def one_session(f):
    t0_ = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP, sequence_raster as SQ
        U = pd.read_parquet(SR / f"{stem}_units.parquet"); S = np.load(SR / f"{stem}.npz")
        z = np.load(f); n = len(z["units_probe"]); st_ = z["free_state"]
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        ti = D.trial_info(s, e); rng = np.random.default_rng(zlib.crc32(stem.encode()))
        def wins(stt):
            lo, hi = D.state_windows(ti, stt); keep = [i for i, (l, h) in enumerate(zip(lo, hi)) if D.pseudo_trials([l], [h]).size]
            lo, hi = lo[keep], hi[keep]; bi = np.arange(len(lo))[1::2]; return lo[bi], hi[bi]
        out_n, out_r = [], []
        # ---------------- NREM ----------------
        if (st_ == "N").any() and "pct200_N" in U and (U.division == "Isocortex").sum() >= MIN_CTX:
            lo, hi = wins("N"); ctx = np.flatnonzero(U.division.to_numpy() == "Isocortex")
            p_ = np.random.default_rng(zlib.crc32(stem.encode())).permutation(ctx); halves = [p_[: len(p_) // 2], p_[len(p_) // 2:]]
            rank = U.pct200_N.to_numpy(); upA = S["up_peth_A"]; rate = np.nanmean(upA[:, (T_UP > 0.05) & (T_UP < 0.30)], 1)
            # perfectly stereotyped model: first-spike latency drawn from the neuron's own half-A UP-locked profile (0..WIN_MS)
            bm = (T_UP > 0) & (T_UP < WIN_MS / 1000); lam = np.nan_to_num(np.clip(upA[:, bm], 0, None)); dt = 0.005
            surv = np.exp(-np.cumsum(np.c_[np.zeros(n), lam[:, :-1]] * dt, axis=1)); pk = surv * (1 - np.exp(-lam * dt))
            cdf = np.cumsum(pk, 1); cdf = cdf / np.maximum(cdf[:, -1:], 1e-12); t_bins = T_UP[bm] - 0.0025
            for k_ in (0, 1):
                det = halves[k_]; dtrain = np.sort(np.concatenate([train[u] for u in det]))
                ss, ee, _ = off_periods(dtrain, lo, hi, GAP_MS / 1000)
                wi = np.searchsorted(lo, ee, side="right") - 1
                ev = ee[(wi >= 0) & (ee + WIN_MS / 1000 <= hi[np.maximum(wi, 0)])]
                targets = np.setdiff1d(np.arange(n), det) if k_ == 0 else halves[0]
                targets = targets[np.isfinite(rank[targets]) & np.isfinite(rate[targets]) & (rate[targets] > 0)]
                if len(targets) < MIN_ACTIVE or not len(ev): continue
                lat = np.full((len(ev), len(targets)), np.nan)
                for j, u in enumerate(targets):
                    t = train[u]; a = np.searchsorted(t, ev); ok = a < len(t)
                    first = np.full(len(ev), np.inf); first[ok] = t[a[ok]] - ev[ok]
                    lat[:, j] = np.where(first <= WIN_MS / 1000, first * 1000, np.nan)
                for i in range(len(ev)):
                    m = np.isfinite(lat[i])
                    if m.sum() < MIN_ACTIVE: continue
                    x, r_, q = lat[i, m], rank[targets[m]], np.log(rate[targets[m]])
                    rho = spearman(x, r_); prho = partial_spearman(x, r_, q)
                    null = [spearman(x, rng.permutation(r_)) for _ in range(N_SHUF)]
                    uu = targets[m]; kb = np.array([np.searchsorted(cdf[u], rng.uniform()) for u in uu]).clip(0, len(t_bins) - 1)
                    sim = (t_bins[kb] + rng.uniform(0, 0.005, len(uu))) * 1000
                    out_n.append(dict(session=stem, event=f"{k_}_{i}", n_active=int(m.sum()), rho=rho, prho=prho, null_mean=float(np.mean(null)), null_95=float(np.percentile(null, 5)),
                                      rho_model=spearman(sim, r_)))
        # ---------------- REM ----------------
        if (st_ == "R").any() and "angle_R" in U:
            PH = np.linspace(-np.pi, np.pi, 25)[:-1] + np.pi / 24
            cA = (S["theta_hist_A"] * np.exp(1j * PH)).mean(1); phA, modA = np.angle(cA), np.abs(cA)
            ang, rad = U.angle_R.to_numpy(), U.radius_R.to_numpy()
            okR = np.isfinite(ang) & np.isfinite(phA); ref = okR & (modA > 0.1)
            if ref.sum() >= 15:
                Rf = lambda v: np.abs(np.mean(np.exp(1j * v)))
                sg = 1 if Rf(ang[ref] - phA[ref]) >= Rf(ang[ref] + phA[ref]) else -1
                off = np.angle(np.mean(np.exp(1j * (sg * ang[ref] - phA[ref])))); pred = np.angle(np.exp(1j * (sg * ang - off)))
                keep = okR & (rad >= np.nanmedian(rad[okR]))
                tp = ROOT / "outputs" / "theta_pairs" / f"{stem}_units.parquet"; ft = pd.read_parquet(tp) if tp.exists() else None
                f_th = float(ft[ft.state == "R"].f_theta.median()) if ft is not None and (ft.state == "R").any() else 7.0
                t0, fs, x = TH.load_hc(s, e); zc = TH.analytic(x, fs, (max(f_th - 2, 4.0), f_th + 2)); uph = np.unwrap(np.angle(zc))
                lo, hi = wins("R"); cyc_spk = {}
                hA = np.nan_to_num(np.clip(S["theta_hist_A"], 0, None)); hcdf = np.cumsum(hA, 1); hcdf = hcdf / np.maximum(hcdf[:, -1:], 1e-12)
                for u in np.flatnonzero(keep):
                    t = train[u]; a = np.searchsorted(t, lo); b = np.searchsorted(t, hi)
                    ts = np.concatenate([t[i:j] for i, j in zip(a, b)]) if len(lo) else np.zeros(0)
                    pos = (ts - t0) * fs; okp = (pos >= 0) & (pos < len(uph) - 1); ts, pos = ts[okp], pos[okp]
                    if not len(ts): continue
                    i0 = np.floor(pos).astype(int); fr_ = pos - i0; ph = uph[i0] * (1 - fr_) + uph[i0 + 1] * fr_
                    cyc = np.floor((ph + np.pi) / (2 * np.pi)).astype(np.int64); w = np.angle(np.exp(1j * ph))
                    first = np.unique(cyc, return_index=True)
                    for c_, i_ in zip(*first): cyc_spk.setdefault(int(c_), []).append((u, w[i_]))
                for c_, lst in cyc_spk.items():
                    if len(lst) < MIN_ACTIVE: continue
                    uu = np.array([v[0] for v in lst]); ph = np.array([v[1] for v in lst]); pr = pred[uu]
                    R = Rf(ph - pr); null = [Rf(ph - rng.permutation(pr)) for _ in range(N_SHUF)]
                    kb = np.array([np.searchsorted(hcdf[u], rng.uniform()) for u in uu]).clip(0, 23); sim = PH[kb] - np.pi / 24 + rng.uniform(0, 2 * np.pi / 24, len(uu))
                    out_r.append(dict(session=stem, cycle=c_, n_active=len(lst), R=R, null_mean=float(np.mean(null)), null_95=float(np.percentile(null, 95)), R_model=Rf(sim - pr),
                                      mean_offset=float(np.angle(np.mean(np.exp(1j * (ph - pr)))))))
        OUT.mkdir(parents=True, exist_ok=True)
        if out_n: pd.DataFrame(out_n).to_parquet(OUT / f"{stem}_nrem.parquet")
        if out_r: pd.DataFrame(out_r).to_parquet(OUT / f"{stem}_rem.parquet")
        return stem, f"ok, {len(out_n)} UP onsets, {len(out_r)} theta cycles ({time.time() - t0_:.0f} s)"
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
