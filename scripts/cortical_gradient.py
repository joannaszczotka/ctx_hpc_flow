"""Cortical front-to-back timing: NREM UP-onset travelling waves and stimulus response latencies, per area.

Units: single units in isocortex (outputs/all_pairs/<session>.npz unit table; spikes from the cohort cache); area = region label,
anterior-posterior position = Allen area centre (outputs/brain_maps/region_centroids.csv, larger = more posterior); areas with
>= MIN_UNITS units.
  travelling waves  per state (NREM, REM), stimulus-free windows. Each area's units split at random into a detection half and a
                    measurement half. DOWN periods = silences >= GAP_MS of the pooled detection half of all areas
                    (flowccg.upstates.off_periods); UP onset t0 = the first detection spike after the silence. Per area, the
                    rate of its measurement half around t0 (1 ms bins, -150..+400 ms, 5 ms running mean, averaged over
                    transitions), normalised to its own DOWN level (-40..-10 ms) and UP level (+100..+300 ms); latency = first
                    time after -50 ms the rate reaches half of its rise (independent of the area's rate and unit count).
                    Per session: Spearman(AP, latency) across areas (> 0: posterior areas later, i.e. front-to-back), and the
                    share of area pairs >= 0.5 mm apart in which the anterior area rises first. Secondary: first-spike
                    latency of K measurement units per area (K = smallest measurement half; N_SUB subsets).
  response latency  wake trials of each stimulus type (click, flash, puff; never pooled). Per area, trial-averaged rate of its
                    pooled units in 1 ms bins (5 ms running mean); baseline -200..0 ms; latency = first time in 5..150 ms the rate
                    exceeds baseline mean + 3 SD for >= 5 ms (threshold latency) and first time it reaches half of the peak
                    rise (half-peak latency), for areas whose peak in 5..150 ms exceeds baseline + 5 SD.
                    Per session and stimulus: Spearman(AP, latency) across responding areas (< 0: posterior areas earlier).
Outputs (git-ignored) in outputs/cortical_gradient/: <session>_waves.parquet, <session>_wave_areas.parquet,
<session>_latency.parquet. Process name ctxflow_gradient:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 nice -n 19 ionice -c3 outputs/bin/ctxflow_gradient -B \\
        scripts/cortical_gradient.py --workers 8 > outputs/cortical_gradient/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                            # noqa: E402
from flowccg.upstates import off_periods                                 # noqa: E402
from theta_pairs import atlas_division                                   # noqa: E402

RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "cortical_gradient"
MIN_UNITS, GAP_MS, WIN_MS, N_SUB, MIN_TRANS = 4, 50, 300, 20, 20
STIMS = ["click", "flash", "puff"]


def one_session(f):
    t0_ = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        division = atlas_division()
        CEN = pd.read_csv(ROOT / "outputs" / "brain_maps" / "region_centroids.csv").set_index("region")
        z = np.load(f)
        probes, cids, reg = z["units_probe"].astype(str), z["units_cluster_id"].astype(int), z["units_region_base"].astype(str)
        ctx = np.array([division(r) == "Isocortex" and r in CEN.index for r in reg])
        areas = [a for a in sorted(set(reg[ctx])) if (reg[ctx] == a).sum() >= MIN_UNITS]
        if len(areas) < 2: return stem, "fewer than 2 cortical areas with enough units"
        idx = {a: np.flatnonzero(ctx & (reg == a)) for a in areas}
        allu = np.concatenate(list(idx.values()))
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes[allu])}
        train = {u: SP[probes[u]][int(cids[u])] for u in allu}
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        ti = D.trial_info(s, e)
        wave_rows, area_rows, lat_rows = [], [], []
        # ---- travelling waves -----------------------------------------------------------------------------------
        det, meas = {}, {}
        for a, u in idx.items():
            p = rng.permutation(u); det[a], meas[a] = p[: len(p) // 2], p[len(p) // 2:]
        K = min(len(v) for v in meas.values())
        det_train = np.sort(np.concatenate([train[u] for a in areas for u in det[a]]))
        for st in ("N", "R"):
            lo, hi = D.state_windows(ti, st)
            if lo.size == 0: continue
            ss, ee, _ = off_periods(det_train, lo, hi, GAP_MS / 1000)
            if ss.size < MIN_TRANS:
                wave_rows.append(dict(state=st, n_transitions=int(ss.size))); continue
            mid = (ss + ee) / 2
            wi = np.searchsorted(lo, ee, side="right") - 1
            okw = (ee - 0.15 >= lo[wi]) & (ee + 0.4 <= hi[wi])
            half_lat = np.full(len(areas), np.nan)
            for j, a in enumerate(areas):
                t_a = np.sort(np.concatenate([train[u] for u in meas[a]]))
                X = D.bin_trials([t_a], ee[okw] - 0.15, trial_s=0.55, dtype=np.int32)[0].astype(float)
                r = np.convolve(X.mean(0), np.ones(5) / 5, "same")
                down, up = r[110:140].mean(), r[250:450].mean()
                if up - down <= 0: continue
                k = np.flatnonzero(r[100:] >= down + 0.5 * (up - down))
                if k.size: half_lat[j] = k[0] + 100 - 150              # ms relative to t0
            lat = np.full((N_SUB, ss.size, len(areas)), np.nan)
            for k in range(N_SUB):
                for j, a in enumerate(areas):
                    sub = rng.choice(meas[a], K, replace=False)
                    t_a = np.sort(np.concatenate([train[u] for u in sub]))
                    pos = np.searchsorted(t_a, mid)
                    ok = pos < t_a.size
                    first = np.where(ok, t_a[np.minimum(pos, t_a.size - 1)], np.nan)
                    l_ = first - ee
                    lat[k, :, j] = np.where(l_ <= WIN_MS / 1000, l_, np.nan)
            L = np.nanmean(lat, axis=0) * 1000                           # ms, transitions x areas
            med = np.nanmedian(L, axis=0); ap = CEN.loc[areas, "ap"].to_numpy()
            pair_share = []
            for i, j in itertools.combinations(range(len(areas)), 2):
                if abs(ap[i] - ap[j]) < 0.5 or not (np.isfinite(half_lat[i]) and np.isfinite(half_lat[j])): continue
                ant, post = (i, j) if ap[i] < ap[j] else (j, i)
                pair_share.append(float(half_lat[ant] < half_lat[post]) + 0.5 * float(half_lat[ant] == half_lat[post]))
            okh = np.isfinite(half_lat)
            rho = stats.spearmanr(ap[okh], half_lat[okh])[0] if okh.sum() >= 3 else np.nan
            rho_fs = stats.spearmanr(ap, med)[0] if len(areas) >= 3 and np.isfinite(med).sum() >= 3 else np.nan
            wave_rows.append(dict(state=st, n_transitions=int(ss.size), n_used=int(okw.sum()), n_areas=len(areas), K=K, rho_ap_latency=rho,
                                  rho_ap_first_spike=rho_fs, ant_first_share=float(np.mean(pair_share)) if pair_share else np.nan, n_area_pairs=len(pair_share)))
            for j, a in enumerate(areas):
                area_rows.append(dict(state=st, area=a, ap=ap[j], half_rise_ms=half_lat[j], first_spike_ms=med[j]))
        # ---- stimulus response latencies (wake) --------------------------------------------------------------------
        for stim in STIMS:
            tr = np.sort(ti[(ti.state == "W") & (ti.stimulus == stim)].ephys_time.to_numpy(float))
            if tr.size < 5: continue
            lats = {}
            for a in areas:
                X = D.bin_trials([np.sort(np.concatenate([train[u] for u in idx[a]]))], tr - 0.2, trial_s=0.5, dtype=np.int32)[0].astype(float)
                r = np.convolve(X.mean(0), np.ones(5) / 5, "same") * 1000 / len(idx[a])   # Hz per unit, 1 ms bins from -200 ms
                base = r[:200]; m_, sd = base.mean(), base.std() + 1e-9
                post = r[205:350]
                if post.max() < m_ + 5 * sd: continue
                above = post > m_ + 3 * sd
                run = np.convolve(above.astype(int), np.ones(5, int), "valid") == 5
                if run.any():
                    hp = np.flatnonzero(post >= m_ + 0.5 * (post.max() - m_))
                    lats[a] = (5 + int(np.argmax(run)), 5 + int(hp[0]))
            for a, (l_, h_) in lats.items():
                lat_rows.append(dict(stimulus=stim, area=a, ap=float(CEN.loc[a, "ap"]), latency_ms=l_, half_peak_ms=h_, n_trials=int(tr.size)))
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(wave_rows).assign(session=stem, subject=s).to_parquet(OUT / f"{stem}_waves.parquet")
        pd.DataFrame(area_rows).assign(session=stem, subject=s).to_parquet(OUT / f"{stem}_wave_areas.parquet")
        pd.DataFrame(lat_rows).assign(session=stem, subject=s).to_parquet(OUT / f"{stem}_latency.parquet")
        return stem, f"ok ({len(areas)} areas; {time.time() - t0_:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only: files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}_waves.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {stem}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__" and "--window" not in sys.argv:
    main()


# ---- 0-200 ms directed weights between cortical areas, oriented anterior -> posterior (--window) -------------------------
def window_session(f):
    """Per session: mean fast weight (Jia et al.'s mean over 13 lags) between cortical area pairs >= 0.5 mm apart along AP,
    oriented anterior -> posterior (> 0: the anterior area fires first), on 0-200 ms wake trials of each stimulus type and on
    wake stimulus-free 200 ms stretches (outputs/response_window/all/)."""
    stem = f.stem
    try:
        division = atlas_division()
        CEN = pd.read_csv(ROOT / "outputs" / "brain_maps" / "region_centroids.csv").set_index("region")
        z = np.load(f); reg = z["units_region_base"].astype(str); n = len(reg); ia, ib = np.triu_indices(n, 1)
        ctx = np.array([division(r) == "Isocortex" and r in CEN.index for r in reg])
        ap = np.array([CEN.loc[r, "ap"] if c else np.nan for r, c in zip(reg, ctx)])
        m = ctx[ia] & ctx[ib] & (np.abs(ap[ia] - ap[ib]) >= 0.5)
        if m.sum() < 20: return stem, None
        sgn = np.where(ap[ia] < ap[ib], 1.0, -1.0)
        rows = []
        conds = [(stim, np.flatnonzero((z["stim_state"] == "W") & (z["stim_stimulus"] == stim)), "stim") for stim in STIMS]
        conds.append(("spontaneous", np.flatnonzero(z["free_state"] == "W"), "free"))
        for name, b, src in conds:
            if b.size == 0: continue
            d, spk, ntr = z[f"{src}_d25"], z[f"{src}_spk"], z[f"{src}_ntr"]
            fr = spk[b].sum(0) / (ntr[b].sum() * 0.2)
            with np.errstate(divide="ignore", invalid="ignore"):
                w = d[b][:, m].sum(0, dtype=np.float64) / ntr[b].sum() / np.sqrt(fr[ia[m]] * fr[ib[m]]) / 13
            ok = np.isfinite(w) & (fr[ia[m]] >= 0.5) & (fr[ib[m]] >= 0.5)
            if ok.sum() >= 20:
                rows.append(dict(condition=name, anterior_first=float(np.mean((w * sgn[m])[ok])), n_pairs=int(ok.sum()), trials=int(ntr[b].sum())))
        return stem, pd.DataFrame(rows).assign(session=stem, subject=stem.split("_")[0]) if rows else None
    except Exception as ex:
        return stem, f"error: {ex!r}"


if __name__ == "__main__" and "--window" in sys.argv:
    files = sorted(f for f in (ROOT / "outputs" / "response_window" / "all").glob("*.npz") if not f.name.endswith(".tmp.npz"))
    parts = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for fu in as_completed([ex.submit(window_session, f) for f in files]):
            stem, r = fu.result()
            if isinstance(r, pd.DataFrame): parts.append(r)
            elif isinstance(r, str): print(stem, r, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(OUT / "window_ap_weights.parquet"); print("window weights:", len(parts), "sessions", flush=True)
