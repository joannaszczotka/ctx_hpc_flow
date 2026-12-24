"""Which units lead endogenous events, one unit at a time: a per-unit leader score from the event-aligned jitter-corrected CCG.

Events, targets and drivers are as in `scripts/endogenous_ccg.py`: for every population and fold the TARGETS are the held-out
half of that population (they took no part in choosing the events) and the DRIVERS are every unit of the session outside the
population that fires >= MIN_HZ in the state. Each event is a trial [-T_MS/2, +T_MS/2) (events thinned to T_MS apart,
strongest first); the matched CONTROL moments of the event table are trials in the same way.

For each driver the CCG with every target is accumulated (1 ms bins, PSTH-jitter predictor built from the condition's own
trial-locked PSTH, L = 50 and 200 ms). Summed over the targets that fire >= MIN_HZ in those trials:
  excess   (raw - jitter) coincidences at lags 1..W (driver first) minus those at lags -W..-1 (driver second), W = L / 2
  z        excess / sqrt(raw coincidences in both windows): positive when the driver leads the population
  w        the paper's normalised directed weight averaged over the same targets, for comparison with endogenous_ccg
A driver is a leader in a condition when z > Z_LEAD. Event and control trials are equal in number within each condition and
subset, so the fraction of leaders at events can be set against that at control moments: a region is ENRICHED for leaders
when that fraction is higher at events. Conditions W, Nup and R; wake and NREM are capped at CAP trials (strongest events,
a random draw of controls), and also given a subset as large as REM's, for comparisons between states at equal trial numbers.
With CTXFLOW_LEADER_SPLIT=persist only the more persistent half of each state's events is used (ranked, after thinning, by the
persistence the detector stored: held-out pattern cosine minus its shifted floor, averaged over PERSIST_LAGS), against the same
number of control moments; written to outputs/leader_ccg_persist/. Every row carries its trial set's mean height and persistence.
Output (git-ignored): outputs/leader_ccg/<session>__<region>_<probe>_f<fold>.parquet, one row per driver x population x fold x
condition x kind x subset x L.
Process name ctxflow_leaderccg:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_leaderccg -B \\
        scripts/leader_enrichment_ccg.py --workers 8 > outputs/leader_ccg/run.log 2>&1
"""
import argparse, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg.jitter_ccg import MultiCCGAccumulator, directed_weight, WEIGHT_WIN   # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
SPLIT = os.environ.get("CTXFLOW_LEADER_SPLIT", "")   # "persist": the more persistent half of each state's events
EV = ROOT / "outputs" / "endogenous_events"
OUT = ROOT / "outputs" / ("leader_ccg_persist" if SPLIT == "persist" else "leader_ccg")
PERSIST_LAGS = (20, 50, 100)
T_MS, LS, KEEP_MS, CHUNK = 400, (50, 200), 100, 48
MIN_TR, MIN_HZ, CAP, Z_LEAD = 5, 0.5, 500, 1.645
CONDS = ("W", "Nup", "R")


def thin(t, h, gap):
    """Greedy, strongest (largest h) first: keep times at least `gap` apart."""
    keep = []
    for i in np.argsort(-h, kind="stable"):
        if all(abs(t[i] - t[j]) >= gap for j in keep):
            keep.append(i)
    return np.sort(np.array(keep, int))


def leader_scores(drv, tgt, starts):
    """Per driver and L: excess, z and mean directed weight over the targets firing >= MIN_HZ; None if no such target."""
    T = T_MS / 1000
    psd = np.zeros((len(drv), T_MS)); pst = np.zeros((len(tgt), T_MS))
    chunks = [starts[i:i + CHUNK] for i in range(0, len(starts), CHUNK)]
    for c in chunks:                                                  # pass 1: the trial-locked PSTHs
        psd += D.bin_trials(drv, c, trial_s=T).sum(1); pst += D.bin_trials(tgt, c, trial_s=T).sum(1)
    psd /= len(starts); pst /= len(starts)
    acc = MultiCCGAccumulator(psd, pst, LS, KEEP_MS)
    for c in chunks:                                                  # pass 2: raw and jitter terms
        acc.add(D.bin_trials(drv, c, trial_s=T), D.bin_trials(tgt, c, trial_s=T))
    r = acc.result(); ok = r["fr_b"] >= MIN_HZ
    if not ok.any():
        return None
    lag, raw, out = acc.lag, acc.raw[:, ok, :], {}
    for L in LS:
        W = WEIGHT_WIN[L]; pos = (lag >= 1) & (lag <= W); neg = (lag <= -1) & (lag >= -W)
        jit = acc.jit[L][:, ok, :]
        rp, rn = raw[..., pos].sum((1, 2)), raw[..., neg].sum((1, 2))
        ex = (rp - jit[..., pos].sum((1, 2))) - (rn - jit[..., neg].sum((1, 2)))
        wv = directed_weight(r[L], lag, W)[:, ok]; fin = np.isfinite(wv); cnt = fin.sum(1)
        wm = np.where(cnt > 0, np.where(fin, wv, 0.0).sum(1) / np.maximum(cnt, 1), np.nan)
        out[L] = dict(excess=ex, z=ex / np.sqrt(np.maximum(rp + rn, 1.0)), coinc=rp + rn, w=wm)
    return out, r["fr_a"], int(ok.sum())


def one_task(f, rg, pr, fold):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_"); tag = f"{stem}__{rg}_{pr}_f{fold}"
    try:
        E, UT = pd.read_parquet(EV / f"{stem}.parquet"), pd.read_parquet(EV / f"{stem}_units.parquet")
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(SR / f"{stem}_units.parquet")
        div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train])
                   / max(float(np.sum(hi - lo)), 1e-9) for c, (lo, hi) in EP.items()}
        rng = np.random.default_rng(zlib.crc32(tag.encode())); rows = []; gap = T_MS / 1000
        pop = set(UT[(UT.region == rg) & (UT.probe == pr)].unit.astype(int))
        ut = UT[(UT.region == rg) & (UT.probe == pr) & (UT.fold == fold)]
        tgt = np.sort(ut[ut.role == "held"].unit.astype(int).to_numpy())
        ev = E[(E.region == rg) & (E.probe == pr) & (E.fold == fold)]
        sets = {}
        for cond in EP:
            pair = []
            for kind in ("event", "control"):
                k = ev[(ev.cond == cond) & (ev.kind == kind)]
                t_all = k.t.to_numpy()
                h = k.height.to_numpy() if kind == "event" else rng.random(len(k))
                keep = thin(t_all, h, gap) if len(k) else np.array([], int)
                ps = (np.mean([k[f"cos_{l}"].to_numpy() - k[f"cos_{l}_floor"].to_numpy() for l in PERSIST_LAGS], axis=0)[keep]
                      if len(k) else np.array([]))
                t, h_, hh = t_all[keep], h[keep], (k.height.to_numpy()[keep] if len(k) else np.array([]))
                if SPLIT == "persist" and kind == "event" and len(t):
                    m = ps >= np.nanmedian(ps); t, h_, hh, ps = t[m], h_[m], hh[m], ps[m]
                pair.append((t, h_, hh, ps))
            n = min(len(pair[0][0]), len(pair[1][0]), CAP)
            if n < MIN_TR:
                continue
            for kind, (t, h_, hh, ps) in zip(("event", "control"), pair):  # equal numbers: strongest events, random controls
                o = np.sort(np.argsort(-h_, kind="stable")[:n]); sets[(cond, kind)] = (t[o], h_[o], hh[o], ps[o])
        if ("R", "event") not in sets:
            return tag, "no REM events"
        n_r = len(sets[("R", "event")][0]); jobs = []
        for (cond, kind), (t, h_, hh, ps) in sets.items():
            jobs.append((cond, kind, "all", t, hh, ps))
            if cond != "R" and len(t) > n_r:
                o = np.sort(np.argsort(-h_, kind="stable")[:n_r]); jobs.append((cond, kind, "matched", t[o], hh[o], ps[o]))
        for cond, kind, subset, t, hh, ps in jobs:
            drv = np.array([u for u in range(len(probes)) if u not in pop and rate[cond][u] >= MIN_HZ], int)
            if len(drv) == 0 or len(tgt) == 0:
                continue
            res = leader_scores([train[u] for u in drv], [train[u] for u in tgt], np.sort(t - gap / 2))
            if res is None:
                continue
            sc, fr_d, n_tgt = res
            for L, d_ in sc.items():
                rows.append(pd.DataFrame(dict(
                    session=stem, subject=s, pop_region=rg, pop_probe=pr, fold=int(fold), cond=cond, kind=kind, subset=subset,
                    L=L, n_trials=len(t), n_targets=n_tgt, mean_height=float(np.mean(hh)), mean_persist=float(np.nanmean(ps)), driver=drv, driver_region=reg[drv], driver_division=div[drv],
                    driver_probe=probes[drv], fr_driver=fr_d, **d_)))
        if not rows:
            return tag, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.concat(rows, ignore_index=True)
        tmp = OUT / f".tmp_{tag}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{tag}.parquet")
        return tag, f"ok ({R.driver.nunique()} drivers x {len(tgt)} targets, {time.time() - t0:.0f}s)"
    except Exception:
        return tag, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for f in sorted(RUN.glob("*.npz")):
        uf = EV / f"{f.stem}_units.parquet"
        if not uf.exists() or a.only not in f.stem:
            continue
        for (rg, pr, fold), _ in pd.read_parquet(uf).groupby(["region", "probe", "fold"]):
            tag = f"{f.stem}__{rg}_{pr}_f{fold}"
            if a.force or not (OUT / f"{tag}.parquet").exists():
                tasks.append((f, rg, pr, int(fold)))
    print(f"{len(tasks)} population-folds -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        fut = {ex.submit(one_task, *t): t for t in tasks}
        for i, c in enumerate(as_completed(fut), 1):
            tag, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(tasks)}] {tag}: {msg}", flush=True)


if __name__ == "__main__":
    main()
