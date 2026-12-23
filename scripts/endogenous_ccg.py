"""Who leads an endogenous event: Jia et al.'s jitter-corrected CCG on trials aligned to the events, not to stimuli.

The events are those of `scripts/detect_endogenous_events.py`. For every population and fold, the TARGETS are the held-out
half of that population (they took no part in choosing the events) and the DRIVERS are every unit of the session outside
the population. Each event becomes a trial: [-T_MS/2, +T_MS/2) around it, exactly as a stimulus onset is a trial in
`scripts/cohort_stim_pair_ccg.py`. Trials may not overlap, so events closer than T_MS are thinned, strongest first.

Per state the CCG is PSTH-jitter corrected (the jitter predictor is built from that condition's own event-locked PSTH) and
normalised as in the paper, at jitter windows L = 25, 50, 100 and 200 ms; the directed weight (mean over lags 1..W minus
-W..-1) is positive when the DRIVER fires first. The PSTH-jitter removes the shared event-locked rise at scales coarser than L,
so at 25 ms only fine within-event timing survives; at 200 ms a rise that takes ~100 ms is not removed, so the slow weight
partly restates who ramps up earlier.

The same is computed on the matched CONTROL moments of the event table (random moments of the same epochs), so that the
event-specific part (event minus control) can be told from the ordinary spontaneous lead-lag. Conditions: W and R. Wake has
five to ten times as many events as REM, so it is capped at W_CAP trials per population-fold (the strongest events, a random
draw of controls); in W also a subset as large as REM's, for state comparisons at equal trial numbers. Drivers must fire
>= MIN_HZ in W and in R. One task per population and fold, so a large session is spread over the workers.

With CTXFLOW_ENDOCCG_WIN=long the trials are [-500, +500) ms (events thinned to 1 s apart) and a 500 ms jitter is added
(weight over lags 1..250 ms), for drives slower than the default window can hold; written to outputs/endogenous_ccg_long/.
With CTXFLOW_ENDOCCG_SPLIT=persist the events of each population, fold and state are instead ranked by the persistence
the detector stored for them (held-out pattern cosine minus its shifted floor, averaged over PERSIST_LAGS) and split at the
median; each half is a condition of its own (wake halves capped at W_CAP / 2, drawn at random so each keeps its own heights),
and every row carries its subset's mean height and persistence so a difference in event size can be seen. Written to
outputs/endogenous_ccg_persist/.
Output (git-ignored): outputs/endogenous_ccg/<session>__<region>_<probe>_f<fold>.parquet, one row per driver x population x fold x condition x kind x
subset x L: the driver's directed weight averaged over the targets that fire >= MIN_HZ in those trials.
Process name ctxflow_endoccg:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_endoccg -B \\
        scripts/endogenous_ccg.py --workers 8 > outputs/endogenous_ccg/run.log 2>&1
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
EV = ROOT / "outputs" / "endogenous_events"
SPLIT = os.environ.get("CTXFLOW_ENDOCCG_SPLIT", "")   # "persist": events only, top vs bottom half by persistence
LONG = os.environ.get("CTXFLOW_ENDOCCG_WIN", "") == "long"   # +-500 ms trials and a 500 ms jitter as well
OUT = ROOT / "outputs" / ("endogenous_ccg_persist" if SPLIT == "persist" else "endogenous_ccg_long" if LONG else "endogenous_ccg")
PERSIST_LAGS = (20, 50, 100)     # persistence score: held-out cosine minus its shifted floor, averaged over these lags (ms)
T_MS, LS, KEEP_MS, CHUNK = 400, (25, 50, 100, 200), 100, 48
if LONG:
    T_MS, LS, KEEP_MS = 1000, (25, 50, 100, 200, 500), 300
WIN = {**WEIGHT_WIN, 500: 250}   # weight window = half the jitter window, as for the published ones
MIN_TR, MIN_HZ = 5, 0.5
W_CAP = 500                      # wake trials per population-fold and kind: the strongest events, a random draw of controls
CONDS = ("W", "R")


def thin(t, h, gap):
    """Greedy, strongest (largest h) first: keep times at least `gap` apart."""
    keep = []
    for i in np.argsort(-h, kind="stable"):
        if all(abs(t[i] - t[j]) >= gap for j in keep):
            keep.append(i)
    return np.sort(np.array(keep, int))


def ccg_weights(drv, tgt, starts):
    """Directed weights (n_drv, n_tgt) per L, and the firing rates, for trials starting at `starts` (sorted, disjoint)."""
    T = T_MS / 1000
    psd = np.zeros((len(drv), T_MS)); pst = np.zeros((len(tgt), T_MS))
    chunks = [starts[i:i + CHUNK] for i in range(0, len(starts), CHUNK)]
    for c in chunks:                                                  # pass 1: the event-locked PSTHs
        psd += D.bin_trials(drv, c, trial_s=T).sum(1); pst += D.bin_trials(tgt, c, trial_s=T).sum(1)
    psd /= len(starts); pst /= len(starts)
    acc = MultiCCGAccumulator(psd, pst, LS, KEEP_MS)
    for c in chunks:                                                  # pass 2: raw and jitter terms
        acc.add(D.bin_trials(drv, c, trial_s=T), D.bin_trials(tgt, c, trial_s=T))
    r = acc.result()
    return {L: directed_weight(r[L], r["lag"], WIN[L]) for L in LS}, r["fr_a"], r["fr_b"]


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
        if not all(c in EP for c in CONDS):
            return tag, f"missing conditions ({sorted(EP)})"
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train])
                   / max(float(np.sum(hi - lo)), 1e-9) for c, (lo, hi) in EP.items()}
        live = np.all([rate[c] >= MIN_HZ for c in CONDS], axis=0)
        rng = np.random.default_rng(zlib.crc32(tag.encode())); rows = []
        gap = T_MS / 1000
        pop = set(UT[(UT.region == rg) & (UT.probe == pr)].unit.astype(int))
        ut = UT[(UT.region == rg) & (UT.probe == pr) & (UT.fold == fold)]
        tgt = np.sort(ut[ut.role == "held"].unit.astype(int).to_numpy())
        drv = np.array([u for u in range(len(probes)) if u not in pop and live[u]], int)
        if len(drv) == 0 or len(tgt) == 0:
            return tag, "no drivers or no targets"
        ev = E[(E.region == rg) & (E.probe == pr) & (E.fold == fold)]
        sets, jobs = {}, []
        if SPLIT == "persist":
            for cond in CONDS:
                k = ev[(ev.cond == cond) & (ev.kind == "event")]
                if len(k) < 2 * MIN_TR:
                    continue
                t_all, h = k.t.to_numpy(), k.height.to_numpy()
                sc = np.mean([k[f"cos_{l}"].to_numpy() - k[f"cos_{l}_floor"].to_numpy() for l in PERSIST_LAGS], axis=0)
                keep = thin(t_all, h, gap); t, hh, ss = t_all[keep], h[keep], sc[keep]
                hi_ = ss >= np.median(ss)
                for name, m in (("persist_hi", hi_), ("persist_lo", ~hi_)):
                    idx = np.flatnonzero(m)
                    if cond == "W" and len(idx) > W_CAP // 2:
                        idx = np.sort(rng.choice(idx, W_CAP // 2, replace=False))
                    jobs.append((cond, "event", name, t[idx], float(hh[idx].mean()), float(ss[idx].mean())))
        for cond in (CONDS if SPLIT != "persist" else ()):
            for kind in ("event", "control"):
                k = ev[(ev.cond == cond) & (ev.kind == kind)]
                if not len(k):
                    continue
                t_all = k.t.to_numpy()
                h = k.height.to_numpy() if kind == "event" else rng.random(len(k))
                keep = thin(t_all, h, gap)
                t, hh = t_all[keep], h[keep]
                if cond == "W" and len(t) > W_CAP:                    # strongest events / a random draw of controls
                    o = np.sort(np.argsort(-hh, kind="stable")[:W_CAP]); t, hh = t[o], hh[o]
                sets[(cond, kind)] = (t, hh)
        if SPLIT != "persist":
            if ("R", "event") not in sets or ("W", "event") not in sets:
                return tag, "no events in one of the states"
            n_match = len(sets[("R", "event")][0])
            for (cond, kind), (t, hh) in sets.items():
                jobs.append((cond, kind, "all", t, float(hh.mean()), np.nan))
                if cond == "W" and len(t) > n_match:
                    o = np.argsort(-hh, kind="stable")[:n_match]
                    jobs.append((cond, kind, "matched", np.sort(t[o]), float(hh[o].mean()), np.nan))
        if not jobs:
            return tag, "no events to split"
        for cond, kind, subset, t, mh, ms in jobs:
            if len(t) < MIN_TR:
                continue
            W_, fr_d, fr_t = ccg_weights([train[u] for u in drv], [train[u] for u in tgt], np.sort(t - gap / 2))
            ok_t = fr_t >= MIN_HZ
            if ok_t.sum() == 0:
                continue
            for L, w in W_.items():
                wv = w[:, ok_t]; fin = np.isfinite(wv); cnt = fin.sum(1)
                wm = np.where(cnt > 0, np.where(fin, wv, 0.0).sum(1) / np.maximum(cnt, 1), np.nan)
                rows.append(pd.DataFrame(dict(
                    session=stem, subject=s, pop_region=rg, pop_probe=pr, fold=int(fold), cond=cond, kind=kind,
                    subset=subset, L=L, n_trials=len(t), n_targets=int(ok_t.sum()), mean_height=mh, mean_persist=ms, driver=drv,
                    driver_region=reg[drv], driver_division=div[drv], driver_probe=probes[drv], fr_driver=fr_d, w=wm)))
        if not rows:
            return tag, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.concat(rows, ignore_index=True)
        tmp = OUT / f".tmp_{tag}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{tag}.parquet")
        return tag, f"ok ({len(drv)} drivers x {len(tgt)} targets, {time.time() - t0:.0f}s)"
    except Exception:
        return tag, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for f in sorted(RUN.glob("*.npz")):
        uf = EV / f"{f.stem}_units.parquet"
        if not uf.exists():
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
