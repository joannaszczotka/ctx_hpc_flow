"""All unit pairs, brain-wide: Jia et al.'s directed weights per stimulus-free window and per block of stimulus trials.

Per session (standard cohort), every unit of every probe in the PSTH unit tables (all regions) whose sorting quality is
"good" (single units; the tables contain only these, checked again here), every unit pair within the session (across
and within probes; never across sessions). Two data sets:

  free   the stimulus-free 1 s pseudo-trials of each state (W, N, R), as in the population runs; one block = one window
         (the gap between two same-state stimuli); PSTH-jitter from all pseudo-trials of the state.
  stim   the 1 s after stimulus onset; condition = stimulus type x state (>= MIN_TR trials); PSTH-jitter from the
         condition's trials; click / puff / fast_isi_click spikes in [195, 220) ms set to zero; one block = BLK
         consecutive trials of a condition.

For every block and every pair (i < j, np.triu_indices order) the block's exact contribution to the directed weight,
    d_L = sum over the block's trials and lags of s(lag) (raw(lag) - jit_L(lag)) / (T - |lag|),
    s = +1 for lag 1..W, -1 for -W..-1; (L, W) = (25, 13) "fast" and (200, 100) "slow"; > 0 = unit i leads unit j,
is computed in the frequency domain as one matrix product per block (sum_t sum_f c_f conj(A_it K_f) A_jt with K the
transform of the lag kernel), so no correlogram is formed. The weight of any set S of blocks is
    sum_S d / n_S / sqrt(fr_i,S * fr_j,S),  fr in Hz from the stored per-block spike counts,
i.e. W times directed_weight(corrected(...)) of the pooled trials (checked against flowccg.population.block_ccgs); divide by
W (flowccg.jitter_ccg.WEIGHT_WIN[L]) for Jia et al.'s weight, a mean over the lags, as every analysis of these files does.

Outputs (git-ignored), outputs/all_pairs/<subject>_<experiment>.npz:
    units_*                      probe, cluster_id, group, region_base, histology, depth, quality per unit
    {free,stim}_d25, _d200       (n_blocks, n_pairs) float32
    {free,stim}_spk              (n_blocks, n_units) spikes per unit and block
    {free,stim}_ntr              (n_blocks,) trials per block
    free_state, stim_state, stim_stimulus   labels per block
plus manifest.csv. --supp: the same for arousal and intermediate states, written to outputs/all_pairs/arousal_is_d/ (the main
files are not touched): stimulus-free windows of IS and D, stimulus trials of "Arousal from N", "Arousal from R", IS and D
(condition = stimulus type x state, >= MIN_TR trials; never pooled across stimulus types). Run (process name ctxflow_allpairs), from the repo root:
    TQDM_DISABLE=1 NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=2 setsid nohup nice -n 19 ionice -c3 \\
        outputs/bin/ctxflow_allpairs -B scripts/all_pairs.py --workers 16 > outputs/all_pairs/run.log 2>&1 < /dev/null &
(OPENBLAS_NUM_THREADS caps each worker's BLAS pool; sessions use 2 threads, those above BIG_UNITS units BIG_THREADS.)
CTXFLOW_ALLPAIRS_SIDE=pos keeps only the positive lags of the kernel (unit j after unit i), into outputs/all_pairs_pos/; with the main
d_L it splits every weight into its two sides (before = after - d), so a directional asymmetry can be told apart as an excess after
(a peak) or a deficit before (a trough). CTXFLOW_ALLPAIRS_EVENTS=1: no stimulus-free windows; the persistent endogenous events (outputs/persistent_events/) take the stimuli's
place as condition "event" per state (onsets merged within 0.2 s across populations, inside stimulus-free stretches, >= 1 s apart),
1 s trials from the onset, into outputs/all_pairs_events/ (with CTXFLOW_ALLPAIRS_LS, e.g. 25,100,200, the jitter windows).
Other jitter windows: CTXFLOW_ALLPAIRS_LS=50 (comma-separated, from 25 / 50 / 100 / 200) computes only those, into
outputs/all_pairs_j50/ (keys {free,stim}_d50); the main files are not touched.
"""
import argparse, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                            # noqa: E402
from flowccg.jitter_ccg import nfft_for, _expect_with                    # noqa: E402

STATES = ["W", "N", "R"]
SUPP_FREE, SUPP_STIM = ["IS", "D"], ["Arousal from N", "Arousal from R", "IS", "D"]
_LS_ENV = os.environ.get("CTXFLOW_ALLPAIRS_LS", "")                    # e.g. "50": an extra jitter pass into its own folder
LS = {int(x): {25: 13, 50: 25, 100: 50, 200: 100}[int(x)] for x in _LS_ENV.split(",")} if _LS_ENV else {25: 13, 200: 100}
T, MIN_TR, BLK = 1000, 5, 4
BIG_UNITS, BIG_THREADS = 1000, 6                                         # sessions above BIG_UNITS units
MASK_STIMS = {"click", "puff", "fast_isi_click"}
MASK_MS = (195, 220)
_SIDE = os.environ.get("CTXFLOW_ALLPAIRS_SIDE", "")                    # "pos": positive lags only (the part after unit i)
_EVENTS = os.environ.get("CTXFLOW_ALLPAIRS_EVENTS", "") == "1"           # persistent endogenous events as a stimulus-style condition
EV_MERGE, EV_MIN_TR = 0.2, 5
OUT = ROOT / "outputs" / (("all_pairs_events" if _EVENTS else ("all_pairs" if not _LS_ENV else "all_pairs_j" + _LS_ENV.replace(",", "_")))
                          + (f"_{_SIDE}" if _SIDE else ""))
OUT_SUPP = OUT / "arousal_is_d"
CACHE, CACHE2 = ROOT / "outputs" / "cache", ROOT / "outputs" / "cache_extra"

NFFT = nfft_for(T)
NF = NFFT // 2 + 1
CF = np.full(NF, 2.0 / NFFT); CF[0] = CF[-1] = 1.0 / NFFT                 # rfft half-spectrum weights


def _kernel(W):
    k = np.zeros(NFFT)
    for lag in range(1, W + 1):
        k[lag] = 1.0 / (T - lag)                                         # positive lag: j after i
        if _SIDE != "pos":
            k[NFFT - lag] = -1.0 / (T - lag)
    return np.fft.rfft(k)


KER = {L: _kernel(W) for L, W in LS.items()}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def spikes_for(s, e, p, ids):
    for d in (CACHE, CACHE2):
        f = d / f"{s}_{e}_{p}_spikes.npz"
        if f.exists():
            z = np.load(f); have = set(int(c) for c in z["cluster_id"])
            if set(int(c) for c in ids) <= have:
                return {int(c): z[f"u{int(c)}"] for c in ids}
    sp = D.spike_times(s, e, p, ids)
    CACHE2.mkdir(parents=True, exist_ok=True)
    f = CACHE2 / f"{s}_{e}_{p}_spikes.npz"
    old = {}
    if f.exists():
        z = np.load(f); old = {int(c): z[f"u{int(c)}"] for c in z["cluster_id"]}
    old.update(sp)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, cluster_id=np.array(sorted(old)), **{f"u{c}": t for c, t in old.items()})
    os.replace(tmp, f)
    return sp


def unit_quality(s, e, p):
    """{cluster_id: curated quality label} from the probe's sorting."""
    import wisc_ecephys_tools as wet
    from ecephys.wne.sglx.utils import load_singleprobe_sorting
    s3 = wet.get_sglx_project("shared")
    sk = load_singleprobe_sorting(sglxSortingProject=s3, sglxSubject=wet.get_sglx_subject(s), experiment=e, probe=p,
                                  alias="full", sorting="sorting", postprocessing="postpro", wneAnatomyProject=s3,
                                  allow_no_sync_file=True)
    return dict(zip(sk.properties.cluster_id.astype(int), sk.properties.quality.astype(str)))


def block_terms(X, psth, iu):
    """X: (units, n_tr, T) one block; psth: (units, T) of the whole state / condition. -> {L: d (n_pairs,)}, spikes."""
    A = np.fft.rfft(X, NFFT, axis=-1)
    V = (A * CF).astype(np.complex64)
    out = {}
    raw = {}
    for L in LS:
        U = (A * KER[L]).astype(np.complex64)
        raw[L] = _re_inner(U, V)
    for L in LS:
        Jt = np.fft.rfft(_expect_with(X, psth, L), NFFT, axis=-1)
        jit = _re_inner((Jt * KER[L]).astype(np.complex64), (Jt * CF).astype(np.complex64))
        out[L] = (raw[L] - jit)[iu].astype(np.float32)
    return out, X.sum(axis=(1, 2))


def _re_inner(U, V):
    """Re sum_{t,f} conj(U_i) V_j for all (i, j): U, V (units, n_tr, NF) complex -> (units, units)."""
    n = U.shape[0]
    Ur = np.concatenate([U.real.reshape(n, -1), U.imag.reshape(n, -1)], axis=1)
    Vr = np.concatenate([V.real.reshape(n, -1), V.imag.reshape(n, -1)], axis=1)
    return Ur @ Vr.T


def event_onsets(s, e, ti):
    """Per state: persistent-event onsets of all populations (outputs/persistent_events/), onsets within EV_MERGE s merged (the earliest,
    the largest peak), kept when [onset, onset + T) lies inside the state's stimulus-free stretches, thinned to >= T apart (largest
    peak first) so that trials do not overlap."""
    f = ROOT / "outputs" / "persistent_events" / f"{s}_{e}.parquet"
    if not f.exists():
        return {}
    P = pd.read_parquet(f); P = P[P.kind == "event"]; out = {}
    for st in STATES:
        d = P[P.state == st].sort_values("onset"); lo, hi = D.state_windows(ti, st)
        if not len(d) or not len(lo):
            continue
        t, pk = [], []
        for x, p_ in zip(d.onset.to_numpy(), d.peak.to_numpy()):
            if t and x - t[-1] < EV_MERGE: pk[-1] = max(pk[-1], p_)
            else: t.append(x); pk.append(p_)
        t, pk = np.array(t), np.array(pk); w = np.searchsorted(lo, t, side="right") - 1
        ok = (w >= 0) & (t + T / 1000 <= hi[np.clip(w, 0, len(hi) - 1)]); t, pk = t[ok], pk[ok]
        keep, taken = [], []
        for i in np.argsort(-pk, kind="stable"):
            if not taken or np.min(np.abs(np.array(taken) - t[i])) >= T / 1000:
                keep.append(i); taken.append(t[i])
        if len(keep) >= EV_MIN_TR:
            out[st] = np.sort(t[keep])
    return out


def one_session(s, e, probes, supp=False):
    t0 = time.time()
    free_states, stim_states, out = (SUPP_FREE, SUPP_STIM, OUT_SUPP) if supp else (STATES, STATES, OUT)
    try:
        urows, trains, dropped = [], [], 0
        for p in probes:
            u = D.probe_units(s, e, p)
            q = unit_quality(s, e, p)
            keep = u.cluster_id.map(lambda c: q.get(int(c)) == "good")
            dropped += int((~keep).sum()); u = u[keep]
            sp = spikes_for(s, e, p, u.cluster_id.tolist())
            for r in u.itertuples():
                if int(r.cluster_id) in sp:
                    trains.append(sp[int(r.cluster_id)])
                    urows.append(dict(probe=p, cluster_id=int(r.cluster_id), group=r.group, region_base=str(r.region_base),
                                      histology=str(r.histology), depth=float(r.depth), quality="good"))
        n_u = len(trains)
        if n_u < 2:
            return s, e, "fewer than 2 units", None
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=BIG_THREADS if n_u > BIG_UNITS else 2, user_api="blas")   # big sessions get more BLAS threads
        iu = np.triu_indices(n_u, 1)
        ti = D.trial_info(s, e)
        res = {f"units_{k}": np.array([r[k] for r in urows]) for k in urows[0]}
        # ---- stimulus-free windows -------------------------------------------------------------------------
        acc = {**{f"d{L}": [] for L in LS}, "spk": [], "ntr": [], "state": []}
        for st in ([] if _EVENTS else free_states):
            lo, hi = D.state_windows(ti, st)
            blocks = [D.pseudo_trials([l], [h]) for l, h in zip(lo, hi)]
            blocks = [b for b in blocks if b.size]
            if sum(b.size for b in blocks) < 120:
                continue
            Xall = D.bin_trials(trains, np.concatenate(blocks), dtype=np.uint8)
            psth = Xall.mean(axis=1, dtype=np.float64)
            k0 = 0
            for b in blocks:
                X = Xall[:, k0:k0 + b.size].astype(np.float32); k0 += b.size
                d, spk = block_terms(X, psth, iu)
                [acc[f"d{L}"].append(d[L]) for L in LS]; acc["spk"].append(spk)
                acc["ntr"].append(b.size); acc["state"].append(st)
            del Xall
        for k, v in acc.items():
            res[f"free_{k}"] = np.array(v) if len(v) else (np.zeros((0, len(iu[0])), np.float32) if k.startswith("d") else np.zeros(0))
        # ---- stimulus trials ----------------------------------------------------------------------------------
        tis = ti[ti.state.isin(stim_states)].sort_values("ephys_time").reset_index(drop=True)
        n_cond = tis.groupby(["state", "stimulus"]).size()
        conds = [(st, stim) for (st, stim), n in n_cond.items() if n >= MIN_TR]
        if _EVENTS:                                                         # the events take the stimuli's place
            EVT = event_onsets(s, e, ti); conds = [(st, "event") for st in EVT]
            tis = pd.DataFrame(dict(state=[st for st in EVT for _ in EVT[st]], stimulus="event", ephys_time=np.concatenate(list(EVT.values())) if EVT else []))
            if not conds:
                return s, e, "no state with enough events", None
        acc = {**{f"d{L}": [] for L in LS}, "spk": [], "ntr": [], "state": [], "stimulus": []}
        for st, stim in conds:
            tr = tis[(tis.state == st) & (tis.stimulus == stim)].ephys_time.to_numpy(float)
            X = D.bin_trials(trains, tr, dtype=np.uint8)
            if stim in MASK_STIMS:
                X[:, :, MASK_MS[0]:MASK_MS[1]] = 0
            psth = X.mean(axis=1, dtype=np.float64)
            for k0 in range(0, tr.size, BLK):
                Xb = X[:, k0:k0 + BLK].astype(np.float32)
                d, spk = block_terms(Xb, psth, iu)
                [acc[f"d{L}"].append(d[L]) for L in LS]; acc["spk"].append(spk)
                acc["ntr"].append(Xb.shape[1]); acc["state"].append(st); acc["stimulus"].append(stim)
            del X
        for k, v in acc.items():
            res[f"stim_{k}"] = np.array(v)
        res["meta"] = np.array(json.dumps({"subject": s, "experiment": e, "probes": probes, "n_units": n_u, "Ls": LS,
                                           "blk": BLK, "min_tr": MIN_TR, "mask_stims": sorted(MASK_STIMS), "mask_ms": MASK_MS}))
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / f"{s}_{e}.tmp.npz"
        np.savez(tmp, **res)
        os.replace(tmp, out / f"{s}_{e}.npz")
        nb_f, nb_s = len(res["free_ntr"]), len(res["stim_ntr"])
        return s, e, f"ok ({n_u} units, {dropped} not 'good' dropped, {len(iu[0]):,} pairs, {nb_f} windows, {nb_s} stimulus blocks, {time.time() - t0:.0f} s)", \
            dict(subject=s, experiment=e, n_units=n_u, n_dropped=dropped, n_pairs=len(iu[0]), free_blocks=nb_f, stim_blocks=nb_s,
                 seconds=round(time.time() - t0))
    except Exception as ex:
        return s, e, f"error: {ex!r} {traceback.format_exc(limit=3)}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--supp", action="store_true", help="arousal / IS / D pass into outputs/all_pairs/arousal_is_d/")
    a = ap.parse_args()
    out = OUT_SUPP if a.supp else OUT
    os.environ["DISCO_COHORT"] = "standard"
    sys.path.insert(0, str(ROOT.parent / "manuscript" / "Disconnection" / "code"))
    import cohort
    sess = {}
    for f in sorted(D.PSTH_DIR.glob("*_perCL_avg.parquet")):
        sep = f.name.replace("_perCL_avg.parquet", "")
        if cohort.in_cohort(sep):
            s, e, p = sep.split("_")
            sess.setdefault((s, e), []).append(p)
    jobs = sorted(((s, e, ps) for (s, e), ps in sess.items()), key=lambda j: -len(j[2]))   # most probes first
    if a.only:
        jobs = [j for j in jobs if f"{j[0]}_{j[1]}" in a.only]
    done = {f.stem for f in out.glob("*.npz") if not f.name.endswith(".tmp.npz")}
    jobs = [j for j in jobs if f"{j[0]}_{j[1]}" not in done]                  # resumable
    log(f"{len(jobs)} sessions to do ({len(done)} already done)")
    M = []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_session, *j, a.supp) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            s, e, status, mrow = fu.result()
            if mrow: M.append(mrow)
            log(f"[{k}/{len(jobs)}] {s} {e}: {status[:220]}")
    out.mkdir(parents=True, exist_ok=True)
    f = out / ("manifest.csv" if not a.only else "manifest_partial.csv")
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(M)], ignore_index=True).drop_duplicates(["subject", "experiment"], keep="last").to_csv(f, index=False)
    log("done")


if __name__ == "__main__":
    main()
