"""Fast directed weights in a stimulus response window (0-200 ms after onset), all unit pairs, three sessions per stimulus.

Same estimator as scripts/all_pairs.py (Jia et al. 2022: 1 ms bins, PSTH-jitter with 25 ms windows,
stored terms = sum CCG(+1..+13 ms) - sum CCG(-13..-1 ms), each lag normalised by (T - |lag|); the weight divides them by
sqrt(fr_i fr_j), fr in Hz, and by 13, Jia et al.'s mean over the lags), with T = 200 ms trials:
  stim  wake trials of the stimulus (--stim flash | puff), 0-200 ms after onset; PSTH-jitter from all of them; one block =
        BLK consecutive trials; puff spikes in 195-200 ms set to zero, as in all_pairs.py;
  free  200 ms pseudo-trials cut from the wake stimulus-free windows (as in all_pairs.py), drawn at random to the same
        number as the stimulus trials; PSTH-jitter from the drawn pseudo-trials; one block = BLK pseudo-trials.
Units: the curated single units of outputs/all_pairs/<session>.npz. Sessions: the three animals with the most units of the
stimulus's sensory system x wake trials of the stimulus (>= 100 trials): flash, visual cortex, LGd, LGv, LP, superficial SC;
puff, SSp, VPM, VPL, PO. Writes outputs/response_window/<session>_<stimulus>.npz (git-ignored).
--all: every session of outputs/all_pairs/, every stimulus type x state (W, N, R, Arousal from N, Arousal from R, IS, D)
with >= MIN_TR trials (never pooled across stimulus types; click / puff / fast_isi_click spikes in 195-200 ms zeroed);
every stimulus-free window of each state (W, N, R, IS, D; flowccg.data.state_windows, as in all_pairs.py) cut into 200 ms
pseudo-trials, PSTH-jitter from all pseudo-trials of the state, one block = one window; states with < MIN_FREE_S of such
windows are left out. Writes outputs/response_window/all/<session>.npz with the all_pairs.py layout: stim_d25, stim_spk,
stim_ntr, stim_state, stim_stimulus, free_d25, free_spk, free_ntr, free_state. Process name ctxflow_respwin:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=8 nice -n 19 ionice -c3 outputs/bin/ctxflow_respwin -B scripts/response_window_pairs.py --stim puff
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_respwin -B scripts/response_window_pairs.py --all --workers 8
"""
import argparse, json, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import all_pairs as AP                                                    # noqa: E402
from flowccg import data as D                                            # noqa: E402
from flowccg.jitter_ccg import nfft_for                                  # noqa: E402

SESSIONS = {"flash": ["ANPIX44-Bert_discoflow-day1", "ANPIX38-Marcus_discoflow-day1", "ANPIX48-Theo_discoflow-day1"],
            "puff": ["ANPIX37-Humphrey_discoflow-day1", "ANPIX45-Ernie_discoflow-day2", "ANPIX33-Arvid_discoflow-day2"]}
WIN_S, STATE = 0.2, "W"
ALL_STIM_STATES = ["W", "N", "R", "Arousal from N", "Arousal from R", "IS", "D"]
ALL_FREE_STATES = ["W", "N", "R", "IS", "D"]
MIN_FREE_S = 120.0
OUT = ROOT / "outputs" / "response_window"

# all_pairs' block computation with 200 ms trials, fast timescale only
AP.T = int(round(WIN_S * 1000)); AP.LS = {25: 13}
AP.NFFT = nfft_for(AP.T); AP.NF = AP.NFFT // 2 + 1
AP.CF = np.full(AP.NF, 2.0 / AP.NFFT); AP.CF[0] = AP.CF[-1] = 1.0 / AP.NFFT
AP.KER = {L: AP._kernel(W) for L, W in AP.LS.items()}


def blocks(trains, starts, iu, mask=False):
    X = D.bin_trials(trains, starts, trial_s=WIN_S, dtype=np.uint8)
    if mask and AP.T > AP.MASK_MS[0]:
        X[:, :, AP.MASK_MS[0]:min(AP.MASK_MS[1], AP.T)] = 0
    psth = X.mean(axis=1, dtype=np.float64)
    d, spk, ntr = [], [], []
    for k0 in range(0, starts.size, AP.BLK):
        Xb = X[:, k0:k0 + AP.BLK].astype(np.float32)
        o, s = AP.block_terms(Xb, psth, iu)
        d.append(o[25]); spk.append(s); ntr.append(Xb.shape[1])
    return np.array(d), np.array(spk), np.array(ntr)


def one_session_all(f):
    t0 = time.time(); sess = f.stem; s, e = sess.split("_")
    try:
        z = np.load(f)
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [SP[p][int(c)] for p, c in zip(probes, cids)]
        iu = np.triu_indices(len(trains), 1)
        ti = D.trial_info(s, e).sort_values("ephys_time")
        tis = ti[ti.state.isin(ALL_STIM_STATES)]
        n_cond = tis.groupby(["state", "stimulus"]).size()
        conds = [(st, stim) for (st, stim), k in n_cond.items() if k >= AP.MIN_TR]
        acc = {k: [] for k in ("d25", "spk", "ntr", "state", "stimulus")}
        for st, stim in conds:
            tr = tis[(tis.state == st) & (tis.stimulus == stim)].ephys_time.to_numpy(float)
            d, spk, ntr = blocks(trains, tr, iu, mask=stim in AP.MASK_STIMS)
            acc["d25"] += list(d); acc["spk"] += list(spk); acc["ntr"] += list(ntr)
            acc["state"] += [st] * len(ntr); acc["stimulus"] += [stim] * len(ntr)
        res = {k: z[k] for k in z.files if k.startswith("units_")}
        res.update({f"stim_{k}": np.array(v) for k, v in acc.items()})
        facc = {k: [] for k in ("d25", "spk", "ntr", "state")}
        for st in ALL_FREE_STATES:
            lo, hi = D.state_windows(ti, st)
            wins = [w for w in (D.pseudo_trials([l], [h], trial_s=WIN_S) for l, h in zip(lo, hi)) if w.size]
            if sum(w.size for w in wins) * WIN_S < MIN_FREE_S:
                continue
            Xall = D.bin_trials(trains, np.concatenate(wins), trial_s=WIN_S, dtype=np.uint8)
            psth = Xall.mean(axis=1, dtype=np.float64)
            k0 = 0
            for w in wins:
                Xb = Xall[:, k0:k0 + w.size].astype(np.float32); k0 += w.size
                o, s_ = AP.block_terms(Xb, psth, iu)
                facc["d25"].append(o[25]); facc["spk"].append(s_); facc["ntr"].append(w.size); facc["state"].append(st)
            del Xall
        res.update({f"free_{k}": np.array(v) for k, v in facc.items()})
        res["meta"] = np.array(json.dumps(dict(session=sess, win_s=WIN_S, L=25, W=13, blk=AP.BLK, min_tr=AP.MIN_TR, free="all windows",
                                               mask_stims=sorted(AP.MASK_STIMS), conditions=[f"{a} | {b}" for a, b in conds])))
        (OUT / "all").mkdir(parents=True, exist_ok=True)
        tmp = OUT / "all" / f"{sess}.tmp.npz"; np.savez(tmp, **res); tmp.replace(OUT / "all" / f"{sess}.npz")
        return sess, f"ok ({len(trains)} units, {len(conds)} conditions, {len(acc['ntr'])} stimulus blocks, {len(facc['ntr'])} free blocks, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return sess, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def done_all(f):
    g = OUT / "all" / f"{f.stem}.npz"
    return g.exists() and json.loads(str(np.load(g)["meta"])).get("free") == "all windows"


def main_all(workers):
    files = sorted((f for f in (ROOT / "outputs" / "all_pairs").glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    files = [f for f in files if not done_all(f)]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session_all, f) for f in files]), 1):
            sess, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {sess}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stim", default="flash", choices=sorted(SESSIONS)); ap.add_argument("--sessions", nargs="*")
    ap.add_argument("--all", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); STIM = a.stim
    if a.all:
        return main_all(a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    for sess in a.sessions or SESSIONS[STIM]:
        t0 = time.time(); s, e = sess.split("_")
        z = np.load(ROOT / "outputs" / "all_pairs" / f"{sess}.npz")
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [SP[p][int(c)] for p, c in zip(probes, cids)]
        ti = D.trial_info(s, e)
        tr = np.sort(ti[(ti.state == STATE) & (ti.stimulus == STIM)].ephys_time.to_numpy(float))
        pool = D.pseudo_trials(*D.state_windows(ti, STATE), trial_s=WIN_S)
        rng = np.random.default_rng(zlib.crc32(sess.encode()))
        free = np.sort(rng.choice(pool, size=tr.size, replace=False))
        iu = np.triu_indices(len(trains), 1)
        sd, ss, sn = blocks(trains, tr, iu, mask=STIM in AP.MASK_STIMS)
        fd, fs, fn = blocks(trains, free, iu)
        res = {k: z[k] for k in z.files if k.startswith("units_")}
        res.update(stim_d25=sd, stim_spk=ss, stim_ntr=sn, free_d25=fd, free_spk=fs, free_ntr=fn,
                   meta=np.array(json.dumps(dict(session=sess, win_s=WIN_S, stimulus=STIM, state=STATE, L=25, W=13, blk=AP.BLK,
                                                 n_trials=int(tr.size), n_pool=int(pool.size)))))
        np.savez(OUT / f"{sess}_{STIM}.npz", **res)
        print(f"{sess}: {len(trains)} units, {tr.size} {STIM} trials, {free.size} of {pool.size} spontaneous 200 ms stretches, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
