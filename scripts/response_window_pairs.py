"""Fast directed weights in a stimulus response window (0-200 ms after onset), all unit pairs, three sessions per stimulus.

Same estimator as scripts/all_pairs.py (Jia et al. 2022: 1 ms bins, PSTH-jitter with 25 ms windows,
weight = sum CCG(+1..+13 ms) - sum CCG(-13..-1 ms), each lag normalised by (T - |lag|); divide by sqrt(fr_i fr_j), fr in Hz,
when forming weights), with T = 200 ms trials:
  stim  wake trials of the stimulus (--stim flash | puff), 0-200 ms after onset; PSTH-jitter from all of them; one block =
        BLK consecutive trials; puff spikes in 195-200 ms set to zero, as in all_pairs.py;
  free  200 ms pseudo-trials cut from the wake stimulus-free windows (as in all_pairs.py), drawn at random to the same
        number as the stimulus trials; PSTH-jitter from the drawn pseudo-trials; one block = BLK pseudo-trials.
Units: the curated single units of outputs/all_pairs/<session>.npz. Sessions: the three animals with the most units of the
stimulus's sensory system x wake trials of the stimulus (>= 100 trials): flash, visual cortex, LGd, LGv, LP, superficial SC;
puff, SSp, VPM, VPL, PO. Writes outputs/response_window/<session>_<stimulus>.npz (git-ignored). Process name ctxflow_respwin:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=8 nice -n 19 ionice -c3 outputs/bin/ctxflow_respwin -B scripts/response_window_pairs.py --stim puff
"""
import argparse, json, sys, time, zlib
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stim", default="flash", choices=sorted(SESSIONS)); ap.add_argument("--sessions", nargs="*")
    a = ap.parse_args(); STIM = a.stim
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
