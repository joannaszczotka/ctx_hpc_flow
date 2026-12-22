"""Display data for the wake / REM raster of Figure 11: one clean cortical population, both states, with its events and stimuli.

The cell is chosen, not representative, so the choice is made explicit and reproducible here rather than in the notebook. It must
be a region x probe group of cortical units on a probe that scripts/dropout_qc.py never flags, large enough and active enough for
the co-activation signal to be meaningful, and with both states recorded. SESSION, PROBE and REGION below name the one used.
A continuous stretch of each state is taken that spans several stimulus-free windows, so the stimuli between them are inside it;
spikes are binned at BIN_MS and smoothed as in scripts/spont_cosine.py, and the events are that script's peak ensembles, with the
threshold taken from the WHOLE state rather than from the displayed stretch (on 40 s the 99.9th percentile would rest on 4 bins).
Also written: the fraction of 100 ms windows in which the whole population is silent, in each state, so the figure can state that
the example carries no dropouts.
Output (git-ignored): outputs/raster_example/<session>_<probe>_<region>.npz
Run: NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_raster -B scripts/raster_example.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t                                        # noqa: E402
from spont_cosine import smooth, find_peaks, MAXBINS                      # noqa: E402

# One entry per example. The first is a cell with an ordinary stimulus response; the second has the strongest wake evoked
# co-activation of any clean cell in the cohort (1.71 for click, 1.69 for puff, against 0.10 and 0.47 in REM), so the
# stimulus-driven ensemble is visible in the raster itself rather than only in the triggered average.
EXAMPLES = [("ANPIX54-Robin_discoflow-day1", "imec0", "MOp"),
            ("ANPIX33-Arvid_discoflow-day2", "imec3", "RSP")]
RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster"
OUT = ROOT / "outputs" / "raster_example"
BIN_MS, SMOOTH_MS, SEP_MS, WANT_S, NULL_PCT, MIN_HZ = 10, 20, 300, 40.0, 99.9, 1.0
EVOKED_MS, ZOOM_MS = 300, (-100, 300)   # an event within EVOKED_MS of a stimulus onset is counted as stimulus-locked
STATES = ("W", "R")


def one(SESSION, PROBE, REGION):
    s, e = SESSION.split("_")
    import all_pairs as AP
    z = np.load(RUN / f"{SESSION}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
    U_ = pd.read_parquet(SR / f"{SESSION}_units.parquet"); div, reg = U_.division.to_numpy(), U_.region.to_numpy()
    SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
    train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
    EP = {c: v for c, v in state_epochs(s, e, SESSION, train, div).items() if c in STATES}
    dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
    rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
            for c, (lo, hi) in EP.items()}
    uu = np.flatnonzero(np.all([rate[c] >= MIN_HZ for c in EP], axis=0) & (reg == REGION) & (probes == PROBE))
    tr_u = [train[u] for u in uu]
    tg = np.concatenate(tr_u); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tr_u)])
    o = np.argsort(tg, kind="stable"); tg, ug = tg[o], ug[o]
    ti = D.trial_info(s, e); bs, sg = BIN_MS / 1000, SMOOTH_MS / BIN_MS
    sep, guard = int(SEP_MS / BIN_MS), int(400 / BIN_MS)
    out = dict(session=SESSION, probe=PROBE, region=REGION, units=len(uu), bin_ms=BIN_MS)
    for cond in STATES:
        lo, hi = EP[cond]
        Xa, eida, _ = binned_t(tg, ug, len(uu), lo, hi, bs, MAXBINS)         # the whole state, for the threshold
        Ra = smooth(Xa, sg); Da = Ra - Ra.mean(1, keepdims=True); mra = max(Ra.mean(1).mean(), 1e-12)
        rng = np.random.default_rng(7)
        Dn = np.stack([np.roll(Da[i], int(rng.integers(Da.shape[1]))) for i in range(len(uu))])
        thr = float(np.percentile(Dn.mean(0) / mra, NULL_PCT))
        blk = Xa[:, :Xa.shape[1] // 10 * 10].reshape(len(uu), -1, 10).sum(2).sum(0)
        out[f"{cond}_silent_frac"] = float(np.mean(blk < 0.5)); out[f"{cond}_silent_n"] = int((blk < 0.5).sum())
        out[f"{cond}_windows"] = int(len(blk)); out[f"{cond}_hz"] = float(Xa.sum() / max(Xa.shape[1] * bs * len(uu), 1e-9))
        ordr = np.argsort(lo); lo_, hi_ = lo[ordr], hi[ordr]                 # a span covering several windows, stimuli included
        best = None
        for i in range(len(lo_)):
            j = i
            while j + 1 < len(lo_) and lo_[j + 1] - hi_[j] < 8.0 and hi_[j + 1] - lo_[i] < WANT_S * 1.6: j += 1
            if best is None or hi_[j] - lo_[i] > best[0]: best = (hi_[j] - lo_[i], lo_[i], hi_[j])
        t0 = best[1]; t1 = min(best[2], t0 + WANT_S); nb = int((t1 - t0) / bs)
        X = np.zeros((len(uu), nb))
        for j, u in enumerate(uu):
            t = train[u]; a, b = np.searchsorted(t, [t0, t1])
            if b > a:
                bi = ((t[a:b] - t0) / bs).astype(int); bi = bi[(bi >= 0) & (bi < nb)]
                np.add.at(X[j], bi, 1.0)
        R = smooth(X, sg); co = (R - R.mean(1, keepdims=True)).mean(0) / mra
        cand = find_peaks(np.where(co > 0, co, -np.inf), np.zeros(nb, np.int32), sep, guard)
        st = ti[(ti.ephys_time >= t0) & (ti.ephys_time < t1)]
        pk = cand[co[cand] >= thr]
        stim_s = st.ephys_time.to_numpy() - t0
        # split the events: did a stimulus precede this one, or did it arise on its own?
        ev_mask = np.zeros(len(pk), bool)
        for k, q in enumerate(pk):
            dt = (q * bs) - stim_s
            ev_mask[k] = bool(np.any((dt >= 0) & (dt <= EVOKED_MS / 1000)))
        out[f"{cond}_X"] = R.astype(np.float32); out[f"{cond}_co"] = co.astype(np.float32)
        out[f"{cond}_thr"] = thr; out[f"{cond}_pk"] = pk[~ev_mask]; out[f"{cond}_pk_evoked"] = pk[ev_mask]
        out[f"{cond}_stim"] = stim_s; out[f"{cond}_t0"] = float(t0); out[f"{cond}_nb"] = nb
        # zoomed tiles: the strongest spontaneous event, and the ensemble a stimulus produces, on the whole state
        a_, b_ = int(ZOOM_MS[0] / BIN_MS), int(ZOOM_MS[1] / BIN_MS)
        allpk = find_peaks(np.where(Da.mean(0) / mra > 0, Da.mean(0) / mra, -np.inf), eida, sep, guard)
        allco = Da.mean(0) / mra
        allpk = allpk[(allco[allpk] >= thr) & (allpk + b_ < Ra.shape[1]) & (allpk + a_ >= 0)]
        if len(allpk):
            # Event-TRIGGERED AVERAGE over every spontaneous event of the state, so it is on the same footing as the
            # stimulus-triggered average beside it: both are averages over many events, neither is one noisy instance.
            W_ = np.stack([Ra[:, q + a_:q + b_] for q in allpk])
            out[f"{cond}_zoom_spont"] = W_.mean(0).astype(np.float32)
            out[f"{cond}_zoom_spont_co"] = np.stack([allco[q + a_:q + b_] for q in allpk]).mean(0).astype(np.float32)
            out[f"{cond}_zoom_spont_n"] = len(allpk)
        out["zoom_t"] = (np.arange(b_ - a_) + 0.5) * BIN_MS + ZOOM_MS[0]
        t_on = ti[(ti.state == {"W": "W", "R": "R"}[cond])].ephys_time.to_numpy(float)
        if len(t_on):
            seg = []
            for ton in t_on:
                A = np.zeros((len(uu), b_ - a_))
                for j, u in enumerate(uu):
                    tt = train[u]; x0 = ton + ZOOM_MS[0] / 1000
                    aa, bb2 = np.searchsorted(tt, [x0, ton + ZOOM_MS[1] / 1000])
                    if bb2 > aa:
                        bi = ((tt[aa:bb2] - x0) / bs).astype(int); bi = bi[(bi >= 0) & (bi < b_ - a_)]
                        np.add.at(A[j], bi, 1.0)
                seg.append(A)
            Z = smooth(np.mean(seg, axis=0), sg)
            out[f"{cond}_zoom_evoked"] = Z.astype(np.float32)
            out[f"{cond}_zoom_evoked_co"] = ((Z - Ra.mean(1, keepdims=True)).mean(0) / mra).astype(np.float32)
            out[f"{cond}_zoom_evoked_n"] = len(t_on)
        print(f"{cond}: {len(uu)} units, {out[f'{cond}_hz']:.1f} Hz, {nb * bs:.0f}s shown, "
              f"{len(out[f'{cond}_pk'])} spontaneous + {len(out[f'{cond}_pk_evoked'])} stimulus-locked events, "
              f"{len(st)} stimuli shown, {len(t_on)} trials for the evoked tile, "
              f"silent windows {out[f'{cond}_silent_n']}/{out[f'{cond}_windows']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{SESSION}_{PROBE}_{REGION}.npz", **out)
    print("wrote", OUT / f"{SESSION}_{PROBE}_{REGION}.npz", flush=True)


def main():
    for k, (sess, pr, rg) in enumerate(EXAMPLES, 1):
        print(f"--- example {k}: {sess} {pr} {rg} ---", flush=True)
        one(sess, pr, rg)


if __name__ == "__main__":
    main()
