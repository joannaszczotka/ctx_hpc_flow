"""Display data for the Figure 1 raster with the persistent endogenous events of `scripts/detect_persistent_events.py`.

Same example populations and displayed stretches as `scripts/raster_example.py` (its output supplies the stretch); the population is the
persistent-event population of that area on that probe (outputs/endogenous_events_all/<session>_units.parquet, role "all"). Per state:
  raster: each unit's spikes in 10 ms bins over the stretch, smoothed with a 20 ms Gaussian (as raster_example.py);
  signal: the persistent-event signal over the stretch, as the detector computes it (10 ms bins, each unit smoothed with a 50 ms
          Gaussian, mean over units of rate minus the unit's mean in the state, divided by the population's mean rate in the state),
          with the population's event threshold for that state (the `thr` of outputs/persistent_events);
  events: onset and offset of the population's persistent events in the stretch, and the stimuli shown;
  close-ups: population firing (20 ms Gaussian) and signal from -100 to +300 ms around every persistent event onset of the state and
          around every stimulus of the state.
Output (git-ignored): outputs/raster_example_persistent/<session>_<probe>_<region>.npz. Run (process name ctxflow_rasterpe):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_rasterpe -B scripts/raster_example_persistent.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402

RE, PE, EV = ROOT / "outputs" / "raster_example", ROOT / "outputs" / "persistent_events", ROOT / "outputs" / "endogenous_events_all"
OUT = ROOT / "outputs" / "raster_example_persistent"
EXAMPLES = [("ANPIX54-Robin_discoflow-day1", "imec0", "MOp"), ("ANPIX33-Arvid_discoflow-day2", "imec3", "RSP")]
BIN, SG_RASTER, SG_SIGNAL, ZOOM_MS, STATES = 0.010, 2.0, 5.0, (-100, 300), ("W", "R")


def counts(train, a, b):
    """Spike counts in 10 ms bins over [a, b)."""
    return np.histogram(train, bins=np.arange(a, b + BIN / 2, BIN))[0].astype(float)


def one(session, probe, region):
    import all_pairs as AP
    s, e = session.split("_")
    old = np.load(RE / f"{session}_{probe}_{region}.npz")
    U = pd.read_parquet(EV / f"{session}_units.parquet"); U = U[(U.role == "all") & (U.region == region) & (U.probe == probe)]
    sp = AP.spikes_for(s, e, probe, U.cluster_id.astype(int).tolist()); trains = [np.asarray(sp[int(c)], float) for c in U.cluster_id]
    P = pd.read_parquet(PE / f"{session}.parquet"); P = P[(P.region == region) & (P.probe == probe) & (P.kind == "event")]
    ti = D.trial_info(s, e); nu = len(trains); a_, b_ = int(ZOOM_MS[0] / 10), int(ZOOM_MS[1] / 10)
    out = dict(session=session, probe=probe, region=region, units=nu, bin_ms=10)
    for st in STATES:
        lo, hi = D.state_windows(ti, st); nbins = float(np.sum(np.floor((hi - lo) / BIN)))
        mean = np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in trains]) / nbins   # spikes per bin
        mr = max(float(mean.mean()), 1e-12); thr = float(P[P.state == st].thr.iloc[0])
        t0, nb = float(old[f"{st}_t0"]), int(old[f"{st}_nb"]); t1 = t0 + nb * BIN
        X = np.stack([counts(t, t0, t1)[:nb] for t in trains])
        sig = ((gaussian_filter1d(X, SG_SIGNAL, axis=1, mode="nearest") - mean[:, None]).mean(0)) / mr
        ev = P[(P.state == st) & (P.onset >= t0) & (P.onset < t1)]
        on = np.clip(((ev.onset.to_numpy() - t0) / BIN).astype(int), 0, nb - 1); off = np.clip(((ev.offset.to_numpy() - t0) / BIN).astype(int), 0, nb - 1)
        stim = ti[(ti.ephys_time >= t0) & (ti.ephys_time < t1)].ephys_time.to_numpy(float) - t0
        out.update({f"{st}_X": gaussian_filter1d(X, SG_RASTER, axis=1).astype(np.float32), f"{st}_co": sig.astype(np.float32), f"{st}_thr": thr,
                    f"{st}_ev_on": on, f"{st}_ev_off": off, f"{st}_stim": stim, f"{st}_t0": t0, f"{st}_nb": nb,
                    f"{st}_mean_hz": float(mean.mean() / BIN)})
        for key, onsets in (("zoom_spont", P[P.state == st].onset.to_numpy(float)), ("zoom_evoked", ti[ti.state == st].ephys_time.to_numpy(float))):
            F, S = [], []
            for x in onsets:
                A = np.stack([counts(t, x - 0.4, x + 0.6) for t in trains])            # padded for the smoothing
                k0 = int(0.4 / BIN)
                F.append(A[:, k0 + a_:k0 + b_])
                S.append(((gaussian_filter1d(A, SG_SIGNAL, axis=1, mode="nearest") - mean[:, None]).mean(0) / mr)[k0 + a_:k0 + b_])
            if F:
                out[f"{st}_{key}"] = gaussian_filter1d(np.mean(F, 0), SG_RASTER, axis=1).astype(np.float32)
                out[f"{st}_{key}_co"] = np.mean(S, 0).astype(np.float32); out[f"{st}_{key}_n"] = len(F)
        print(f"{session} {region} {st}: {nu} units, {len(ev)} events shown, {out.get(f'{st}_zoom_spont_n', 0)} events and "
              f"{out.get(f'{st}_zoom_evoked_n', 0)} stimuli in the state, threshold {thr:.3f}", flush=True)
    out["zoom_t"] = (np.arange(b_ - a_) + 0.5) * 10 + ZOOM_MS[0]
    OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / f"{session}_{probe}_{region}.npz", **out)


if __name__ == "__main__":
    for ex in EXAMPLES:
        one(*ex)
