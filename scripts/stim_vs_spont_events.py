"""Does a stimulus produce an ensemble event, and does a spontaneous one look like it?

scripts/spont_cosine.py shows that stimulus-free cortex produces ensemble events in every state. This script measures the other
half of the comparison on the same cells: the co-activation a STIMULUS produces, per state. For each region x probe cell of
cortical units (MIN_UNITS of them) it bins spikes at BIN_MS, smooths them, subtracts each unit's own pre-stimulus baseline per
trial, and takes the mean deviation over units - the same co-activation signal the spontaneous detector thresholds - around every
stimulus of each modality and state (never pooled, >= MIN_TR trials). Reported per cell, state and stimulus: the peri-stimulus
co-activation profile, its peak in RESP_MS and the time of that peak, and for reference the 99.9th percentile of the same signal
with every unit circularly shifted, which is the bar a spontaneous event has to clear. A stimulus that drives the cortex puts the
profile above that bar; one that passes through does not.
Output (git-ignored): outputs/stim_vs_spont_events/<session>.parquet, long format.
Process name ctxflow_stimev:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_stimev -B \\
        scripts/stim_vs_spont_events.py --workers 8 > outputs/stim_vs_spont_events/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t                                        # noqa: E402
from spont_cosine import smooth                                           # noqa: E402

RUN, SR = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "stim_vs_spont_events"
UNITS = ROOT / "outputs" / "sequence_raster"
OUT = SR
BIN_MS, SMOOTH_MS, PRE_MS, POST_MS = 10, 20, 300, 400
BASE_MS, RESP_MS = (-300, -50), (0, 200)
MIN_UNITS, MIN_TR, MIN_HZ, MAXBINS = 5, 5, 1.0, 150000
MASK_STIMS, MASK_MS = {"click", "puff", "fast_isi_click"}, (195, 220)
CONDS = ("W", "Wq", "Wa", "Nup", "R")


def one_session(f):
    t0 = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        z = np.load(f); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        U_ = pd.read_parquet(UNITS / f"{stem}_units.parquet")
        div, reg = U_.division.to_numpy(), U_.region.to_numpy()
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        EP = {c: v for c, v in state_epochs(s, e, stem, train, div).items() if c in CONDS}
        if "R" not in EP or "W" not in EP: return stem, f"missing conditions ({sorted(EP)})"
        dur = {c: float(np.sum(hi - lo)) for c, (lo, hi) in EP.items()}
        rate = {c: np.array([float(np.sum(np.searchsorted(t, hi) - np.searchsorted(t, lo))) for t in train]) / max(dur[c], 1e-9)
                for c, (lo, hi) in EP.items()}
        active = np.all([rate[c] >= MIN_HZ for c in EP], axis=0) & (div == "Isocortex")
        cells = {}
        for u in np.flatnonzero(active):
            cells.setdefault((str(reg[u]), str(probes[u])), []).append(u)
        cells = {k: np.array(v) for k, v in cells.items() if len(v) >= MIN_UNITS}
        if not cells: return stem, "no region x probe cell with enough cortical units"
        ti = D.trial_info(s, e)
        nb = (PRE_MS + POST_MS) // BIN_MS; t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
        bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1]); rsel = (t_ms >= RESP_MS[0]) & (t_ms < RESP_MS[1])
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        for (rg, pr), uu in cells.items():
            tr_u = [train[u] for u in uu]
            tg_ = np.concatenate(tr_u); ug_ = np.concatenate([np.full(len(t), i) for i, t in enumerate(tr_u)])
            o = np.argsort(tg_, kind="stable"); tg_, ug_ = tg_[o], ug_[o]
            thr = {}
            for cond, (lo, hi) in EP.items():                        # the bar a spontaneous event must clear, same cells
                X, _, _ = binned_t(tg_, ug_, len(uu), lo, hi, BIN_MS / 1000, MAXBINS)
                if X is None or X.shape[1] < 400: continue
                Rm = smooth(X, SMOOTH_MS / BIN_MS); Dd = Rm - Rm.mean(1, keepdims=True)
                Dn = np.stack([np.roll(Dd[i], int(rng.integers(Dd.shape[1]))) for i in range(Dd.shape[0])])
                thr[cond] = float(np.percentile(Dn.mean(0) / max(Rm.mean(1).mean(), 1e-12), 99.9))
            for (st_, stim), g in ti.groupby(["state", "stimulus"]):
                if st_ not in ("W", "N", "R") or len(g) < MIN_TR: continue
                t_on = g.ephys_time.to_numpy(float)
                Xb = D.bin_trials(tr_u, t_on - PRE_MS / 1000, trial_s=(PRE_MS + POST_MS) / 1000, dtype=np.uint8)
                if stim in MASK_STIMS: Xb[:, :, PRE_MS + MASK_MS[0]:PRE_MS + MASK_MS[1]] = 0
                B = Xb[:, :, :nb * BIN_MS].reshape(Xb.shape[0], Xb.shape[1], nb, BIN_MS).sum(3).astype(float)
                Rm = smooth(B.mean(1), SMOOTH_MS / BIN_MS)           # units x bins, mean over trials
                Dd = Rm - Rm[:, bsel].mean(1, keepdims=True)
                co = Dd.mean(0) / max(Rm.mean(1).mean(), 1e-12)
                k = int(np.argmax(co[rsel]))
                bb = dict(session=stem, subject=s, region=rg, probe=pr, units=len(uu), state=st_, stimulus=stim, trials=len(g))
                rows.append(dict(bb, kind="stat", stat="peak_co", lag_ms=np.nan, value=float(co[rsel][k])))
                rows.append(dict(bb, kind="stat", stat="peak_time_ms", lag_ms=np.nan, value=float(t_ms[rsel][k])))
                rows.append(dict(bb, kind="stat", stat="spont_event_thr", lag_ms=np.nan,
                                 value=float(thr.get({"W": "W", "N": "Nup", "R": "R"}[st_], np.nan))))
                for i in range(nb): rows.append(dict(bb, kind="profile", stat="co", lag_ms=float(t_ms[i]), value=float(co[i])))
        if not rows: return stem, "no cell x state x stimulus with enough trials"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(cells)} cells, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if a.force or not (OUT / f"{f.stem}.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
