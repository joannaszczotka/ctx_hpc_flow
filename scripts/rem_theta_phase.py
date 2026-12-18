"""Theta phase locking of cortical and hippocampal units, per state, whole cohort.

Question: in REM, cortex and hippocampus fire together without a consistent order at the
spike-train level (population and pair CCGs). Is cortex locked to hippocampal theta, and
if so at which phase relative to hippocampus? A fixed phase offset is an order on the theta
cycle that a +-100 ms directed weight would largely cancel (one theta cycle ~ 150 ms).

Per session: the scoring 'HC' channel (flowccg.theta), band = REM theta peak +-2 Hz, used for
every state. Windows: the stimulus-free state windows of the CCG analyses
(flowccg.data.state_windows). Units: the cohort CCG unit set (outputs/cohort/*_popccg.npz),
spikes from the cohort spike cache. For each unit and population (summed train) and state:
spike count, PPC1 across windows, resultant length, preferred phase, Rayleigh p, and p_shift:
the unit's PPC1 against N_SHIFT copies with phases read 10-60 s away (window structure kept),
the calibrated locking test (Rayleigh ignores bursts). Per probe and state, spike-spike
theta coherence between the cortical population and each hippocampal population, with a
no-common-time null, theta phase offset and phase-slope index (flowccg.theta.spike_coherence).

Outputs (git-ignored): outputs/theta/units.csv, outputs/theta/pops.csv,
outputs/theta/coherence.csv, outputs/theta/sessions.csv (theta peak, theta/delta per state), outputs/theta/psd.npz.

Run (polite):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 nohup nice -n 19 ionice -c3 \
        python scripts/rem_theta_phase.py --workers 4 > outputs/theta/run.log 2>&1 &
"""
import argparse
import json
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg import theta as TH                                 # noqa: E402

STATES = ["W", "N", "R"]
HALF_BAND = 2.0
N_SHIFT = 100
SHIFT_S = (10.0, 60.0)
COH = ROOT / "outputs" / "cohort"
CACHE = ROOT / "outputs" / "cache"
OUT = ROOT / "outputs" / "theta"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def one_session(subject, experiment, probes):
    t_start = time.time()
    srow = dict(subject=subject, experiment=experiment, probes="|".join(probes))
    urows, prows, crows, psd = [], [], [], {}
    rng = np.random.default_rng(zlib.crc32(f"{subject}_{experiment}".encode()))
    try:
        t0, fs, x = TH.load_hc(subject, experiment)
        srow["fs"] = fs
        ti = D.trial_info(subject, experiment)
        W = {st: D.state_windows(ti, st) for st in STATES}
        for st, (lo, hi) in W.items():
            srow[f"min_{st}"] = float((hi - lo).sum() / 60)
            f, P = TH.band_power(x, fs, lo, hi, t0)
            if f is None:
                continue
            psd[st] = P
            psd["f"] = f
            srow[f"peak_{st}"] = TH.theta_peak(f, P)
            srow[f"theta_delta_{st}"] = float(P[(f >= 5) & (f <= 10)].mean() / P[(f >= 1) & (f <= 4)].mean())
        if "R" not in psd:
            raise ValueError("no REM window long enough for a spectrum")
        f0 = srow["peak_R"]
        band = (f0 - HALF_BAND, f0 + HALF_BAND)
        srow["band_lo"], srow["band_hi"] = band
        z = TH.analytic(x, fs, band)
        for probe in probes:
            sep = f"{subject}_{experiment}_{probe}"
            cz = np.load(COH / f"{sep}_popccg.npz")
            sp = np.load(CACHE / f"{sep}_spikes.npz")
            cid = cz["units_cluster_id"]
            units = pd.DataFrame(dict(cluster_id=cid, group=cz["units_group"], histology=cz["units_histology"],
                                      region_base=cz["units_region_base"], depth=cz["units_depth"]))
            pops = {k.split("|", 1)[1]: cz[k] for k in cz.files if k.startswith("members|")}
            trains = {int(c): sp[f"u{int(c)}"] for c in cid}
            phasors = {c: TH.spike_phasors(z, t0, fs, ts) for c, ts in trains.items()}
            for st in STATES:
                lo, hi = W[st]
                if lo.size == 0:
                    continue
                dur = float((hi - lo).sum())
                wins = {c: TH.window_of(ts, lo, hi) for c, ts in trains.items()}
                for _, u in units.iterrows():
                    c = int(u.cluster_id)
                    r = TH.locking(phasors[c], wins[c], lo.size)
                    if r["n"] >= 50:
                        nul = TH.shift_null(z, t0, fs, trains[c], wins[c], lo.size,
                                            rng.uniform(*SHIFT_S, N_SHIFT) * rng.choice([-1, 1], N_SHIFT))
                        nul = nul[np.isfinite(nul)]
                        r["p_shift"] = float((1 + np.sum(nul >= r["ppc1"])) / (1 + nul.size))
                        r["null_mean"], r["null_sd"] = float(nul.mean()), float(nul.std())
                    urows.append(dict(sep=sep, subject=subject, experiment=experiment, probe=probe,
                                      state=st, cluster_id=c, group=u.group, histology=u.histology,
                                      region_base=u.region_base, depth=u.depth, rate_hz=r["n"] / dur,
                                      minutes=dur / 60, **r))
                for name, ix in pops.items():
                    cs = [int(cid[i]) for i in ix]
                    ph = np.concatenate([phasors[c] for c in cs])
                    wn = np.concatenate([wins[c] for c in cs])
                    r = TH.locking(ph, wn, lo.size)
                    prows.append(dict(sep=sep, subject=subject, experiment=experiment, probe=probe,
                                      state=st, pop=name, n_units=len(cs), minutes=dur / 60, **r))
                ctx_train = np.sort(np.concatenate([trains[int(cid[i])] for i in pops["ctx"]]))
                for name, ix in pops.items():
                    if name.startswith("ctx"):
                        continue
                    hb = np.sort(np.concatenate([trains[int(cid[i])] for i in ix]))
                    r = TH.spike_coherence(ctx_train, hb, lo, hi, band)
                    crows.append(dict(sep=sep, subject=subject, experiment=experiment, probe=probe, state=st,
                                      ctx="ctx", hpc=name, n_ctx=len(pops["ctx"]), n_hpc=len(ix),
                                      minutes=dur / 60, f0=f0, lag_ms=r["phase"] / (2 * np.pi * f0) * 1000, **r))
        srow["status"] = "ok"
    except Exception as ex:                                       # one bad session must not stop the run
        srow["status"] = f"error: {ex!r}"
        srow["traceback"] = traceback.format_exc(limit=3)
    srow["seconds"] = round(time.time() - t_start, 1)
    return srow, urows, prows, crows, psd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="subject_experiment keys")
    a = ap.parse_args()
    man = pd.read_csv(COH / "manifest.csv")
    man = man[man.status == "ok"]
    sess = {(s, e): list(g.probe) for (s, e), g in man.groupby(["subject", "experiment"])}
    if a.only:
        sess = {k: v for k, v in sess.items() if f"{k[0]}_{k[1]}" in a.only}
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"{len(sess)} sessions, {sum(map(len, sess.values()))} probes, {a.workers} workers")
    S, U, P, C, PSD = [], [], [], [], {}
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(one_session, s, e, p): (s, e) for (s, e), p in sess.items()}
        for k, fu in enumerate(as_completed(futs), 1):
            s, e = futs[fu]
            srow, urows, prows, crows, psd = fu.result()
            S.append(srow); U += urows; P += prows; C += crows
            for key, v in psd.items():
                PSD[f"{s}_{e}|{key}"] = v
            log(f"[{k}/{len(futs)}] {s} {e}: {srow['status']} ({srow['seconds']} s, {len(urows)} unit rows)")
    pd.DataFrame(S).to_csv(OUT / "sessions.csv", index=False)
    pd.DataFrame(U).to_csv(OUT / "units.csv", index=False)
    pd.DataFrame(P).to_csv(OUT / "pops.csv", index=False)
    pd.DataFrame(C).to_csv(OUT / "coherence.csv", index=False)
    np.savez_compressed(OUT / "psd.npz", **PSD, meta=np.array(json.dumps(
        {"half_band": HALF_BAND, "n_shift": N_SHIFT, "shift_s": SHIFT_S})))
    log("done")


if __name__ == "__main__":
    main()
