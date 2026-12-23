"""Do endogenous events fall on a preferred phase of hippocampal theta?

For every event and matched control moment of `scripts/detect_endogenous_events.py`, the phase and amplitude of the session's
hippocampal theta at that moment. Reference: the scoring 'HC' channel (`flowccg.theta.load_hc`, same timebase as the spikes),
band-passed at the session's REM theta peak +/- 2 Hz (the band of `scripts/rem_theta_phase.py`, from outputs/theta/sessions.csv,
or computed the same way for sessions not in it) and used for every state. Amplitude is also given relative to the median
amplitude of the same state's stimulus-free windows.

The control moments are the null: if events lock to theta, their phases cluster more tightly than those of random moments of
the same epochs.
Output (git-ignored): outputs/endogenous_theta/<session>.parquet, one row per event or control.
Process name ctxflow_evtheta:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 nice -n 19 ionice -c3 outputs/bin/ctxflow_evtheta -B \\
        scripts/endogenous_theta.py --workers 4 > outputs/endogenous_theta/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import theta as TH                                           # noqa: E402
from flowccg import data as D                                             # noqa: E402

EV, OUT = ROOT / "outputs" / "endogenous_events", ROOT / "outputs" / "endogenous_theta"
SESS = ROOT / "outputs" / "theta" / "sessions.csv"
HALF_BAND = 2.0


def one_session(f):
    t0_ = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        E = pd.read_parquet(f)
        t0, fs, x = TH.load_hc(s, e)
        band = None
        if SESS.exists():
            S = pd.read_csv(SESS); r = S[(S.subject == s) & (S.experiment == e) & (S.status == "ok")]
            if len(r):
                band = (float(r.band_lo.iloc[0]), float(r.band_hi.iloc[0]))
        if band is None:                                              # same rule: REM theta peak +/- HALF_BAND
            lo, hi = D.state_windows(D.trial_info(s, e), "R")
            fP, P = TH.band_power(x, fs, lo, hi, t0)
            if fP is None:
                return stem, "no REM spectrum"
            f0 = TH.theta_peak(fP, P); band = (f0 - HALF_BAND, f0 + HALF_BAND)
        z = TH.analytic(x, fs, band); amp_all = np.abs(z)
        idx = np.clip(np.round((E.t.to_numpy() - t0) * fs).astype(int), 0, len(z) - 1)
        out = E[["session", "subject", "region", "probe", "fold", "cond", "kind", "t", "height"]].copy()
        out["phase"] = np.angle(z[idx]); out["amp"] = amp_all[idx]
        out["band_lo"], out["band_hi"] = band
        ti = D.trial_info(s, e)
        for st, cond in (("W", "W"), ("N", "Nup"), ("R", "R")):
            lo, hi = D.state_windows(ti, st)
            if not len(lo):
                continue
            m = np.zeros(len(z), bool)
            for a, b in zip(lo, hi):
                m[max(int((a - t0) * fs), 0): max(int((b - t0) * fs), 0)] = True
            med = float(np.median(amp_all[m])) if m.any() else np.nan
            out.loc[out.cond == cond, "amp_norm"] = out.loc[out.cond == cond, "amp"] / med
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; out.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok (band {band[0]:.1f}-{band[1]:.1f} Hz, {len(out)} moments, {time.time() - t0_:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(EV.glob("*.parquet")) if not f.name.endswith("_units.parquet")]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
