"""Pontine P-waves in REM, ANPIX44-Bert imec2 (the one probe in the cohort squarely in the pons), and the endogenous cortical
events around them.

Detection follows the method recorded for this probe: channels spanning the 5th-95th depth percentile of the probe's
pontine units (P, PRNc, CS), common-average referenced across all 384 channels, averaged, band-passed 5-30 Hz, z-scored
within REM (NREM is judged against REM's mean and spread, so the selectivity compares one absolute bar), troughs below -Z_THR standard deviations, REFRACT_MS apart. Stimulus-free state windows only (2 s margins).
Done in REM and, for selectivity, in NREM. Each P-wave carries its hippocampal theta phase (the band of
`scripts/endogenous_theta.py`).
Output (git-ignored): outputs/pwaves/<session>.parquet (one row per P-wave) and <session>_wave.npy (mean z-scored waveform).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg import theta as TH                                           # noqa: E402

NOBAK = Path("/Volumes/npx_nfs/nobak/discoflow")
FE, OUT = ROOT / "outputs" / "fast_edges", ROOT / "outputs" / "pwaves"
PONS = ("P", "PRNc", "CS")
BAND, Z_THR, REFRACT_MS, WAVE_MS = (5.0, 30.0), 4.0, 100, 300


def pontine_signal(day, lo, hi):
    """CAR'd pontine-band mean in the windows [lo, hi): list of (t, x) segments."""
    stem = f"ANPIX44-Bert_discoflow-{day}"
    fu = pd.read_parquet(FE / f"{stem}_units.parquet"); u = fu[(fu.probe == "imec2") & fu.region.isin(PONS)]
    d_lo, d_hi = np.percentile(u.depth, [5, 95])
    z = xr.open_zarr(NOBAK / f"discoflow-{day}" / "ANPIX44-Bert" / "imec2.lf.zarr")
    y = z.y.values; ch = np.flatnonzero((y >= d_lo) & (y <= d_hi))
    t_all = z.time.values; fs = 1.0 / np.median(np.diff(t_all[:2000]))
    segs = []
    for a, b in zip(lo, hi):
        i, j = np.searchsorted(t_all, a), np.searchsorted(t_all, b)
        if j - i < int(2 * fs):
            continue
        X = z.lfp.isel(time=slice(i, j)).values.astype(np.float64)       # (time, 384)
        X = X - np.median(X, axis=1, keepdims=True)                      # common average (median) reference
        segs.append((t_all[i:j], X[:, ch].mean(1)))
    return segs, fs, (float(d_lo), float(d_hi), len(ch))


def detect(segs, fs, ref_stats=None):
    """ref_stats: (mu, sd) of another state's signal, so that a second state is judged by the same absolute bar."""
    sos = butter(3, BAND, btype="band", fs=fs, output="sos")
    filt = [(t, sosfiltfilt(sos, x - x.mean())) for t, x in segs]
    allx = np.concatenate([x for _, x in filt]); mu, sd = (allx.mean(), allx.std()) if ref_stats is None else ref_stats
    ref = int(REFRACT_MS / 1000 * fs); out = []
    for t, x in filt:
        zx = (x - mu) / sd
        loc = np.flatnonzero((zx[1:-1] < zx[:-2]) & (zx[1:-1] <= zx[2:]) & (zx[1:-1] < -Z_THR)) + 1
        keep = []
        for k in loc[np.argsort(zx[loc])]:                            # deepest first, then refractory
            if all(abs(k - q) >= ref for q in keep):
                keep.append(k)
        for k in sorted(keep):
            out.append((t[k], zx[k]))
    return np.array(out).reshape(-1, 2), filt, (mu, sd)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for day in ("day1", "day2"):
        stem = f"ANPIX44-Bert_discoflow-{day}"; s, e = stem.split("_")
        ti = D.trial_info(s, e); res = {}
        t0h, fsh, xh = TH.load_hc(s, e)
        S = pd.read_csv(ROOT / "outputs" / "theta" / "sessions.csv"); r = S[(S.subject == s) & (S.experiment == e)]
        band = (float(r.band_lo.iloc[0]), float(r.band_hi.iloc[0])) if len(r) else (5.0, 9.0)
        zh = TH.analytic(xh, fsh, band)
        rows = []
        for st in ("R", "N"):
            lo, hi = D.state_windows(ti, st)
            if st == "N":                                                 # selectivity only: a sample of NREM
                o = np.random.default_rng(0).permutation(len(lo))[:60]; lo, hi = lo[np.sort(o)], hi[np.sort(o)]
            segs, fs, chinfo = pontine_signal(day, lo, hi)
            pw, filt, stats = detect(segs, fs, ref_stats=None if st == "R" else rem_stats)
            if st == "R":
                rem_stats = stats
            dur = sum(len(x) for _, x in segs) / fs
            res[st] = (len(pw), dur)
            idx = np.clip(np.round((pw[:, 0] - t0h) * fsh).astype(int), 0, len(zh) - 1) if len(pw) else np.array([], int)
            for (tt, zz), k in zip(pw, idx):
                rows.append(dict(session=stem, state=st, t=float(tt), z=float(zz), theta_phase=float(np.angle(zh[k]))))
            if st == "R" and len(pw):                                     # mean waveform around REM P-waves
                half = int(WAVE_MS / 1000 * fs); W = []
                for t, x in filt:
                    for tt in pw[:, 0]:
                        k = np.searchsorted(t, tt)
                        if half <= k < len(x) - half and abs(t[k] - tt) < 2 / fs:
                            W.append(x[k - half:k + half])
                Wm = np.array(W); Wm = Wm / np.std(np.concatenate([x for _, x in filt]))
                np.save(OUT / f"{stem}_wave.npy", Wm.mean(0))
        pd.DataFrame(rows).to_parquet(OUT / f"{stem}.parquet", index=False)
        rR = res["R"][0] / res["R"][1] * 60; rN = res["N"][0] / res["N"][1] * 60
        print(f"{stem}: channels {chinfo[2]} ({chinfo[0]:.0f}-{chinfo[1]:.0f} um); REM {res['R'][0]} P-waves in {res['R'][1]:.0f} s "
              f"({rR:.1f}/min); NREM sample {res['N'][0]} in {res['N'][1]:.0f} s ({rN:.1f}/min); REM/NREM x{rR / max(rN, 1e-9):.1f}", flush=True)


if __name__ == "__main__":
    main()
