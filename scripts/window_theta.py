"""Theta / delta of the HC scoring channel in every stimulus-free state window of the cohort runs.

Windows are exactly those of scripts/cohort_population_ccg.py (flowccg.data.state_windows: gaps between
consecutive same-state stimuli, 12-18 s apart, 2 s margins), so each window lines up with one block of
the per-window CCG sums in outputs/cohort/*_popccg.npz. Theta = mean Welch power 5-10 Hz, delta = 1-4 Hz.

Output (git-ignored): outputs/wake_theta/windows.csv (subject, experiment, state, window, lo, hi, theta_delta).
Run (process name ctxflow_wtheta): nice -n 19 outputs/bin/ctxflow_wtheta -B scripts/window_theta.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg import theta as TH                                 # noqa: E402

OUT = ROOT / "outputs" / "wake_theta"


def main():
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"]
    rows = []
    for (s, e), _ in man.groupby(["subject", "experiment"]):
        try:
            t0, fs, x = TH.load_hc(s, e)
        except Exception as ex:
            print(s, e, "no HC channel:", ex, flush=True)
            continue
        ti = D.trial_info(s, e)
        for st in ("W", "N", "R"):
            lo, hi = D.state_windows(ti, st)
            for k, (a, b) in enumerate(zip(lo, hi)):
                f, P = TH.band_power(x, fs, [a], [b], t0)
                td = P[(f >= 5) & (f <= 10)].mean() / P[(f >= 1) & (f <= 4)].mean() if f is not None else np.nan
                rows.append(dict(subject=s, experiment=e, state=st, window=k, lo=a, hi=b, theta_delta=td))
        print(s, e, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "windows.csv", index=False)


if __name__ == "__main__":
    main()
