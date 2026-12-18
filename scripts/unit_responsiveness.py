"""Stimulus responsiveness of every cortical and hippocampal unit, the analogue of Jia et al.'s unit
selection (they kept units > 2 Hz 50-500 ms after grating onset, with receptive fields on the screen).

Per unit and stimulus type, wake trials (trial_info state 'W'): spike rate 50-500 ms after onset (for click
and puff the 195-220 ms stimulus-offset window is left out) against the rate in the 450 ms before onset,
one-sided Wilcoxon signed-rank test over trials (post > pre). A unit is RESPONSIVE if, for at least one
stimulus type, p < 0.01 / (number of stimulus types) and its evoked rate is > 2 Hz. The same counts are
stored for NREM and REM trials (not used for the selection), so state effects use one unit set.

Output (git-ignored): outputs/responsive/units.csv, one row per unit.
Run (process name ctxflow_resp): nice -n 19 outputs/bin/ctxflow_resp -B scripts/unit_responsiveness.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402

POST, PRE = (0.05, 0.50), (-0.45, 0.0)
MASK = (0.195, 0.220)
MASK_STIMS = {"click", "puff", "fast_isi_click"}
ALPHA, MIN_RATE, MIN_TRIALS = 0.01, 2.0, 10
OUT = ROOT / "outputs" / "responsive"
CACHE = ROOT / "outputs" / "cache"


def counts(ts, onsets, lo, hi):
    return np.searchsorted(ts, onsets + hi) - np.searchsorted(ts, onsets + lo)


def main():
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"]
    rows = []
    for sep in man.sep:
        s, e, p = sep.split("_")
        u = D.probe_units(s, e, p)
        u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
        z = np.load(CACHE / f"{sep}_spikes.npz")
        have = set(int(c) for c in z["cluster_id"])
        u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
        ti = D.trial_info(s, e)
        stims = sorted(ti.stimulus.unique())
        for _, r in u.iterrows():
            ts = z[f"u{int(r.cluster_id)}"]
            row = dict(sep=sep, subject=s, cluster_id=int(r.cluster_id), group=r.group, region_base=r.region_base,
                       histology=r.histology, depth=r.depth)
            resp = False
            n_types = 0
            for st in ("W", "N", "R"):
                for stim in stims:
                    on = np.sort(ti[(ti.state == st) & (ti.stimulus == stim)].ephys_time.to_numpy(float))
                    if on.size < MIN_TRIALS:
                        continue
                    if stim in MASK_STIMS:
                        post = counts(ts, on, POST[0], MASK[0]) + counts(ts, on, MASK[1], POST[1])
                        dur = (MASK[0] - POST[0]) + (POST[1] - MASK[1])
                    else:
                        post = counts(ts, on, *POST); dur = POST[1] - POST[0]
                    pre = counts(ts, on, *PRE)
                    rp, rb = post / dur, pre / (PRE[1] - PRE[0])
                    d = rp - rb
                    pval = wilcoxon(d, alternative="greater").pvalue if np.any(d != 0) else 1.0
                    row[f"{st}_{stim}_post_hz"] = float(rp.mean())
                    row[f"{st}_{stim}_pre_hz"] = float(rb.mean())
                    row[f"{st}_{stim}_p"] = float(pval)
                    if st == "W":
                        n_types += 1
            for stim in stims:
                k = f"W_{stim}_p"
                if k in row and n_types and row[k] < ALPHA / n_types and row[f"W_{stim}_post_hz"] > MIN_RATE:
                    resp = True
            row["n_stim_types_wake"] = n_types
            row["responsive"] = resp
            rows.append(row)
        print(sep, f"{sum(r['responsive'] for r in rows if r['sep'] == sep)} / {len(u)} responsive", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "units.csv", index=False)
    print(df.groupby("group").responsive.agg(["sum", "size", "mean"]))


if __name__ == "__main__":
    main()
