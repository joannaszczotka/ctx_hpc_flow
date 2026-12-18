"""Units, spike times and stimulus-free state windows for one probe of the DisconFlow data.

Unit set: exactly the units in the per-probe PSTH parquet (disco-per-cl/psths), which is the
curated set every DisconFlow analysis uses; region labels and depths come from it too.
Spike times: the same sorting loader and time base as the DisconFlow producers.

States: scoring is per stimulus (trial_info.csv: state, ephys_time); there is no
continuous hypnogram for most animals. A usable window is the gap between two CONSECUTIVE
stimuli scored in the same state, inside the regular 12-18 s schedule, trimmed by `margin`
at both ends to stay clear of the evoked response and the next stimulus. Gaps outside the
schedule are skipped (an unscored stretch, not a long bout). Each window is cut into
back-to-back pseudo-trials of `trial_s`.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
PSTH_DIR = DATA_ROOT / "disco-per-cl" / "psths"

CORTEX = {"VISp", "VISpm", "VISa", "VISam", "VISl", "VISrl", "SSp", "SSs",
          "MOp", "MOs", "AUD", "ACA", "RSP"}
# hippocampus proper (CA, DG, FC = fasciola cinerea, IG = indusium griseum) + subicular
# complex. The unassigned "HPF" label is left out: it could be anywhere in the formation.
HIPPOCAMPUS = {"CA", "CA1", "CA2", "CA3", "DG", "FC", "IG",
               "SUB", "ProS", "PRE", "POST", "PAR"}


def probe_units(subject, experiment, probe):
    """cluster_id, depth, histology, region_base, group ('ctx' / 'hpc' / other)."""
    import pyarrow.parquet as pq
    f = PSTH_DIR / f"{subject}_{experiment}_{probe}_perCL_avg.parquet"
    d = (pq.read_table(f, columns=["cluster_ids", "depth", "histology", "region_base"])
         .to_pandas().drop_duplicates("cluster_ids")
         .rename(columns={"cluster_ids": "cluster_id"}))
    d["region_base"] = d.region_base.astype(str).str.strip()
    d["histology"] = d.histology.astype(str).str.strip()
    d["group"] = np.where(d.region_base.isin(CORTEX), "ctx",
                          np.where(d.region_base.isin(HIPPOCAMPUS), "hpc", "other"))
    return d.sort_values("depth").reset_index(drop=True)


def spike_times(subject, experiment, probe, cluster_ids):
    """{cluster_id: sorted spike times (s)} from the DisconFlow sorting of this probe."""
    import wisc_ecephys_tools as wet
    from ecephys.wne.sglx.utils import load_singleprobe_sorting
    s3 = wet.get_sglx_project("shared")
    sk = load_singleprobe_sorting(
        sglxSortingProject=s3, sglxSubject=wet.get_sglx_subject(subject),
        experiment=experiment, probe=probe, alias="full", sorting="sorting",
        postprocessing="postpro", wneAnatomyProject=s3, allow_no_sync_file=True)
    vec = sk.get_spike_vector(return_times=True)
    st, sc = vec[0], vec[2][vec[1]]
    o = np.argsort(st, kind="stable")
    st, sc = st[o], sc[o]
    out = {}
    for cid in cluster_ids:
        ts = st[sc == int(cid)]
        if ts.size:
            out[int(cid)] = ts.astype(np.float64)
    return out


def trial_info(subject, experiment):
    return pd.read_csv(DATA_ROOT / experiment / subject / "trial_info.csv")


def state_windows(ti, state, margin=2.0, isi=(12.0, 18.0)):
    """(lo, hi) arrays of stimulus-free windows between consecutive `state` stimuli."""
    t = ti.sort_values("ephys_time")
    tm, st = t.ephys_time.to_numpy(float), t.state.astype(str).to_numpy()
    gap = np.diff(tm)
    ok = (st[:-1] == state) & (st[1:] == state) & (gap >= isi[0]) & (gap <= isi[1])
    lo, hi = tm[:-1][ok] + margin, tm[1:][ok] - margin
    keep = hi > lo
    return lo[keep], hi[keep]


def pseudo_trials(lo, hi, trial_s=1.0):
    """Start times of back-to-back `trial_s` pseudo-trials filling each window."""
    starts = [l + trial_s * np.arange(int(np.floor((h - l) / trial_s)))
              for l, h in zip(lo, hi)]
    return np.concatenate(starts) if starts else np.zeros(0)


def bin_trials(spikes, starts, trial_s=1.0, bin_s=0.001, dtype=np.uint8):
    """(n_units, n_trials, n_bins) spike counts. `starts` sorted, non-overlapping."""
    n_b = int(round(trial_s / bin_s))
    starts = np.asarray(starts, float)
    X = np.zeros((len(spikes), starts.size, n_b), dtype=dtype)
    for u, ts in enumerate(spikes):
        k = np.searchsorted(starts, ts, side="right") - 1
        ok = k >= 0
        k, t = k[ok], ts[ok]
        rel = t - starts[k]
        ok = rel < trial_s
        k, b = k[ok], np.minimum((rel[ok] / bin_s).astype(int), n_b - 1)
        np.add.at(X[u], (k, b), 1)
    return X
