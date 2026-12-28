"""Lab-standard quality metrics for the units of every probe that carries the requested regions.

Per session (default: every session with an outputs/fast_edges/<session>_units.parquet table) and per probe holding at least one
unit of the requested regions (--regions; default: all probes), the curated sorting's quality metrics, and a pass flag at each
of the three levels of ecephys.wne.siutils (permissive / moderate / conservative):

    required    curated label good or mua; firing rate >= 0.2 / 0.5 / 0.5 Hz
    isolation   ISI-violation ratio or refractory-period contamination <= 0.5 / 0.3 / 0.1;
                nearest-neighbour isolation >= 0.7 / 0.8 / 0.9
    false neg.  amplitude cutoff <= 0.499 / 0.499 / 0.3
    presence    presence ratio >= 0.8 / 0.9 / 0.9

The sortings carry no per-state presence ratio (ecephys keeps a unit that is present in any one state), so the whole-recording
presence ratio is used. A missing ISI-violation ratio or contamination counts as passing, as in ecephys.

Output (git-ignored): outputs/unit_qc/<session>.parquet, one row per unit of the loaded probes; `unit` is the row of the session's
fast_edges unit table, the key every analysis uses. Re-running a session replaces the rows of the probes it loads and keeps the
others. Run (process name ctxflow_unitqc), from the repo root:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_unitqc scripts/unit_qc.py \\
        --regions SNr CP > outputs/unit_qc/run.log 2>&1
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FE, OUT = ROOT / "outputs" / "fast_edges", ROOT / "outputs" / "unit_qc"
METRICS = ["quality", "firing_rate", "isi_violations_ratio", "rp_contamination", "nn_isolation", "amplitude_cutoff", "presence_ratio",
           "snr", "peak_to_valley", "half_width"]
LEVELS = ["permissive", "moderate", "conservative"]


def passes(d, level):
    """Boolean Series: the unit passes every ecephys threshold group at `level`."""
    from ecephys.wne import siutils as Q
    ok = d.quality.isin(["good", "mua"]) | d.quality.isna()
    lo, hi = Q.required_metric_thresholds["firing_rate"][level]; ok &= d.firing_rate.between(lo, hi)
    iso = pd.Series(False, index=d.index)
    for m in ("isi_violations_ratio", "rp_contamination"):
        lo, hi = Q.isolation_metric_thresholds[m][level]; iso |= d[m].fillna(0.0).between(lo, hi)
    lo, hi = Q.isolation_metric_thresholds["nn_isolation"][level]; ok &= iso & d.nn_isolation.between(lo, hi)
    lo, hi = Q.false_negative_metric_thresholds["amplitude_cutoff"][level]; ok &= d.amplitude_cutoff.between(lo, hi)
    lo, hi = Q.presence_metric_thresholds["presence_ratio"][level]; ok &= d.presence_ratio.between(lo, hi)
    return ok


def one_session(ses, regions):
    import wisc_ecephys_tools as wet
    from ecephys.wne.sglx.utils import load_singleprobe_sorting
    s, e = ses.split("_"); F = pd.read_parquet(FE / f"{ses}_units.parquet").reset_index(drop=True); F["unit"] = F.index
    probes = sorted(F.probe.unique()) if not regions else sorted(F[F.region.isin(regions)].probe.unique())
    if not probes:
        return None
    s3 = wet.get_sglx_project("shared"); rows = []
    for p in probes:
        sk = load_singleprobe_sorting(sglxSortingProject=s3, sglxSubject=wet.get_sglx_subject(s), experiment=e, probe=p, alias="full",
                                      sorting="sorting", postprocessing="postpro", wneAnatomyProject=s3, allow_no_sync_file=True)
        P = sk.properties.drop_duplicates("cluster_id").set_index("cluster_id")
        u = F[F.probe == p][["unit", "probe", "cluster_id", "region"]].copy(); u["cluster_id"] = u.cluster_id.astype(int)
        m = P.reindex(u.cluster_id.to_numpy())
        for c in METRICS:
            u[c] = m[c].to_numpy() if c in m else np.nan
        rows.append(u)
    d = pd.concat(rows, ignore_index=True); d["quality"] = d.quality.astype(object).where(d.quality.notna(), None)
    for c in METRICS[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for lv in LEVELS:
        d[f"qc_{lv}"] = passes(d, lv).to_numpy()
    d.insert(0, "session", ses)
    f = OUT / f"{ses}.parquet"
    if f.exists():                                                         # keep the rows of probes not loaded this time
        old = pd.read_parquet(f); d = pd.concat([old[~old.probe.isin(probes)], d], ignore_index=True)
    d = d.sort_values("unit").reset_index(drop=True); tmp = f.with_suffix(".tmp.parquet"); d.to_parquet(tmp, index=False); os.replace(tmp, f)
    return probes, len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="*", help="<subject>_<experiment>; default: every fast_edges unit table")
    ap.add_argument("--regions", nargs="*", help="load only the probes that carry these regions; default: all probes")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = a.sessions or sorted(f.name[: -len("_units.parquet")] for f in FE.glob("*_units.parquet"))
    for ses in sessions:
        t0 = time.time()
        try:
            r = one_session(ses, a.regions)
            print(ses, "no probe with these regions" if r is None else f"probes {', '.join(r[0])}; {r[1]} units; {time.time() - t0:.0f} s", flush=True)
        except Exception as ex:                                            # report and go on with the next session
            print(ses, "FAILED:", repr(ex), flush=True)


if __name__ == "__main__":
    main()
