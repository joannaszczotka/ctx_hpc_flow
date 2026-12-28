"""The pontine P-wave signal of `scripts/bert_pwaves.py` over a whole recording, ANPIX44-Bert imec2, in one pass through the LFP.

Per sample: the mean over the pontine channels (5th-95th depth percentile of the probe's P, PRNc and CS units) after subtracting the
median across all 384 channels (the common-average reference of bert_pwaves.py), and that median itself (the common-mode signal).
Output (git-ignored): outputs/pwaves/<session>_pons_signal.npz with t, pons, cm, nch. Run (process name ctxflow_ponsextract):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_ponsextract -B scripts/bert_pons_signal.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
NOBAK = Path("/Volumes/npx_nfs/nobak/discoflow")
FE, OUT = ROOT / "outputs" / "fast_edges", ROOT / "outputs" / "pwaves"


def main():
    for day in ("day1", "day2"):
        stem = f"ANPIX44-Bert_discoflow-{day}"
        fu = pd.read_parquet(FE / f"{stem}_units.parquet"); u = fu[(fu.probe == "imec2") & fu.region.isin(("P", "PRNc", "CS"))]
        d_lo, d_hi = np.percentile(u.depth, [5, 95])
        z = xr.open_zarr(NOBAK / f"discoflow-{day}" / "ANPIX44-Bert" / "imec2.lf.zarr"); ch = np.flatnonzero((z.y.values >= d_lo) & (z.y.values <= d_hi))
        n = z.sizes["time"]; step = z.lfp.encoding["chunks"][0]; pons = np.empty(n, np.float32); cm = np.empty(n, np.float32)
        for i in range(0, n, step):
            X = z.lfp.isel(time=slice(i, i + step)).values.astype(np.float32); m = np.median(X, axis=1)
            pons[i:i + len(X)] = (X[:, ch] - m[:, None]).mean(1); cm[i:i + len(X)] = m
        np.savez(OUT / f"{stem}_pons_signal.npz", t=z.time.values, pons=pons, cm=cm, nch=len(ch))
        print(stem, "done", flush=True)


if __name__ == "__main__":
    main()
