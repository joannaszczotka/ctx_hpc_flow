"""One probe against all the others: the directed weight of every pair, per state, as a matrix.

The summaries elsewhere in the repo reduce the directed jitter-corrected weights to region pairs or to a single ranking. This
writes them unreduced for one session, so that the driver / driven structure can be looked at pair by pair: the units of one
SOURCE probe as rows, the units of every other probe as columns, one matrix per state.

The weight is scripts/all_pairs.py's, rebuilt from the stored sums exactly as scripts/connectome_flow.py does it: the summed
correlogram difference over the stimulus-free blocks of the state, divided by the total trial time, by the square root of the two
units' firing rates and by the width of the weight window. M[i, j] > 0 means unit i fires BEFORE unit j, so a red row is a unit
that leads the targets and a blue row is one that follows them. Units below MIN_HZ in a state are dropped from that state.
Rows and columns are ordered by probe, then by region, then by depth, and the region boundaries are written alongside so the
matrix can be labelled.
Output (git-ignored): outputs/pair_matrix_example/<session>_<source probe>_L<jitter>.npz
Run: NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_pmx -B scripts/pair_matrix_example.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg.jitter_ccg import WEIGHT_WIN                                 # noqa: E402

SESSION, SOURCE_PROBE, LAGS = "ANPIX33-Arvid_discoflow-day2", "imec0", (200, 25)
RUN, SR, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster", ROOT / "outputs" / "pair_matrix_example"
MIN_HZ, STATES = 1.0, ("W", "N", "R")


def main():
    z = np.load(RUN / f"{SESSION}.npz")
    n = len(z["units_probe"]); probes = z["units_probe"].astype(str)
    st_b = z["free_state"].astype(str); spk = z["free_spk"].astype(np.float64); ntr = z["free_ntr"].astype(np.float64)
    U_ = pd.read_parquet(SR / f"{SESSION}_units.parquet")
    reg, div = U_.region.to_numpy().astype(str), U_.division.to_numpy().astype(str)
    depth = z["units_depth"].astype(float)
    ia, ib = np.triu_indices(n, 1)
    order = np.lexsort((depth, reg, probes))                               # probe, then region, then depth
    src_all = order[probes[order] == SOURCE_PROBE]
    tgt_all = order[probes[order] != SOURCE_PROBE]
    OUT.mkdir(parents=True, exist_ok=True)
    for L in LAGS:
        d = z[f"free_d{L}"]
        out = dict(session=SESSION, source_probe=SOURCE_PROBE, jitter_ms=L)
        for stt in STATES:
            sel = st_b == stt
            T = ntr[sel].sum()
            if T <= 0: continue
            fr = spk[sel].sum(0) / T
            with np.errstate(divide="ignore", invalid="ignore"):
                w = d[sel].sum(0, dtype=np.float64) / T / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
            M = np.zeros((n, n)); M[ia, ib] = np.nan_to_num(w); M[ib, ia] = -M[ia, ib]
            ok = fr >= MIN_HZ
            src = np.array([u for u in src_all if ok[u]]); tgt = np.array([u for u in tgt_all if ok[u]])
            out[f"{stt}_M"] = M[np.ix_(src, tgt)].astype(np.float32)
            out[f"{stt}_src_region"] = reg[src]; out[f"{stt}_src_probe"] = probes[src]
            out[f"{stt}_tgt_region"] = reg[tgt]; out[f"{stt}_tgt_probe"] = probes[tgt]
            out[f"{stt}_src_div"] = div[src]; out[f"{stt}_tgt_div"] = div[tgt]
            print(f"  L={L} {stt}: {len(src)} source x {len(tgt)} target units, "
                  f"{int(sel.sum())} blocks, |w| median {np.median(np.abs(out[f'{stt}_M'])):.3g}", flush=True)
        f = OUT / f"{SESSION}_{SOURCE_PROBE}_L{L}.npz"
        np.savez_compressed(f, **out); print("wrote", f, flush=True)
        del d


if __name__ == "__main__":
    main()
