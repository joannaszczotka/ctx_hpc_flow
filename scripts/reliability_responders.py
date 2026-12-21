"""Split-half reliability of directed weights vs distance, for co-responsive vs non-responsive pairs, evoked vs spontaneous (wake).

Responders: excitatory responders per stimulus type in wake from the Disconnection responder table (artifact-masked variant:
5 ms bins 0-250 ms vs 1 s pre-stimulus baseline, Mann-Whitney, BH-FDR, run-length filter). Per session and stimulus type
(click, flash, puff; never pooled), units >= MIN_HZ in both halves; pair class = both units responders / neither / one.
Evoked: wake trials of the stimulus (scripts/all_pairs.py blocks of 4 trials), halves = alternate blocks. Spontaneous: stimulus-
free wake windows drawn at random to the same number of trials, halves = alternate windows. Pairs binned as in
scripts/reliability_distance.py. Writes outputs/reliability_responders/bins.csv.
Process name ctxflow_relresp:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_relresp -B \\
        scripts/reliability_responders.py --workers 6 > outputs/reliability_responders/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402
from stim_modules import take_windows                                     # noqa: E402

RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "reliability_responders"
RESP = Path("/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript/Disconnection/data/processed/artifact_masked/df_responders.parquet")
MIN_HZ, EDGES = 0.5, [0, 100, 200, 400, 800, 1600, 4000]


def half_w(d, spk, ntr, sel, ia, ib, L):
    fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L], fr


def one_session(f):
    try:
        R = pd.read_parquet(RESP, columns=["subject_expt_probe", "cluster_ids", "state", "stimulus", "is_excitatory"]); R = R[R.state == "W"]
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        sep = np.array([f"{f.stem}_{p}" for p in z["units_probe"]]); cid = z["units_cluster_id"]
        probe, depth = z["units_probe"], z["units_depth"].astype(float)
        dbin = np.where(probe[ia] == probe[ib], np.digitize(np.abs(depth[ia] - depth[ib]), EDGES) - 1, -1)
        rng = np.random.default_rng(zlib.crc32(f.stem.encode())); fsel = np.flatnonzero(z["free_state"] == "W"); rows = []
        for m in ("click", "flash", "puff"):
            ssel = np.flatnonzero((z["stim_state"] == "W") & (z["stim_stimulus"] == m))
            if len(ssel) < 4: continue
            key = R[R.stimulus == m].set_index(["subject_expt_probe", "cluster_ids"]).is_excitatory
            resp = np.array([bool(key.get((s, c), False)) for s, c in zip(sep, cid)])
            cls = np.where(resp[ia] & resp[ib], "both", np.where(~resp[ia] & ~resp[ib], "neither", "one"))
            ntr_e = int(z["stim_ntr"][ssel].sum()); wsel = take_windows(z["free_ntr"], fsel, ntr_e, rng)
            for cond, dkey, spk, ntr, sel in (("evoked", "stim", z["stim_spk"], z["stim_ntr"], ssel), ("spontaneous", "free", z["free_spk"], z["free_ntr"], wsel)):
                for L in (25, 200):
                    d = z[f"{dkey}_d{L}"]
                    wo, fo = half_w(d, spk, ntr, sel[0::2], ia, ib, L); we, fe = half_w(d, spk, ntr, sel[1::2], ia, ib, L)
                    ok = (np.minimum(fo, fe)[ia] >= MIN_HZ) & (np.minimum(fo, fe)[ib] >= MIN_HZ) & np.isfinite(wo) & np.isfinite(we)
                    for b in range(-1, len(EDGES) - 1):
                        for c in ("both", "neither", "one"):
                            mm = ok & (dbin == b) & (cls == c)
                            if mm.sum() < 100: continue
                            x, y = wo[mm], we[mm]
                            rows.append(dict(session=f.stem, stimulus=m, cond=cond, L=L, trials=ntr_e, pair_class=c,
                                             dist_bin="across probes" if b < 0 else f"{EDGES[b]}-{EDGES[b + 1]}", pairs=int(mm.sum()),
                                             rel=float(np.corrcoef(x, y)[0, 1])))
        return f.stem, rows, "ok"
    except Exception:
        return f.stem, [], "ERROR " + traceback.format_exc()[-400:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz")); rows = []
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, r, msg = fu.result(); rows += r; print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "bins.csv", index=False); print("wrote", len(rows), "rows")


if __name__ == "__main__":
    main()
