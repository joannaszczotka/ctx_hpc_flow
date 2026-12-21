"""Block structure of evoked vs spontaneous single-unit matrices, per session and stimulus type (wake, fast timescale).

For the Jia et al.-style example figure (evoked vs spontaneous source x target matrices). Per session and stimulus type
(click, flash, puff; never pooled), wake: units and modules from scripts/stim_modules.py (modules found on all wake trials of
the stimulus); evoked matrix = all those trials; spontaneous matrix = stimulus-free wake windows drawn at random to the same
number of 1 s trials (seed = crc32(session + stimulus)), same units. Block-structure index = share of the matrix's sum of
squares carried by the 3 x 3 module-block means (diagonal excluded), for each matrix. Writes outputs/matrix_contrast/scores.csv.
Process name ctxflow_matcontrast:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_matcontrast -B \\
        scripts/matrix_contrast.py --workers 6 > outputs/matrix_contrast/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stim_modules import matrix, take_windows                             # noqa: E402

RUN, MOD, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "stim_modules", ROOT / "outputs" / "matrix_contrast"
ORDM = {"driver": 0, "weak": 1, "driven": 2}


def bsi(M, lab):
    off = ~np.eye(len(lab), dtype=bool); B = np.zeros_like(M)
    for a in range(3):
        for b in range(3):
            ia, ib = lab == a, lab == b
            blk = np.ix_(ia, ib); m = off[blk]
            if m.any(): B[blk] = M[blk][m].mean()
    B[~off] = 0
    return float((B ** 2).sum() / max((M ** 2).sum(), 1e-300))


def one_session(sess):
    t0 = time.time()
    try:
        um = pd.read_parquet(MOD / f"{sess}.parquet"); um = um[um.state == "W"]
        if um.empty: return sess, [], "no wake modules"
        z = np.load(RUN / f"{sess}.npz"); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        dS, dF, fsel = z["stim_d25"], z["free_d25"], np.flatnonzero(z["free_state"] == "W"); rows = []
        for m in ("click", "flash", "puff"):
            q = um[um.cond == m]
            if q.empty: continue
            q = q.assign(o=q.module.map(ORDM)).sort_values(["o", "out_w"], ascending=[True, False]); u = q.unit.to_numpy(); lab = q.o.to_numpy()
            ssel = np.flatnonzero((z["stim_state"] == "W") & (z["stim_stimulus"] == m)); ntr = int(z["stim_ntr"][ssel].sum())
            Me = matrix(dS, z["stim_spk"], z["stim_ntr"], ssel, ia, ib, n)[0][np.ix_(u, u)]
            wsel = take_windows(z["free_ntr"], fsel, ntr, np.random.default_rng(zlib.crc32(f"{sess}{m}".encode())))
            Ms = matrix(dF, z["free_spk"], z["free_ntr"], wsel, ia, ib, n)[0][np.ix_(u, u)]
            rows.append(dict(session=sess, stimulus=m, units=len(u), evoked_trials=ntr, spont_trials=int(z["free_ntr"][wsel].sum()),
                             bsi_evoked=bsi(Me, lab), bsi_spont=bsi(Ms, lab), rms_evoked=float(np.sqrt((Me ** 2).mean())), rms_spont=float(np.sqrt((Ms ** 2).mean()))))
        return sess, rows, f"ok {time.time() - t0:.0f} s"
    except Exception:
        return sess, [], "ERROR " + traceback.format_exc()[-400:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = sorted(f.stem for f in MOD.glob("*.parquet") if not f.stem.endswith("_cv"))
    rows = []
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(one_session, s): s for s in sessions}
        for i, f in enumerate(as_completed(futs), 1):
            s, r, msg = f.result(); rows += r; print(time.strftime("%H:%M:%S"), f"[{i}/{len(sessions)}] {s}: {msg}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False); print("wrote", OUT / "scores.csv", len(rows), "rows")


if __name__ == "__main__":
    main()
