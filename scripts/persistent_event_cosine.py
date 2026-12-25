"""Pattern retention of every persistent endogenous event and matched random moment (outputs/persistent_events/).

For each event or control of a population: each unit's rate (10 ms bins, SG_R x 10 ms Gaussian, in Hz, from the spikes in a padded
window around the moment) minus its own mean in the BASE_MS before the onset. Template = the mean over the first TMPL_MS after the
onset. Retention = the cosine between the template and the pattern LAGS_MS after the onset (for events only while the event lasts;
for controls at every lag), and for events the mean cosine from TMPL_MS to the offset. Floor = the same cosine with unit identity
permuted in the template (mean of N_PERM permutations, the same ones for every moment of a population). As
`scripts/persistent_event_stability.py`, on the final event set.
Output (git-ignored): outputs/persistent_events/<session>_cosine.parquet, keyed by region, probe, state, kind, onset.
Process name ctxflow_pcos:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_pcos -B \\
        scripts/persistent_event_cosine.py --workers 4 > outputs/persistent_events/cosine.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from spont_cosine import smooth                                           # noqa: E402

PE, EV = ROOT / "outputs" / "persistent_events", ROOT / "outputs" / "endogenous_events_all"
BIN, SG_R, BASE_MS, TMPL_MS, LAGS_MS, N_PERM, PAD_MS = 0.010, 2.0, 200, 100, (100, 200, 300, 400), 20, 100


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def one_session(stem):
    t0 = time.time()
    try:
        import all_pairs as AP
        s, e = stem.split("_"); P = pd.read_parquet(PE / f"{stem}.parquet")
        U = pd.read_parquet(EV / f"{stem}_units.parquet"); U = U[U.role == "all"]
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        nb, nt, lags, pad = int(BASE_MS / 10), int(TMPL_MS / 10), [int(l / 10) for l in LAGS_MS], int(PAD_MS / 10)
        for (rg, pr), g in P.groupby(["region", "probe"]):
            u = U[(U.region == rg) & (U.probe == pr)]
            sp = AP.spikes_for(s, e, pr, u.cluster_id.tolist()); trains = [np.asarray(sp[int(c)], float) for c in u.cluster_id]
            perms = [rng.permutation(len(trains)) for _ in range(N_PERM)]
            for r in g.itertuples():
                end_ms = (r.dur_ms if r.kind == "event" else LAGS_MS[-1] + 10)
                a = r.onset - (BASE_MS + PAD_MS) / 1000; b = r.onset + (end_ms + PAD_MS) / 1000
                edges = np.arange(a, b + BIN / 2, BIN)
                X = np.stack([np.histogram(t[(t >= a) & (t < b)], bins=edges)[0] for t in trains]).astype(float)
                R = smooth(X, SG_R) / BIN; o = pad + nb                        # onset bin
                base = R[:, o - nb:o].mean(1); tmpl = R[:, o:o + nt].mean(1) - base; end = o + int(end_ms / 10)
                rec = dict(region=rg, probe=pr, state=r.state, kind=r.kind, onset=r.onset, tmpl_norm=float(np.linalg.norm(tmpl)))
                for L, l in zip(LAGS_MS, lags):
                    if o + l < end:
                        v = R[:, o + l] - base
                        rec[f"cos_{L}"] = cosine(tmpl, v); rec[f"floor_{L}"] = float(np.nanmean([cosine(tmpl[p], v) for p in perms]))
                if r.kind == "event" and end - (o + nt) >= 3:
                    rec["cos_within"] = float(np.nanmean([cosine(tmpl, R[:, j] - base) for j in range(o + nt, end)]))
                rows.append(rec)
        df = pd.DataFrame(rows); tmp = PE / f".tmp_{stem}_cosine.parquet"; df.to_parquet(tmp, index=False); tmp.rename(PE / f"{stem}_cosine.parquet")
        return stem, f"ok ({len(df)} moments, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if not (PE / f"{x}_cosine.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
