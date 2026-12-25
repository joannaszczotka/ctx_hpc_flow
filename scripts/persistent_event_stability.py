"""Pattern stability inside persistent endogenous events.

Populations: those of `scripts/detect_endogenous_events.py` (one cortical area on one probe, units >= 1 Hz in wake and REM, >= 8
units). Continuous stimulus-free stretches of each state (W, N, R; between same-state stimuli, 2 s margins; NREM with its DOWN
states). Population signal as the detector's (mean over units of rate minus the unit's state mean, divided by the population mean
rate) with SG_P x 10 ms Gaussian smoothing; persistent event = a stretch above the PCT_P percentile of the same signal with each unit
circularly shifted, lasting >= MIN_DUR bins, gaps < MERGE bins merged (as in notebooks/endogenous_event_definitions.ipynb).

Pattern: each unit's rate (10 ms bins, SG_R x 10 ms Gaussian) minus its own mean in the BASE_MS before the onset. Template = the mean
pattern over the first TMPL_MS of the event. Retention = cosine between the template and the pattern at each lag in LAGS_MS after the
onset (only while the event lasts), and the mean cosine over the event from TMPL_MS to its offset. Floor = the same cosine with unit
identity permuted in the template (mean of N_PERM permutations). Random moments: as many onsets per state as events, drawn uniformly
from the same stretches, outside events, measured identically (no duration condition; the lag cosines at every lag).
Output (git-ignored): outputs/persistent_event_stability/<session>.parquet, one row per event or random moment.
Process name ctxflow_pstab:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_pstab -B \\
        scripts/persistent_event_stability.py --workers 4 > outputs/persistent_event_stability/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from spont_cosine import smooth                                           # noqa: E402

OUT, EV = ROOT / "outputs" / "persistent_event_stability", ROOT / "outputs" / "endogenous_events_all"
BIN, SG_P, PCT_P, MIN_DUR, MERGE, SG_R = 0.010, 5.0, 99.0, 20, 5, 2.0
BASE_MS, TMPL_MS, LAGS_MS, N_PERM = 200, 100, (100, 200, 300, 400), 20


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def one_session(stem):
    t0 = time.time()
    try:
        import all_pairs as AP
        s, e = stem.split("_"); U = pd.read_parquet(EV / f"{stem}_units.parquet"); U = U[U.role == "all"]
        ti = D.trial_info(s, e); rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        nb, nt, lags = int(BASE_MS / 10), int(TMPL_MS / 10), [int(l / 10) for l in LAGS_MS]
        for (rg, pr), u in U.groupby(["region", "probe"]):
            sp = AP.spikes_for(s, e, pr, u.cluster_id.tolist()); trains = [np.asarray(sp[int(c)], float) for c in u.cluster_id]
            n_u = len(trains); perms = [rng.permutation(n_u) for _ in range(N_PERM)]
            for st in "WNR":
                lo, hi = D.state_windows(ti, st)
                if not len(lo):
                    continue
                X = [np.stack([np.histogram(t, bins=np.arange(l, h + BIN / 2, BIN))[0] for t in trains]).astype(float) for l, h in zip(lo, hi)]
                mean = np.concatenate(X, 1).mean(1, keepdims=True); mr = max(float(mean.mean()), 1e-12)
                Sp = [smooth(x, SG_P) for x in X]; cp = [((q - mean).mean(0) / mr) for q in Sp]
                A = np.concatenate(Sp, 1) - mean; n = A.shape[1]
                thr = float(np.percentile(np.stack([np.roll(a, int(rng.integers(n))) for a in A]).mean(0) / mr, PCT_P))
                Rr = [smooth(x, SG_R) / BIN for x in X]                     # Hz
                ev, free = [], []
                for w, c in enumerate(cp):
                    above = c > thr; k = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
                    merged = []
                    for a, b in zip(k[::2], k[1::2]):
                        if merged and a - merged[-1][1] < MERGE: merged[-1][1] = b
                        else: merged.append([a, b])
                    inside = np.zeros(len(c), bool)
                    for a, b in merged:
                        inside[max(a - nb, 0):b] = True
                        if b - a >= MIN_DUR and a >= nb: ev.append((w, a, b))
                    ok = np.flatnonzero(~inside); ok = ok[(ok >= nb) & (ok < len(c) - lags[-1] - 1)]
                    free += [(w, int(i)) for i in ok]
                if not ev or not free:
                    continue
                pick = rng.choice(len(free), size=min(len(ev), len(free)), replace=False)
                moments = [("event", w, a, b) for w, a, b in ev] + [("random", free[i][0], free[i][1], None) for i in pick]
                for kind, w, a, b in moments:
                    R = Rr[w]; base = R[:, a - nb:a].mean(1)
                    if a + nt > R.shape[1]:
                        continue
                    tmpl = R[:, a:a + nt].mean(1) - base
                    rec = dict(session=stem, mouse=s, region=rg, probe=pr, state=st, kind=kind, n_units=n_u, onset=lo[w] + a * BIN,
                               dur_ms=(b - a) * 10 if b is not None else np.nan, tmpl_norm=float(np.linalg.norm(tmpl)))
                    end = b if b is not None else min(a + lags[-1] + 1, R.shape[1])
                    for L, l in zip(LAGS_MS, lags):
                        if a + l < end and a + l < R.shape[1]:
                            v = R[:, a + l] - base
                            rec[f"cos_{L}"] = cosine(tmpl, v); rec[f"floor_{L}"] = float(np.nanmean([cosine(tmpl[p], v) for p in perms]))
                    if end - (a + nt) >= 3:
                        cs = [cosine(tmpl, R[:, j] - base) for j in range(a + nt, end)]
                        rec["cos_within"] = float(np.nanmean(cs))
                    rows.append(rec)
        if not rows:
            return stem, "no events"
        OUT.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        ne = df[df.kind == "event"].groupby("state").size().to_dict()
        return stem, f"ok ({df.region.nunique()} populations, events {ne}, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.name.replace("_units.parquet", "") for f in sorted(EV.glob("*_units.parquet")) if a.only in f.name]
    stems = [x for x in stems if not (OUT / f"{x}.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
