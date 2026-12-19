"""Direction check on putative monosynaptic pairs.

Within each probe, every pair of units in the same region group (cortex x cortex, hippocampus x hippocampus)
whose depths differ by <= MAX_UM, both > 1 Hz. Jitter-corrected CCG (25 ms PSTH-jitter, Jia et al.'s
estimator) on the stimulus-free pseudo-trials of wake and NREM (each state jitter-corrected on its own,
then averaged weighted by trials), lags -25..25 ms. A pair is a putative monosynaptic connection if the
corrected CCG has a sharp positive peak at 1..4 ms on one side: peak / SD(|lag| 10..25 ms) >= Z_MIN and the
mirror bin on the other side < MIRROR_MAX x peak. The leading unit (the one whose spike comes first) is the
putative presynaptic cell. Cell type from the sorting's waveform trough-to-peak time: narrow (< NARROW_MS,
putative interneuron) or broad (putative pyramidal). Excitatory connections run mostly broad -> narrow, so
the leader should mostly be broad. Also stored: Jia's directed weight (+-13 ms), to check its sign agrees
with the leader.

Output (git-ignored): outputs/direction/mono_pairs.csv (one row per detected pair) and
outputs/direction/mono_units.csv (cell type per unit).
Run (process name ctxflow_mono): nice -n 19 outputs/bin/ctxflow_mono -B scripts/mono_pairs.py --workers 3
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg.jitter_ccg import MultiCCGAccumulator, directed_weight   # noqa: E402

L, KEEP, CHUNK = 25, 25, 64
MAX_UM, MIN_FR = 300.0, 1.0
Z_MIN, MIRROR_MAX, NARROW_MS = 6.0, 0.5, 0.4
OUT = ROOT / "outputs" / "direction"
CACHE = ROOT / "outputs" / "cache"


def waveform_props(s, e, p):
    import wisc_ecephys_tools as wet
    from ecephys.wne.sglx.utils import load_singleprobe_sorting
    s3 = wet.get_sglx_project("shared")
    sk = load_singleprobe_sorting(sglxSortingProject=s3, sglxSubject=wet.get_sglx_subject(s), experiment=e, probe=p,
                                  alias="full", sorting="sorting", postprocessing="postpro", wneAnatomyProject=s3,
                                  allow_no_sync_file=True)
    pr = sk.properties
    return pr.set_index("cluster_id")[["peak_to_valley", "half_width"]]


def one_probe(sep):
    t0 = time.time()
    s, e, p = sep.split("_")
    try:
        u = D.probe_units(s, e, p)
        u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
        z = np.load(CACHE / f"{sep}_spikes.npz")
        have = set(int(c) for c in z["cluster_id"])
        u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
        wp = waveform_props(s, e, p)
        u["ptv_ms"] = [float(wp.loc[c, "peak_to_valley"]) * 1000 if c in wp.index else np.nan for c in u.cluster_id]
        u["type"] = np.where(u.ptv_ms < NARROW_MS, "narrow", np.where(u.ptv_ms >= NARROW_MS, "broad", "?"))
        spikes = [z[f"u{int(c)}"] for c in u.cluster_id]
        ti = D.trial_info(s, e)
        acc_ccg, ntot = 0.0, 0
        for st in ("W", "N"):
            starts = D.pseudo_trials(*D.state_windows(ti, st))
            if starts.size < 120:
                continue
            X = D.bin_trials(spikes, starts)
            a = MultiCCGAccumulator(X.mean(axis=1, dtype=float), X.mean(axis=1, dtype=float), (L,), KEEP)
            for i in range(0, starts.size, CHUNK):
                a.add(X[:, i:i + CHUNK], X[:, i:i + CHUNK])
            r = a.result()
            acc_ccg = acc_ccg + np.nan_to_num(r[L]) * starts.size
            ntot += starts.size
            lag = r["lag"]
            del X
        if ntot == 0:
            return sep, "no trials", [], u.assign(sep=sep)
        C = acc_ccg / ntot
        spk_rate = np.array([sp.size for sp in spikes], float)
        dur = float(spikes and max(sp.max() for sp in spikes if sp.size) - min(sp.min() for sp in spikes if sp.size))
        frate = spk_rate / max(dur, 1.0)
        W = directed_weight(C, lag, 13)
        g, dep = u.group.to_numpy(), u.depth.to_numpy()
        pos = (lag >= 1) & (lag <= 4); neg = (lag <= -1) & (lag >= -4); flank = np.abs(lag) >= 10
        rows = []
        n = len(u)
        for i in range(n):
            for j in range(i + 1, n):
                if g[i] != g[j] or abs(dep[i] - dep[j]) > MAX_UM or frate[i] < MIN_FR or frate[j] < MIN_FR:
                    continue
                c = C[i, j]
                sd = c[flank].std()
                if not sd > 0:
                    continue
                kp, kn = np.argmax(c[pos]), np.argmax(c[neg])
                vp, vn = c[pos][kp], c[neg][kn]
                lp, ln = lag[pos][kp], lag[neg][kn]
                if vp >= vn:
                    pk, pl, mirror = vp, lp, c[lag == -lp][0]
                else:
                    pk, pl, mirror = vn, ln, c[lag == -ln][0]
                zpk = pk / sd
                if zpk < Z_MIN or mirror > MIRROR_MAX * pk:
                    continue
                lead, foll = (i, j) if pl > 0 else (j, i)
                rows.append(dict(sep=sep, subject=s, group=g[i], lead=int(u.cluster_id[lead]), follow=int(u.cluster_id[foll]),
                                 lead_type=u.type[lead], follow_type=u.type[foll], lead_region=u.region_base[lead],
                                 follow_region=u.region_base[foll], lead_hist=u.histology[lead], follow_hist=u.histology[foll],
                                 peak_lag=int(abs(pl)), peak_z=float(zpk), dist=float(abs(dep[i] - dep[j])),
                                 w_lead_to_follow=float(W[lead, foll]), fr_lead=float(frate[lead]), fr_follow=float(frate[foll])))
        return sep, f"ok ({len(rows)} pairs, {time.time() - t0:.0f} s)", rows, u.assign(sep=sep)
    except Exception as ex:
        return sep, f"error: {ex!r} {traceback.format_exc(limit=2)}", [], pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    seps = man[man.status == "ok"].sep.tolist()
    R, U = [], []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_probe, sp) for sp in seps]
        for k, f in enumerate(as_completed(futs), 1):
            sep, status, rows, units = f.result()
            R += rows
            if len(units):
                U.append(units)
            print(time.strftime("%H:%M:%S"), f"[{k}/{len(seps)}] {sep}: {status[:150]}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(R).to_csv(OUT / "mono_pairs.csv", index=False)
    pd.concat(U, ignore_index=True).to_csv(OUT / "mono_units.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
