"""Cortex x hippocampus pairs ACROSS probes (simultaneously recorded), Jia et al.'s estimator.
Default: retrosplenial units only (--areas RSP); --areas nonRSP / all for the other cortical areas.

Same-probe pairs sample mostly RSP x CA1. Here every RSP unit is paired with every hippocampal unit on
the OTHER probes of the same session (stimulus-free 1 s pseudo-trials per state, as the cohort runs),
25 ms and 200 ms PSTH-jitter, directed weight over +-13 / +-100 ms, odd / even trials for split-half
reliability. Positive = RSP leads.

Clock check per probe pair: the raw population CCG (all units of probe A x all units of probe B, NREM
pseudo-trials, 1 ms bins, +-20 ms) should peak at 0 ms. Stored per probe pair: peak lag and the asymmetry
(C(+1) - C(-1)) / (C(+1) + C(-1)), next to the same numbers for each probe against itself split in two
halves by depth (a same-clock reference).

Outputs (git-ignored) in outputs/xprobe/: pairs.csv (one row per unit pair x state), clock.csv.
Run (process name ctxflow_xprobe):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nohup nice -n 19 ionice -c3 \\
        outputs/bin/ctxflow_xprobe -B scripts/cross_probe_rsp.py --workers 3 > outputs/xprobe/run.log 2>&1 &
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

STATES = ["W", "N", "R"]
LS, WIN, KEEP, CHUNK = (25, 200), {25: 13, 200: 100}, 100, 128
OUT = ROOT / "outputs" / "xprobe"
CACHE = ROOT / "outputs" / "cache"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def run(Xa, Xb, tr):
    acc = MultiCCGAccumulator(Xa[:, tr].mean(axis=1, dtype=float), Xb[:, tr].mean(axis=1, dtype=float), LS, KEEP)
    for i in range(0, tr.size, CHUNK):
        t = tr[i:i + CHUNK]
        acc.add(Xa[:, t], Xb[:, t])
    return acc.result()


def pop_peak(xa, xb, keep=20):
    """Raw population CCG of two summed trains (trials x T): peak lag in +-keep ms and +-1 ms asymmetry."""
    T = xa.shape[1]
    nfft = int(2 ** np.ceil(np.log2(2 * T - 1)))
    c = np.fft.irfft(np.sum(np.conj(np.fft.rfft(xa, nfft)) * np.fft.rfft(xb, nfft), axis=0), nfft)
    lag = np.r_[np.arange(0, T), np.arange(-(nfft - T), 0)]
    sel = np.abs(lag) <= keep
    lg, cc = lag[sel], c[sel]
    o = np.argsort(lg); lg, cc = lg[o], cc[o]
    p1, m1 = cc[lg == 1][0], cc[lg == -1][0]
    return int(lg[np.argmax(cc)]), float((p1 - m1) / (p1 + m1)) if (p1 + m1) > 0 else np.nan


def one_session(s, e, probes, areas="RSP"):
    t0 = time.time()
    pair_rows, clock_rows = [], []
    try:
        U, S = {}, {}
        for p in probes:
            u = D.probe_units(s, e, p)
            u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
            z = np.load(CACHE / f"{s}_{e}_{p}_spikes.npz")
            have = set(int(c) for c in z["cluster_id"])
            u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
            U[p], S[p] = u, [z[f"u{int(c)}"] for c in u.cluster_id]
        ti = D.trial_info(s, e)
        # clock check on NREM pseudo-trials
        starts = D.pseudo_trials(*D.state_windows(ti, "N"))
        if starts.size >= 120:
            pop = {p: D.bin_trials([np.sort(np.concatenate(S[p]))], starts, dtype=np.float32)[0] for p in probes if S[p]}
            for p in pop:
                u = U[p]; o = np.argsort(u.depth.to_numpy()); half = len(o) // 2
                if half >= 5:
                    a = D.bin_trials([np.sort(np.concatenate([S[p][i] for i in o[:half]]))], starts, dtype=np.float32)[0]
                    b = D.bin_trials([np.sort(np.concatenate([S[p][i] for i in o[half:]]))], starts, dtype=np.float32)[0]
                    pk, asym = pop_peak(a, b)
                    clock_rows.append(dict(subject=s, experiment=e, probe_a=p, probe_b=p, same=True, peak_lag=pk, asym1=asym))
            for i, pa in enumerate(pop):
                for pb in list(pop)[i + 1:]:
                    pk, asym = pop_peak(pop[pa], pop[pb])
                    clock_rows.append(dict(subject=s, experiment=e, probe_a=pa, probe_b=pb, same=False, peak_lag=pk, asym1=asym))
        # RSP (probe A) x hippocampus (probe B != A)
        for pa in probes:
            ua = U[pa]
            is_rsp = ua.region_base.astype(str).str.startswith("RSP").to_numpy()
            sel = {"RSP": is_rsp, "nonRSP": ~is_rsp, "all": np.ones(len(ua), bool)}[areas]
            ia = np.flatnonzero((ua.group == "ctx").to_numpy() & sel)
            if ia.size == 0:
                continue
            for pb in probes:
                if pb == pa:
                    continue
                ub = U[pb]; ib = np.flatnonzero((ub.group == "hpc").to_numpy())
                if ib.size == 0:
                    continue
                for st in STATES:
                    starts = D.pseudo_trials(*D.state_windows(ti, st))
                    if starts.size < 120:
                        continue
                    Xa = D.bin_trials([S[pa][i] for i in ia], starts)
                    Xb = D.bin_trials([S[pb][j] for j in ib], starts)
                    n = starts.size
                    full = run(Xa, Xb, np.arange(n))
                    halves = {h: run(Xa, Xb, tr) for h, tr in (("odd", np.arange(1, n, 2)), ("even", np.arange(0, n, 2)))}
                    w = {L: directed_weight(full[L], full["lag"], WIN[L]) for L in LS}
                    wo = directed_weight(halves["odd"][25], full["lag"], 13); we = directed_weight(halves["even"][25], full["lag"], 13)
                    fa, fb = Xa.sum(axis=(1, 2)) / n, Xb.sum(axis=(1, 2)) / n
                    for x, i in enumerate(ia):
                        for y, j in enumerate(ib):
                            pair_rows.append(dict(subject=s, experiment=e, probe_rsp=pa, probe_hpc=pb, state=st,
                                                  rsp=int(ua.cluster_id[i]), rsp_hist=ua.histology[i], ctx_area=ua.region_base[i],
                                                  hpc=int(ub.cluster_id[j]),
                                                  hpc_hist=ub.histology[j], fr_rsp=float(fa[x]), fr_hpc=float(fb[y]), n_trials=n,
                                                  w25=float(w[25][x, y]), w25_odd=float(wo[x, y]), w25_even=float(we[x, y]),
                                                  w200=float(w[200][x, y])))
                    del Xa, Xb
        status = f"ok ({len(pair_rows)} pair-states, {time.time() - t0:.0f} s)"
    except Exception as ex:
        status = f"error: {ex!r} {traceback.format_exc(limit=2)}"
    return s, e, status, pair_rows, clock_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--areas", default="RSP", choices=["RSP", "nonRSP", "all"],
                    help="cortical units used: retrosplenial only (default), all other areas, or all")
    a = ap.parse_args()
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"]
    jobs = [(s, e, list(g.probe)) for (s, e), g in man.groupby(["subject", "experiment"]) if len(g) >= 2]
    log(f"{len(jobs)} sessions with >= 2 cohort probes")
    P, C = [], []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(one_session, *j, a.areas) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            s, e, status, pr, cr = f.result()
            P += pr; C += cr
            log(f"[{k}/{len(jobs)}] {s} {e}: {status[:160]}")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if a.areas == "RSP" else f"_{a.areas}"
    pd.DataFrame(P).to_csv(OUT / f"pairs{tag}.csv", index=False)
    pd.DataFrame(C).to_csv(OUT / f"clock{tag}.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
