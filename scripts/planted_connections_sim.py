"""Planted connections: does each connection rule recover connections whose direction is known?

A synthetic population with ground truth set by hand goes through the same code as the recordings: the per-block weight terms of
scripts/all_pairs.py (block_terms, 1 ms bins, 1 s trials, PSTH-jitter of 25, 100 and 200 ms) and the two rules of
scripts/fast_edges.py (top 1 % in both halves of the blocks with the same sign, units >= 0.5 Hz; Jia et al.'s rule, units > 2 Hz and
|weight| > 1e-6).

Population: N_UNITS units with log-normal rates (median RATE_MED Hz), all modulated by one shared slow fluctuation (an
Ornstein-Uhlenbeck process, time constant TAU_MS, log-amplitude SIG) that has no direction. On a fraction PLANT of the unit pairs a
directed connection is planted: every spike of the sending unit adds, with probability p (log-uniform, P_RANGE), a spike to the
receiving unit after a lag; half the connections are fast (lag 1-4 ms) and half slow (lag around a per-connection mean of 20-50 ms,
SD 8 ms). The same population is analyzed with 2000, 600 and 150 trials (the first n), about the stimulus-free data of wake, of REM
and one stimulus condition; blocks of BLK trials.
Per seed, trial count, timescale and rule: planted connections found (either sign) and found with the correct leader, by type and
strength; unconnected pairs called connections.
Output (git-ignored): outputs/planted_sim/{pairs,summary}.parquet
Run (process name ctxflow_plantsim):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_plantsim -B scripts/planted_connections_sim.py
"""
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

os.environ["CTXFLOW_ALLPAIRS_LS"] = "25,100,200"                          # all three jitter windows in one pass
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from all_pairs import block_terms, T                                     # noqa: E402
from flowccg.jitter_ccg import WEIGHT_WIN                                # noqa: E402

OUT = ROOT / "outputs" / "planted_sim"
N_UNITS, RATE_MED, RATE_SIG, RATE_LIM = 150, 3.0, 0.9, (0.3, 30.0)
TAU_MS, SIG = 300.0, 0.4
PLANT, P_RANGE = 0.01, (0.01, 0.10)
TRIALS, BLK, SEEDS = (2000, 600, 150), 8, (1, 2, 3)
MIN_HZ, TOP_PCT, JIA_HZ, JIA_THR = 0.5, 1.0, 2.0, 1e-6                  # as scripts/fast_edges.py
LS = (25, 100, 200)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def population(seed, n_tr):
    """Spikes (units, n_tr, T) and the planted connections."""
    rng = np.random.default_rng(seed)
    rate = np.clip(RATE_MED * np.exp(RATE_SIG * rng.standard_normal(N_UNITS)), *RATE_LIM)
    nb = n_tr * T; a = np.exp(-1.0 / TAU_MS)
    x = np.empty(nb); x[0] = rng.standard_normal(); e = rng.standard_normal(nb) * np.sqrt(1 - a * a)
    for t in range(1, nb): x[t] = a * x[t - 1] + e[t]
    g = np.exp(SIG * x - SIG ** 2 / 2)
    S = np.zeros((N_UNITS, nb), dtype=bool)
    for c in range(0, nb, 200_000):
        S[:, c:c + 200_000] = rng.random((N_UNITS, min(200_000, nb - c))) < rate[:, None] * g[None, c:c + 200_000] / 1000.0
    ia, ib = np.triu_indices(N_UNITS, 1); k = rng.choice(ia.size, int(round(PLANT * ia.size)), replace=False)
    fwd = rng.random(k.size) < 0.5                                       # True: unit ia sends to unit ib
    p = np.exp(rng.uniform(np.log(P_RANGE[0]), np.log(P_RANGE[1]), k.size)); kind = np.where(np.arange(k.size) % 2 == 0, "fast", "slow")
    mu = rng.uniform(20, 50, k.size)
    base = S.copy()
    for j in range(k.size):
        src, dst = (ia[k[j]], ib[k[j]]) if fwd[j] else (ib[k[j]], ia[k[j]])
        t = np.flatnonzero(base[src]); t = t[rng.random(t.size) < p[j]]
        lag = rng.integers(1, 5, t.size) if kind[j] == "fast" else np.clip(np.rint(rng.normal(mu[j], 8, t.size)), 5, 90).astype(int)
        t = t + lag; S[dst, t[t < nb]] = True
    P = pd.DataFrame(dict(pair=k, sign=np.where(fwd, 1, -1), p=p, kind=kind, rate_a=rate[ia[k]], rate_b=rate[ib[k]]))
    return S.reshape(N_UNITS, n_tr, T), P, rate


def detect(d, spk, ntr, sel, ia, ib, L, rule):
    """scripts/fast_edges.py: weights() and detect(), for one jitter window and rule."""
    def weights(s):
        fr = spk[s].sum(0) / max(ntr[s].sum(), 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return d[s].sum(0, dtype=np.float64) / ntr[s].sum() / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L], fr
    w_all, fr = weights(sel)
    if rule == "jia":
        ok = (fr[ia] > JIA_HZ) & (fr[ib] > JIA_HZ) & np.isfinite(w_all)
        return ok & (np.abs(w_all) > JIA_THR), w_all, ok
    w_o, _ = weights(sel[1::2]); w_e, _ = weights(sel[0::2])
    ok = (fr[ia] >= MIN_HZ) & (fr[ib] >= MIN_HZ) & np.isfinite(w_o) & np.isfinite(w_e) & np.isfinite(w_all)
    to, te = np.percentile(np.abs(w_o[ok]), 100 - TOP_PCT), np.percentile(np.abs(w_e[ok]), 100 - TOP_PCT)
    return ok & (np.abs(w_o) >= to) & (np.abs(w_e) >= te) & (np.sign(w_o) == np.sign(w_e)), w_all, ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ia, ib = np.triu_indices(N_UNITS, 1); iu = (ia, ib); rows, summ = [], []
    for seed in SEEDS:
        t0 = time.time(); X, P, rate = population(seed, max(TRIALS)); log(f"seed {seed}: population ({time.time() - t0:.0f} s)")
        for n_tr in TRIALS:
            Xn = X[:, :n_tr].astype(np.uint8); psth = Xn.mean(axis=1, dtype=np.float64)
            D = {L: [] for L in LS}; spk, ntr = [], []
            for b0 in range(0, n_tr, BLK):
                dd, s = block_terms(Xn[:, b0:b0 + BLK], psth, iu)
                [D[L].append(dd[L]) for L in LS]; spk.append(s); ntr.append(min(BLK, n_tr - b0))
            spk, ntr = np.array(spk, dtype=np.float64), np.array(ntr, dtype=np.float64); sel = np.arange(len(ntr))
            planted = np.zeros(ia.size, dtype=bool); planted[P.pair] = True
            for L in LS:
                d = np.array(D[L], dtype=np.float64)
                for rule in ("top1", "jia"):
                    found, w, ok = detect(d, spk, ntr, sel, ia, ib, L, rule)
                    q = P.assign(seed=seed, n_tr=n_tr, L=L, rule=rule, eligible=ok[P.pair], found=found[P.pair],
                                 correct=found[P.pair] & (np.sign(w[P.pair]) == P.sign.to_numpy()))
                    rows.append(q)
                    summ.append(dict(seed=seed, n_tr=n_tr, L=L, rule=rule, n_pairs=ia.size, n_planted=int(planted.sum()), n_found=int(found.sum()),
                                     n_found_planted=int((found & planted).sum()), n_false=int((found & ~planted).sum()),
                                     n_unconnected=int((~planted).sum()), n_eligible=int(ok.sum())))
            log(f"seed {seed}, {n_tr} trials done ({time.time() - t0:.0f} s)")
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "pairs.parquet", index=False)
    S = pd.DataFrame(summ); S.to_parquet(OUT / "summary.parquet", index=False)
    g = pd.concat(rows).groupby(["rule", "L", "n_tr", "kind"])[["found", "correct"]].mean().unstack("kind")
    print(g.round(2).to_string()); print(S.groupby(["rule", "L", "n_tr"])[["n_found", "n_found_planted", "n_false"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
