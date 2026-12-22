"""Which measures can detect discrete pattern updating at all, at the unit counts and rates we actually have?

Several measures of "how long a population pattern lasts" have been tried on this data and disagreed. Before any of them is
believed about a state, each has to be shown to recover a cycle that is known to be there, and to stay silent when one is not.
This builds synthetic populations whose ground truth is set by hand and runs every candidate on them.

Three generators, all with the same per-unit firing rates, the same slow per-unit drift (TAU_DRIFT) and the same binning as the
real analyses, differing only in how the pattern evolves:
  discrete    one pattern vector is held for HOLD_MS (jittered by HOLD_JIT), then replaced by an independent one
  drift       the pattern rotates continuously at a rate chosen to give the same similarity at HOLD_MS as the discrete one,
              so the two are matched on average similarity and differ only in whether the change is abrupt
  none        no pattern at all, only the per-unit rates and drift - what every measure must return nothing on
Candidates, each applied identically to all three:
  hold            mean cosine between population vectors LAG apart
  hold_excess     the same minus the per-unit circularly shifted version
  halves          agreement between disjoint halves of the units about when the pattern is stable
  adjacent_var    variance of the bin-to-bin cosine: abrupt switches make it bimodal, drift does not
  dwell           the segmentation of scripts/pattern_dwell.py, at a threshold calibrated on the shifted data
A measure passes if it separates discrete from drift AND is near zero on none. Reported as the value against lag for each
generator, and as the lag it would report as the cycle.
Output (git-ignored): outputs/update_measure_validation/results.parquet
Run: NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_uval -B scripts/update_measure_validation.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pattern_dwell import unitise                                         # noqa: E402

OUT = ROOT / "outputs" / "update_measure_validation"
BIN_MS, DUR_S, N_UNITS, RATE_HZ = 25, 1200.0, 100, 5.0
HOLD_MS, HOLD_JIT, DEPTH, TAU_DRIFT_S = 100.0, 0.3, 0.55, 8.0
LAGS = np.arange(1, 17)
REPS = 6


def generate(kind, rng):
    """Counts of N_UNITS over DUR_S in BIN_MS bins, with the pattern evolving as `kind` says."""
    nb = int(DUR_S * 1000 / BIN_MS)
    drift = np.exp(np.cumsum(rng.normal(0, 1, (N_UNITS, nb)), axis=1) * np.sqrt(BIN_MS / 1000 / TAU_DRIFT_S) * 0.5)
    drift /= drift.mean(1, keepdims=True)                                  # slow per-unit rate wander, mean 1
    if kind == "none":
        G = np.zeros((N_UNITS, nb))
    elif kind == "discrete":
        G = np.zeros((N_UNITS, nb)); t = 0
        while t < nb:
            L = max(1, int(round(rng.normal(HOLD_MS, HOLD_MS * HOLD_JIT) / BIN_MS)))
            G[:, t:t + L] = rng.normal(0, 1, (N_UNITS, 1))
            t += L
    else:                                                                  # a continuous rotation, matched at HOLD_MS
        k = int(round(HOLD_MS / BIN_MS)); a = 0.5 ** (1.0 / k)             # correlation a^lag, = 0.5 at HOLD_MS
        G = np.zeros((N_UNITS, nb)); G[:, 0] = rng.normal(0, 1, N_UNITS)
        for t in range(1, nb):
            G[:, t] = a * G[:, t - 1] + np.sqrt(1 - a * a) * rng.normal(0, 1, N_UNITS)
    lam = RATE_HZ * BIN_MS / 1000 * drift * np.exp(DEPTH * G - DEPTH ** 2 / 2)
    return rng.poisson(np.clip(lam, 1e-6, None)).astype(float), np.arange(nb)


def prep(X, rng):
    sd = np.maximum(X.std(1), 1e-9)
    Z = (X - X.mean(1, keepdims=True)) / sd[:, None]
    Zs = np.stack([np.roll(Z[i], int(rng.integers(Z.shape[1]))) for i in range(Z.shape[0])])
    return Z, Zs


def measures(Z, Zs, rng):
    U, Us = unitise(Z - Z.mean(0, keepdims=True)), unitise(Zs - Zs.mean(0, keepdims=True))
    out = {}
    for L in LAGS:
        out[("hold", L)] = float((U[:, L:] * U[:, :-L]).sum(0).mean())
        out[("hold_excess", L)] = out[("hold", L)] - float((Us[:, L:] * Us[:, :-L]).sum(0).mean())
    # The halves must be demeaned SEPARATELY. Removing the mean over all units first puts a term common to every unit into
    # each of them, so the halves stop being disjoint and agree even when there is no pattern at all.
    h = rng.permutation(Z.shape[0]); A, B = h[: len(h) // 2], h[len(h) // 2:]
    dm = lambda M: unitise(M - M.mean(0, keepdims=True))
    UA, UB = dm(Z[A]), dm(Z[B]); SA, SB = dm(Zs[A]), dm(Zs[B])
    for L in LAGS:
        sa = (UA[:, L:] * UA[:, :-L]).sum(0); sb = (UB[:, L:] * UB[:, :-L]).sum(0)
        ta = (SA[:, L:] * SA[:, :-L]).sum(0); tb = (SB[:, L:] * SB[:, :-L]).sum(0)
        out[("halves", L)] = float(np.corrcoef(sa, sb)[0, 1])
        out[("halves_shuf", L)] = float(np.corrcoef(ta, tb)[0, 1])
    adj = (U[:, 1:] * U[:, :-1]).sum(0)
    out[("adjacent_var", 1)] = float(adj.var())
    out[("adjacent_var_shuf", 1)] = float((Us[:, 1:] * Us[:, :-1]).sum(0).var())
    return out


def main():
    rng = np.random.default_rng(3)
    rows = []
    for rep in range(REPS):
        for kind in ("discrete", "drift", "none"):
            X, _ = generate(kind, rng)
            Z, Zs = prep(X, rng)
            for (m, L), v in measures(Z, Zs, rng).items():
                rows.append(dict(rep=rep, generator=kind, measure=m, lag_ms=float(L * BIN_MS), value=v))
        print(f"  rep {rep + 1}/{REPS} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_parquet(OUT / "results.parquet", index=False)
    print(f"\nground truth: a pattern held for {HOLD_MS:.0f} ms, {N_UNITS} units at {RATE_HZ} Hz, {BIN_MS} ms bins, {DUR_S:.0f} s\n")
    for m in ("hold", "hold_excess", "halves", "halves_shuf"):
        t = df[df.measure == m].pivot_table(index="lag_ms", columns="generator", values="value")
        print(f"=== {m} ===")
        print(t.reindex([25., 50., 75., 100., 150., 200., 300., 400.]).round(4).to_string())
        if "discrete" in t and "drift" in t:
            d = (t["discrete"] - t["drift"]).abs()
            print(f"   largest discrete-vs-drift difference {d.max():.4f} at {d.idxmax():.0f} ms;"
                  f" on 'none' the measure sits at {t['none'].abs().max():.4f}\n")
    a = df[df.measure.isin(["adjacent_var", "adjacent_var_shuf"])].pivot_table(index="measure", columns="generator", values="value")
    print("=== adjacent_var (variance of the bin-to-bin cosine) ===")
    print(a.round(5).to_string())


if __name__ == "__main__":
    main()
