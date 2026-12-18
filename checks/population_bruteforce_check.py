"""Independent check of the cohort population CCGs on real data, by brute force.

Recomputes, for one probe, the cortex x hippocampus population CCG WITHOUT the FFT and
WITHOUT the analytical jitter expectation:
  raw     histogram of spike-time differences (1 ms bins, same pseudo-trials, no
          coincidences across pseudo-trials), from the cached spike times;
  jitter  Monte Carlo PSTH-jitter: each spike redrawn inside its L-ms window with
          probability proportional to the PSTH there (Harrison & Geman 2009), K surrogates,
          their raw CCGs averaged.
Then normalises exactly as the cohort code and compares the corrected CCG and the
directed weight with outputs/cohort/<probe>_popccg.npz. The raw CCG must match exactly;
the corrected CCG must match within Monte Carlo error (shrinks as 1/sqrt(K)).

Run from the repo root:
    python checks/population_bruteforce_check.py ANPIX43-Cerebellino_discoflow-day1_imec0 --K 100
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from flowccg import data as D                                     # noqa: E402
from flowccg.population import corrected                          # noqa: E402
from flowccg.jitter_ccg import directed_weight                    # noqa: E402

T, MAXLAG, GAP = 1000, 200, 2000          # bins per pseudo-trial, kept lags, trial spacing


def global_bins(train, starts):
    """Spike times -> trial * GAP + bin, for spikes inside the pseudo-trials (same rule as bin_trials)."""
    k = np.searchsorted(starts, train, side="right") - 1
    ok = k >= 0
    k, t = k[ok], train[ok]
    rel = t - starts[k]
    ok = rel < 1.0
    b = np.minimum((rel[ok] / 0.001).astype(int), T - 1)
    return np.sort(k[ok] * GAP + b)


def diff_hist(A, B):
    """Counts of (b - a) for every spike pair with |b - a| <= MAXLAG, lags -MAXLAG..MAXLAG."""
    lo = np.searchsorted(B, A - MAXLAG, side="left")
    hi = np.searchsorted(B, A + MAXLAG, side="right")
    n = hi - lo
    tot = int(n.sum())
    out = np.zeros(2 * MAXLAG + 1)
    if tot == 0:
        return out
    within = np.arange(tot) - np.repeat(np.cumsum(n) - n, n)
    d = B[np.repeat(lo, n) + within] - np.repeat(A, n)
    return out + np.bincount(d + MAXLAG, minlength=2 * MAXLAG + 1)


def mc_jitter(G, n_tr, L, rng):
    """Monte Carlo PSTH-jitter of global bin indices G (one draw)."""
    trial, b = G // GAP, G % GAP
    psth = np.bincount(b, minlength=T).astype(float) / n_tr
    W = T // L
    pw = psth.reshape(W, L)
    cdf = np.cumsum(pw, axis=1) / np.where(pw.sum(1, keepdims=True) > 0, pw.sum(1, keepdims=True), 1)
    C = (np.arange(W)[:, None] + cdf).ravel()               # strictly within (w, w+1] per window
    w = b // L
    newb = np.searchsorted(C, w + rng.random(G.size), side="right")
    newb = np.minimum(newb, (w + 1) * L - 1)                 # guard the window's last bin
    return np.sort(trial * GAP + newb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sep")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--states", nargs="*", default=["N", "R", "W"])
    ap.add_argument("--L", nargs="*", type=int, default=[25, 200])
    a = ap.parse_args()
    z = np.load(ROOT / "outputs" / "cohort" / f"{a.sep}_popccg.npz")
    sc = np.load(ROOT / "outputs" / "cache" / f"{a.sep}_spikes.npz")
    cid = z["units_cluster_id"].astype(int)
    trains = {p: np.sort(np.concatenate([sc[f"u{c}"] for c in cid[z[f"members|{p}"]]])) for p in ("ctx", "hpc")}
    lag = z["lag_ms"].astype(int)
    rng = np.random.default_rng(1)
    for st in a.states:
        lo, hi = z[f"{st}|window_lo"], z[f"{st}|window_hi"]
        starts = np.concatenate([D.pseudo_trials([l], [h]) for l, h in zip(lo, hi)])
        GA, GB = global_bins(trains["ctx"], starts), global_bins(trains["hpc"], starts)
        k = f"{st}|ctx|hpc|"
        raw_bf = diff_hist(GA, GB)
        raw_fft = z[k + "raw"].astype(float).sum(0)
        print(f"{st}: {starts.size} pseudo-trials, {GA.size} ctx / {GB.size} hpc spikes; "
              f"raw CCG brute vs FFT: max |diff| = {np.abs(raw_bf - raw_fft).max():.3g} "
              f"(of max {raw_fft.max():.0f} counts)", flush=True)
        ntr, spa, spb = z[k + "ntr"], z[k + "spa"], z[k + "spb"]
        assert spa.sum() == GA.size and spb.sum() == GB.size, "spike counts differ from the cohort file"
        for L in a.L:
            t0 = time.time()
            jit = np.mean([diff_hist(mc_jitter(GA, starts.size, L, rng), mc_jitter(GB, starts.size, L, rng))
                           for _ in range(a.K)], axis=0)
            c_bf = corrected(raw_bf[None], jit[None], ntr.sum(keepdims=True), spa.sum(keepdims=True), spb.sum(keepdims=True))
            c_an = corrected(z[k + "raw"].astype(float), z[k + f"jit{L}"].astype(float), ntr, spa, spb)
            win = 13 if L == 25 else L // 2
            w_bf, w_an = directed_weight(c_bf, lag, win), directed_weight(c_an, lag, win)
            r = np.corrcoef(c_bf, c_an)[0, 1]
            print(f"   L={L:3d}: weight Monte Carlo {w_bf:+.4e} vs analytical {w_an:+.4e} "
                  f"(ratio {w_bf / w_an:.3f}); CCG correlation r = {r:.4f}; "
                  f"jitter-term max rel. diff {np.abs(jit - z[k + f'jit{L}'].astype(float).sum(0)).max() / jit.max():.4f}"
                  f"  [{time.time() - t0:.0f} s, K={a.K}]", flush=True)


if __name__ == "__main__":
    main()
