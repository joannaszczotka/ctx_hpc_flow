"""flowccg.jitter_ccg against the upstream code (with its one-line fix) on synthetic spikes.

Run from the repo root:
    python -I checks/test_jitter_ccg.py upstream/modular_network/code
Checks: (1) same jitter expectation as upstream jitter(); (2) same jitter-corrected CCG
as upstream get_ccgjitter (fixed), up to the documented lag flip; (3) a planted
"a leads b by 5 ms" gives a peak at +5 ms and a positive weight; (4) chunked
accumulation equals one-shot.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True        # keep the upstream submodule clean
sys.path.insert(0, sys.argv[1])
from flowccg.jitter_ccg import (jitter_expectation, jitter_corrected_ccg, directed_weight,
                                CCGAccumulator, lags)
import ccg as up
from jitter_python import jitter as up_jitter

def up_jit(X, L):
    """upstream jitter() on trials x time. Its single-condition branch calls np.reshape
    with a broken signature, so feed two identical conditions and keep one."""
    return up_jitter(np.stack([X.T, X.T], axis=2).copy(), L)[:, :, 0].T


rng = np.random.default_rng(1)
n_rep, n_t, L, LAG = 80, 500, 25, 5
rate_mod = 1 + 0.8 * np.sin(np.linspace(0, 6 * np.pi, n_t))      # stimulus-locked PSTH
A = (rng.random((n_rep, n_t)) < 0.02 * rate_mod).astype(float)
B = (rng.random((n_rep, n_t)) < 0.01 * rate_mod).astype(float)
B[:, LAG:] = np.maximum(B[:, LAG:], A[:, :-LAG] * (rng.random((n_rep, n_t - LAG)) < 0.4))

# (1) jitter expectation. upstream wants time x trials x cond
ours = jitter_expectation(A[None], L)[0]
theirs = up_jit(A, L)
assert np.allclose(ours, theirs), "jitter expectation differs from upstream"
print("1 jitter expectation == upstream: OK")

# (2) full corrected CCG vs fixed upstream (one 'orientation')
NFFT = int(up.nextpow2(2 * n_t))
target = np.array([int(i) for i in NFFT / 2 + np.arange((-n_t + 2), n_t)])
theta_up = n_t - np.abs(np.arange(-(n_t - 1), (n_t - 1)))
FR = np.array([A.sum() / (n_rep * n_t / 1000), B.sum() / (n_rep * n_t / 1000)])
raw_up = np.nanmean(up.xcorrfft(A, B, NFFT)[:, target], axis=0)
ja = up_jit(A, L)
jb = up_jit(B, L)
jit_up = np.nanmean(up.xcorrfft(ja, jb, NFFT)[:, target], axis=0)
ccg_up = np.real(raw_up - jit_up) / (np.sqrt(FR[0] * FR[1]) * theta_up)
lag_up = target - NFFT // 2                                   # -(n_t-2) .. (n_t-1)

res = jitter_corrected_ccg(A[None], B[None], L)
ours_c, lag_ours = res["ccg"][0, 0], res["lag_bins"]
# upstream lag k <-> our lag -k (opposite xcorr convention)
m = np.isin(-lag_up, lag_ours)
ours_on_up = ours_c[np.searchsorted(lag_ours, -lag_up[m])]
th_ours = (n_t - np.abs(-lag_up[m])).astype(float)
ours_on_up = ours_on_up * th_ours / theta_up[m]                # upstream theta is off by one
assert np.allclose(ours_on_up, ccg_up[m], rtol=1e-8, atol=1e-12), "CCG differs from upstream"
print("2 jitter-corrected CCG == fixed upstream (lag-flipped): OK")
# NB upstream's theta is len 2n_t-2 aligned to target, i.e. n_t-|k| shifted by one bin
# relative to the lag it divides; a <0.3 % effect at |lag| <= 13 of 500, irrelevant here.

# (3) direction
c = res["ccg"][0, 0]
pk = lag_ours[np.argmax(c)]
w = directed_weight(res["ccg"], lag_ours)[0, 0]
assert pk == LAG and w > 0, (pk, w)
print(f"3 planted a->b +{LAG} ms: peak at {pk:+d} ms, weight {w:+.3g} > 0: OK")
w_rev = directed_weight(jitter_corrected_ccg(B[None], A[None], L)["ccg"], lag_ours)[0, 0]
assert np.isclose(w_rev, -w)
print("  swapping a/b flips the weight sign: OK")

# (4) chunked == one shot
acc = CCGAccumulator(A[None].mean(1), B[None].mean(1), L)
for s in range(0, n_rep, 17):
    acc.add(A[None, s:s + 17], B[None, s:s + 17])
assert np.allclose(acc.result()["ccg"], res["ccg"])
print("4 chunked accumulation == one shot: OK")

# (5) multi-window, lag-cropped accumulator == one-shot estimator, per jitter window
from flowccg.jitter_ccg import MultiCCGAccumulator
A2 = np.stack([A, B]); B2 = np.stack([B, A, A])
macc = MultiCCGAccumulator(A2.mean(1), B2.mean(1), Ls=(25, 100), keep=60)
for s in range(0, n_rep, 23):
    macc.add(A2[:, s:s + 23], B2[:, s:s + 23])
mres = macc.result()
for L in (25, 100):
    ref = jitter_corrected_ccg(A2, B2, L)
    keep = np.abs(ref["lag_bins"]) <= 60
    assert np.allclose(mres[L], ref["ccg"][..., keep], equal_nan=True), L
print("5 multi-window cropped accumulator == one-shot, L = 25 and 100: OK")
