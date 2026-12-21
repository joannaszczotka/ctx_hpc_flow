"""Jitter-corrected cross-correlograms and the directed weight of Jia et al. (2022).

Same estimator as upstream/modular_network/code/ccg.py + jitter_python.py, rewritten for
Python 3 and vectorised over pairs (all pairs of two unit groups at once, via FFT
cross-spectra summed over trials). checks/test_jitter_ccg.py pins it to the upstream
code on synthetic spikes.

Lag convention used everywhere in this package:
    ccg[a, b, tau] = mean over trials of sum_t a(t) * b(t + tau)
so tau > 0 means b fires AFTER a (a leads b), and
    weight(a -> b) = sum_{tau = 1..13 ms} ccg - sum_{tau = -13..-1 ms} ccg
is positive when a leads b. (Upstream's xcorrfft has the opposite sign; their notebooks
flip it with np.fliplr before taking the weight.)
"""
import numpy as np


def nfft_for(n_t):
    """Smallest power of two >= 2 * n_t, as upstream (no circular wrap)."""
    return int(2 ** np.ceil(np.log2(2 * n_t)))


def lags(n_t):
    """Lag of each CCG bin, in bins: -(n_t - 1) .. (n_t - 1)."""
    return np.arange(-(n_t - 1), n_t)


def jitter_expectation(X, L=25):
    """Expected spike train under PSTH-jitter (Harrison & Geman 2009; Smith's jitter.m).

    X : (..., trials, time) spike counts; time must be a multiple of L.
    Within each L-bin window, every trial keeps its spike count, spread over the window's
    bins in proportion to the PSTH (mean over the trials given). Upstream sets an all-zero
    window's PSTH to 1e-9 before dividing; its count is then 0 too, so both give 0.
    """
    X = np.asarray(X, dtype=float)
    *lead, n_tr, n_t = X.shape
    if n_t % L:
        raise ValueError(f"time length {n_t} is not a multiple of the jitter window {L}")
    W = n_t // L
    pw = X.mean(axis=-2, keepdims=True).reshape(*lead, 1, W, L)
    psum = pw.sum(axis=-1, keepdims=True)
    share = np.divide(pw, psum, out=np.zeros_like(pw), where=psum > 0)
    cnt = X.reshape(*lead, n_tr, W, L).sum(axis=-1, keepdims=True)
    return (cnt * share).reshape(*lead, n_tr, n_t)


def summed_ccg(A, B):
    """Sum over trials of sum_t a(t) b(t + tau), for every (a, b) pair.

    A : (n_a, trials, T), B : (n_b, trials, T)  ->  (n_a, n_b, 2T - 1), lags(T) order.
    """
    n_t = A.shape[-1]
    nfft = nfft_for(n_t)
    FA = np.fft.rfft(A, nfft, axis=-1)                  # (n_a, tr, F)
    FB = np.fft.rfft(B, nfft, axis=-1)                  # (n_b, tr, F)
    # contiguous copies: on strided views numpy's batched matmul skips BLAS (~10x slower)
    S = np.matmul(np.ascontiguousarray(np.conj(FA).transpose(2, 0, 1)),
                  np.ascontiguousarray(FB.transpose(2, 1, 0)))           # (F, n_a, n_b)
    cc = np.fft.irfft(S, nfft, axis=0)                  # (nfft, n_a, n_b)
    idx = np.r_[nfft - (n_t - 1):nfft, 0:n_t]           # negative lags wrap to the end
    return np.ascontiguousarray(cc[idx].transpose(1, 2, 0))


class CCGAccumulator:
    """Accumulates raw and jitter-expected CCG sums over chunks of trials.

    The jitter PSTH must come from ALL trials of a condition, not one chunk, so pass the
    full-condition PSTHs (mean over trials, shape (n_units, T)) up front.
    """

    def __init__(self, psth_a, psth_b, L=25):
        self.L = L
        self.psth_a, self.psth_b = np.asarray(psth_a, float), np.asarray(psth_b, float)
        n_a, n_t = self.psth_a.shape
        n_b = self.psth_b.shape[0]
        self.n_t = n_t
        self.raw = np.zeros((n_a, n_b, 2 * n_t - 1))
        self.jit = np.zeros_like(self.raw)
        self.n_trials = 0
        self.spikes_a = np.zeros(n_a)
        self.spikes_b = np.zeros(n_b)

    def _expect(self, X, psth):
        n_u, n_tr, n_t = X.shape
        W, L = n_t // self.L, self.L
        pw = psth.reshape(n_u, 1, W, L)
        psum = pw.sum(axis=-1, keepdims=True)
        share = np.divide(pw, psum, out=np.zeros_like(pw), where=psum > 0)
        cnt = X.reshape(n_u, n_tr, W, L).sum(axis=-1, keepdims=True)
        return (cnt * share).reshape(n_u, n_tr, n_t)

    def add(self, A, B):
        A = np.asarray(A, float); B = np.asarray(B, float)
        self.raw += summed_ccg(A, B)
        self.jit += summed_ccg(self._expect(A, self.psth_a), self._expect(B, self.psth_b))
        self.n_trials += A.shape[1]
        self.spikes_a += A.sum(axis=(1, 2)); self.spikes_b += B.sum(axis=(1, 2))

    def result(self, bin_s=0.001):
        """Normalised as upstream: trial-mean (raw - jitter) / (theta * sqrt(fr_a fr_b)).

        theta = T - |tau| (bins overlapping at each lag); fr in Hz over these trials.
        Returns dict with 'ccg' (jitter-corrected), 'raw', 'jitter' (same normalisation),
        'fr_a', 'fr_b', 'n_trials', 'lag_bins'.
        """
        dur = self.n_trials * self.n_t * bin_s
        fr_a, fr_b = self.spikes_a / dur, self.spikes_b / dur
        theta = (self.n_t - np.abs(lags(self.n_t))).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.sqrt(fr_a[:, None] * fr_b[None, :])[:, :, None] * theta[None, None, :]
            raw = self.raw / self.n_trials / norm
            jit = self.jit / self.n_trials / norm
        return dict(ccg=raw - jit, raw=raw, jitter=jit, fr_a=fr_a, fr_b=fr_b,
                    n_trials=self.n_trials, lag_bins=lags(self.n_t))


def jitter_corrected_ccg(A, B, L=25, bin_s=0.001, chunk=256):
    """One-shot version: A (n_a, trials, T), B (n_b, trials, T) -> CCGAccumulator.result()."""
    acc = CCGAccumulator(np.asarray(A, float).mean(axis=1), np.asarray(B, float).mean(axis=1), L)
    for s in range(0, A.shape[1], chunk):
        acc.add(A[:, s:s + chunk], B[:, s:s + chunk])
    return acc.result(bin_s)


# Lags (bins) on each side of zero that make up the directed weight, per jitter window (ms): Jia et al.'s 13 ms for the
# 25 ms jitter, and +-100 ms for the 200 ms jitter used here. The all-pairs terms are sums over these lags; divide by
# WEIGHT_WIN[L] to get Jia et al.'s weight (a mean over the lags).
WEIGHT_WIN = {25: 13, 50: 25, 100: 50, 200: 100}


def directed_weight(ccg, lag_bins, win=13):
    """Jia et al. (2022): mean CCG over lags 1..win minus mean over lags -win..-1 (last axis). Positive: a leads b.
    (Their released adjacency matrices equal this mean, checked on upstream data/example_388523.)"""
    lag_bins = np.asarray(lag_bins)
    pos = (lag_bins >= 1) & (lag_bins <= win)
    neg = (lag_bins <= -1) & (lag_bins >= -win)
    return (ccg[..., pos].sum(axis=-1) - ccg[..., neg].sum(axis=-1)) / win


def _expect_with(X, psth, L):
    """PSTH-jitter expectation of X (n_u, trials, T) given a fixed PSTH (n_u, T)."""
    n_u, n_tr, n_t = X.shape
    W = n_t // L
    pw = psth.reshape(n_u, 1, W, L)
    psum = pw.sum(axis=-1, keepdims=True)
    share = np.divide(pw, psum, out=np.zeros_like(pw), where=psum > 0)
    cnt = X.reshape(n_u, n_tr, W, L).sum(axis=-1, keepdims=True)
    return (cnt * share).reshape(n_u, n_tr, n_t)


class MultiCCGAccumulator:
    """As CCGAccumulator, but the raw CCG is computed once and shared by several jitter
    windows, and only lags |lag| <= keep bins are accumulated (memory for large pair sets)."""

    def __init__(self, psth_a, psth_b, Ls=(25,), keep=100):
        self.psth_a, self.psth_b = np.asarray(psth_a, float), np.asarray(psth_b, float)
        n_a, n_t = self.psth_a.shape
        n_b = self.psth_b.shape[0]
        self.n_t, self.Ls = n_t, tuple(Ls)
        for L in self.Ls:
            if n_t % L:
                raise ValueError(f"time length {n_t} is not a multiple of {L}")
        lg = lags(n_t)
        keep_m = np.abs(lg) <= keep
        self.lag = lg[keep_m]
        self.nfft = nfft_for(n_t)
        self.idx = np.r_[self.nfft - (n_t - 1):self.nfft, 0:n_t][keep_m]
        self.raw = np.zeros((n_a, n_b, self.lag.size))
        self.jit = {L: np.zeros_like(self.raw) for L in self.Ls}
        self.n_trials = 0
        self.spikes_a, self.spikes_b = np.zeros(n_a), np.zeros(n_b)

    def _sum(self, A, B):
        FA = np.fft.rfft(A, self.nfft, axis=-1)
        FB = np.fft.rfft(B, self.nfft, axis=-1)
        S = np.matmul(np.ascontiguousarray(np.conj(FA).transpose(2, 0, 1)),
                      np.ascontiguousarray(FB.transpose(2, 1, 0)))
        return np.fft.irfft(S, self.nfft, axis=0)[self.idx].transpose(1, 2, 0)

    def add(self, A, B):
        A = np.asarray(A, float); B = np.asarray(B, float)
        self.raw += self._sum(A, B)
        for L in self.Ls:
            self.jit[L] += self._sum(_expect_with(A, self.psth_a, L), _expect_with(B, self.psth_b, L))
        self.n_trials += A.shape[1]
        self.spikes_a += A.sum(axis=(1, 2)); self.spikes_b += B.sum(axis=(1, 2))

    def result(self, bin_s=0.001):
        """{L: jitter-corrected CCG (n_a, n_b, n_lag)}, plus 'lag', 'fr_a', 'fr_b', 'n_trials'."""
        dur = self.n_trials * self.n_t * bin_s
        fr_a, fr_b = self.spikes_a / dur, self.spikes_b / dur
        theta = (self.n_t - np.abs(self.lag)).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.sqrt(fr_a[:, None] * fr_b[None, :])[:, :, None] * theta[None, None, :]
            out = {L: (self.raw - self.jit[L]) / self.n_trials / norm for L in self.Ls}
        out.update(lag=self.lag, fr_a=fr_a, fr_b=fr_b, n_trials=self.n_trials)
        return out
