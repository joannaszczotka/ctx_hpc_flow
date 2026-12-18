"""Population (summed spike train) jitter-corrected CCGs, kept separately per window.

A population is the sum of its units' spike trains. Raw and jitter-expected CCG sums are
returned per between-stimulus window (block of pseudo-trials), so the analysis can
bootstrap over windows, equate durations across states, or drop windows, without
recomputing. The jitter expectation uses the PSTH over ALL pseudo-trials of the state,
exactly as in flowccg.jitter_ccg.

Lag convention as in flowccg.jitter_ccg: positive lag = population b fires after a.
"""
import numpy as np
from .jitter_ccg import jitter_expectation, nfft_for, lags


def flat_expectation(X, L):
    """Uniform jitter expectation: each trial's spike count per L-bin window spread evenly
    over the window (interval jitter, ignoring the PSTH). X: (trials, T)."""
    n_tr, T = X.shape
    return np.repeat(X.reshape(n_tr, T // L, L).sum(-1) / L, L, axis=1)


def block_ccgs(a, b, block_starts, Ls=(25, 50, 100, 200), keep_ms=200, flat=False):
    """a, b: (n_trials, T) summed spike counts of the two populations, same trials.
    block_starts: index of the first trial of each block (sorted, first = 0).

    Returns dict:
        lag      (n_keep,) lags in bins
        raw      (n_blocks, n_keep) sum over the block's trials of sum_t a(t) b(t + lag)
        jit<L>   (n_blocks, n_keep) same for the PSTH-jitter expectations, per L
        jitflat<L>  (only if flat) same for the uniform (PSTH-blind) jitter expectation
        ntr      (n_blocks,) trials per block
        spa, spb (n_blocks,) spikes of a / b per block
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    n_tr, T = a.shape
    nfft = nfft_for(T)
    lg = lags(T)
    keep = np.abs(lg) <= keep_ms
    idx = np.r_[nfft - (T - 1):nfft, 0:T][keep]
    starts = np.asarray(block_starts, int)

    def per_block(x, y):
        P = np.conj(np.fft.rfft(x, nfft, axis=-1)) * np.fft.rfft(y, nfft, axis=-1)
        cs = np.add.reduceat(P, starts, axis=0)
        return np.fft.irfft(cs, nfft, axis=-1)[:, idx].astype(np.float32)

    out = {"lag": lg[keep], "raw": per_block(a, b),
           "ntr": np.diff(np.r_[starts, n_tr]),
           "spa": np.add.reduceat(a.sum(axis=1), starts).astype(np.float64),
           "spb": np.add.reduceat(b.sum(axis=1), starts).astype(np.float64)}
    for L in Ls:
        out[f"jit{L}"] = per_block(jitter_expectation(a[None], L)[0],
                                   jitter_expectation(b[None], L)[0])
        if flat:
            out[f"jitflat{L}"] = per_block(flat_expectation(a, L), flat_expectation(b, L))
    return out


def corrected(raw, jit, ntr, spa, spb, T=1000, bin_s=0.001, blocks=None):
    """Jitter-corrected, normalised CCG over the chosen blocks (default all), as upstream:
    trial-mean (raw - jitter) / (theta * sqrt(fr_a * fr_b)), fr in Hz over those blocks."""
    sel = slice(None) if blocks is None else blocks
    n = ntr[sel].sum()
    fa = spa[sel].sum() / (n * T * bin_s)
    fb = spb[sel].sum() / (n * T * bin_s)
    n_keep = raw.shape[-1]
    lg = np.arange(n_keep) - n_keep // 2
    theta = (T - np.abs(lg)).astype(float)
    return (raw[sel].sum(axis=0) - jit[sel].sum(axis=0)) / n / (theta * np.sqrt(fa * fb))
