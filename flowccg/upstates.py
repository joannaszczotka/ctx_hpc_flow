"""Cortical OFF periods / UP onsets from a pooled spike train, and UP-aligned trials.

OFF period = a silence of at least `min_gap` between consecutive spikes of a pooled
cortical train, fully inside one analysis window; its end (the first spike after the
silence) is the UP onset. Detection should use a different set of cortical units from the
ones whose timing is then measured, or the measured cortex fires at the onset by
construction.
"""
import numpy as np


def off_periods(train, lo, hi, min_gap):
    """(start, end, window_index) of every silence >= min_gap inside the windows [lo, hi)."""
    s, e, w = [], [], []
    for i, (l, h) in enumerate(zip(lo, hi)):
        t = train[(train >= l) & (train < h)]
        if t.size < 2:
            continue
        k = np.flatnonzero(np.diff(t) >= min_gap)
        s.append(t[k]); e.append(t[k + 1]); w.append(np.full(k.size, i))
    if not s:
        return np.zeros(0), np.zeros(0), np.zeros(0, int)
    return np.concatenate(s), np.concatenate(e), np.concatenate(w)


def aligned_starts(onsets, win_idx, lo, hi, pre=0.3, post=0.7):
    """Trial starts (onset - pre) for onsets whose [onset - pre, onset + post) fits in their
    window; returns (starts, window_index), sorted by time."""
    ok = (onsets - pre >= lo[win_idx]) & (onsets + post <= hi[win_idx])
    st, wi = onsets[ok] - pre, win_idx[ok]
    o = np.argsort(st)
    return st[o], wi[o]


def bin_overlapping(train, starts, n_bins=1000, bin_s=0.001):
    """(n_trials, n_bins) counts of one train; trials may overlap (a spike can be in several)."""
    starts = np.asarray(starts, float)
    a = np.searchsorted(train, starts, side="left")
    b = np.searchsorted(train, starts + n_bins * bin_s, side="left")
    n = b - a
    X = np.zeros((starts.size, n_bins), dtype=np.int32)
    if n.sum() == 0:
        return X
    tr = np.repeat(np.arange(starts.size), n)
    idx = np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    k = np.minimum(((train[idx] - starts[tr]) / bin_s).astype(int), n_bins - 1)
    np.add.at(X, (tr, k), 1)
    return X
