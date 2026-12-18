"""Hippocampal theta phase and spike-phase locking.

Theta reference: the 'HC' signal of the session's scoring LFP (scoring_lfp.zarr, 100 Hz),
the channel with the strongest theta, picked for sleep scoring. One reference per session
serves every probe, so cortex-vs-hippocampus phase offsets are measured on one clock.

Locking: spike phases come from the analytic (Hilbert) signal of the band-passed reference,
interpolated to each spike time. Strength is PPC1 (Vinck et al. 2012): pairwise phase
consistency over spike pairs taken from DIFFERENT windows only, so bursts and slow rate
covariation inside a window cannot inflate it. Expected value 0 without locking.
"""
import os
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, welch

NOBAK = Path(os.environ.get("DISCOFLOW_NOBAK", "/Volumes/npx_nfs/nobak/discoflow"))


def load_hc(subject, experiment):
    """(t0, fs, x): the session's hippocampal scoring channel."""
    import xarray as xr
    z = xr.open_zarr(NOBAK / experiment / subject / "scoring_lfp.zarr")
    da = z[list(z.data_vars)[0]]
    sig = [str(s) for s in z.signal.values]
    hc = [s for s in sig if s.startswith("HC")]
    if len(hc) != 1:
        raise ValueError(f"no unique HC signal in {sig}")
    t = z.time.values
    fs = 1.0 / np.median(np.diff(t[:1000]))
    x = da.sel(signal=hc[0]).values.astype(np.float64)
    return float(t[0]), float(fs), x


def span_index(lo, hi, t0, fs, n):
    """Boolean sample mask covering the windows [lo, hi)."""
    m = np.zeros(n, bool)
    for a, b in zip(lo, hi):
        i, j = max(int(np.ceil((a - t0) * fs)), 0), min(int(np.floor((b - t0) * fs)), n)
        if j > i:
            m[i:j] = True
    return m


def band_power(x, fs, lo, hi, t0, nper=256):
    """Welch PSD (f, P) averaged over windows [lo, hi) of at least nper samples."""
    segs = []
    for a, b in zip(lo, hi):
        i, j = int(np.ceil((a - t0) * fs)), int(np.floor((b - t0) * fs))
        if j - i >= nper:
            f, p = welch(x[i:j], fs=fs, nperseg=nper, noverlap=nper // 2)
            segs.append((p, j - i))
    if not segs:
        return None, None
    w = np.array([n for _, n in segs], float)
    return f, np.average(np.array([p for p, _ in segs]), axis=0, weights=w)


def theta_peak(f, P, band=(5.0, 10.0)):
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(P[m])])


def analytic(x, fs, band, order=3):
    sos = butter(order, band, btype="band", fs=fs, output="sos")
    return hilbert(sosfiltfilt(sos, x - np.mean(x)))


def spike_phasors(z, t0, fs, ts):
    """Unit phasors exp(i phase) of the analytic signal z at spike times ts (linear interp.)."""
    pos = (np.asarray(ts) - t0) * fs
    ok = (pos >= 0) & (pos < len(z) - 1)
    i = np.floor(pos[ok]).astype(int)
    fr = pos[ok] - i
    v = z[i] * (1 - fr) + z[i + 1] * fr
    out = np.full(len(ts), np.nan + 0j)
    out[ok] = v / np.abs(v)
    return out


def window_of(ts, lo, hi):
    """Window index of each spike, -1 outside every window. lo sorted, non-overlapping."""
    k = np.searchsorted(lo, ts, side="right") - 1
    ok = (k >= 0) & (ts < np.asarray(hi)[np.maximum(k, 0)])
    return np.where(ok, k, -1)


def ppc1_fast(ph, win, n_win):
    """PPC1 only; ph, win already restricted to in-window spikes."""
    n = ph.size
    if n < 2:
        return np.nan
    S = np.bincount(win, weights=ph.real, minlength=n_win) + 1j * np.bincount(win, weights=ph.imag, minlength=n_win)
    c = np.bincount(win, minlength=n_win).astype(float)
    den = n * n - np.sum(c * c)
    return float((np.abs(S.sum()) ** 2 - np.sum(np.abs(S) ** 2)) / den) if den > 0 else np.nan


def shift_null(z, t0, fs, ts, win, n_win, shifts):
    """PPC1 of the spikes' window structure read at phases taken `shift` seconds away.
    Window ids stay those of the true spike times, so only the phase alignment is broken."""
    ok = win >= 0
    ts, win = np.asarray(ts)[ok], win[ok]
    out = np.full(len(shifts), np.nan)
    for k, sh in enumerate(shifts):
        ph = spike_phasors(z, t0, fs, ts + sh)
        g = np.isfinite(ph)
        out[k] = ppc1_fast(ph[g], win[g], n_win)
    return out


def binned_windows(ts, lo, hi, bin_s, seg_s):
    """(n_seg, n_bins) spike counts in back-to-back segments of seg_s filling each window,
    plus the window id of each segment."""
    nb = int(round(seg_s / bin_s))
    X, wid = [], []
    for w, (a, b) in enumerate(zip(lo, hi)):
        n_seg = int(np.floor((b - a) / seg_s))
        if n_seg == 0:
            continue
        edges = a + bin_s * np.arange(n_seg * nb + 1)
        c = np.histogram(ts, edges)[0].reshape(n_seg, nb)
        X.append(c); wid += [w] * n_seg
    if not X:
        return np.zeros((0, nb)), np.zeros(0, int)
    return np.concatenate(X).astype(float), np.asarray(wid)


def spike_coherence(ta, tb, lo, hi, band, bin_s=0.005, seg_s=2.0):
    """Theta-band spike-spike coherence and phase-slope index between two trains.

    Segments of seg_s inside the state windows (Hann taper, mean removed). Returns
    coh (band-mean magnitude-squared coherence), coh_null (same with b's segments paired to
    a's segments from another stretch of the state: no common time, same spectra), phase (rad,
    of the band-summed cross-spectrum; positive = b's oscillation lags a's), psi and psi_z
    (phase-slope index over the band, jackknife over windows; positive = a leads b)."""
    A, wa = binned_windows(ta, lo, hi, bin_s, seg_s)
    B, _ = binned_windows(tb, lo, hi, bin_s, seg_s)
    out = dict(n_seg=int(A.shape[0]), coh=np.nan, coh_null=np.nan, phase=np.nan, psi=np.nan, psi_z=np.nan)
    if A.shape[0] < 10 or A.sum() == 0 or B.sum() == 0:
        return out
    win = np.hanning(A.shape[1])
    FA = np.fft.rfft((A - A.mean(1, keepdims=True)) * win, axis=1)
    FB = np.fft.rfft((B - B.mean(1, keepdims=True)) * win, axis=1)
    f = np.fft.rfftfreq(A.shape[1], bin_s)
    m = (f >= band[0]) & (f <= band[1])
    FA, FB = FA[:, m], FB[:, m]
    Sab = np.conj(FA) * FB                                       # b relative to a
    Saa, Sbb = np.abs(FA) ** 2, np.abs(FB) ** 2

    def coh_psi(rows):
        sab, saa, sbb = Sab[rows].sum(0), Saa[rows].sum(0), Sbb[rows].sum(0)
        C = sab / np.sqrt(saa * sbb)
        psi = np.imag(np.sum(np.conj(C[:-1]) * C[1:]))
        return np.mean(np.abs(C) ** 2), np.angle(sab.sum()), psi

    allr = np.arange(A.shape[0])
    out["coh"], ph, psi = coh_psi(allr)
    out["phase"] = -ph                                           # Sab phase = phi_b - phi_a < 0 when b lags
    out["psi"] = -psi                                            # phase of b-vs-a grows with f when b lags: a leads
    uw = np.unique(wa)
    if uw.size >= 5:
        jk = np.array([-coh_psi(allr[wa != w])[2] for w in uw])
        se = np.sqrt((uw.size - 1) / uw.size * np.sum((jk - jk.mean()) ** 2))
        out["psi_z"] = out["psi"] / se if se > 0 else np.nan
        # null: pair each a-segment with a b-segment from a different window
        order = np.argsort(wa, kind="stable")
        roll = np.roll(order, int(np.sum(wa == uw[0])))
        sab = (np.conj(FA[order]) * FB[roll]).sum(0)
        out["coh_null"] = float(np.mean(np.abs(sab) ** 2 / (Saa[order].sum(0) * Sbb[roll].sum(0))))
    return out


def locking(ph, win, n_win):
    """PPC1 across windows, resultant vector, n spikes, Rayleigh p, from unit phasors `ph`
    and their window ids `win` (only spikes with win >= 0 and finite phase are used)."""
    ok = (win >= 0) & np.isfinite(ph)
    ph, win = ph[ok], win[ok]
    n = ph.size
    out = dict(n=int(n), ppc1=np.nan, R=np.nan, phase=np.nan, p_rayleigh=np.nan, n_windows_with_spikes=0)
    if n < 2:
        return out
    S = np.bincount(win, weights=ph.real, minlength=n_win) + 1j * np.bincount(win, weights=ph.imag, minlength=n_win)
    c = np.bincount(win, minlength=n_win).astype(float)
    tot = S.sum()
    den = n * n - np.sum(c * c)
    out["ppc1"] = float((np.abs(tot) ** 2 - np.sum(np.abs(S) ** 2)) / den) if den > 0 else np.nan
    R = np.abs(tot) / n
    out["R"], out["phase"] = float(R), float(np.angle(tot))
    Rn = n * R                                      # Rayleigh test, Zar's approximation
    out["p_rayleigh"] = float(min(1.0, np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - Rn * Rn)) - (1 + 2 * n))))
    out["n_windows_with_spikes"] = int((c > 0).sum())
    return out
