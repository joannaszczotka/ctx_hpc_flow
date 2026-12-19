"""Sharp-wave ripple detection from the CA1 pyramidal-layer LFP.

LFP: the probe's LF band (imecN.lf.zarr, ~625 Hz, 384 channels, chunks of 187,500 samples x all
channels). Channel: within the depth range of the probe's CA1 units (+-150 um), the one with the
highest 120-220 Hz power during NREM (stratum pyramidale). Reference: a channel ~800 um more
superficial (cortex), to reject broadband events (movement, EMG) that are not hippocampal.

Detection (standard envelope method): 120-220 Hz band-pass (4th-order Butterworth, zero-phase),
Hilbert envelope, 8 ms Gaussian smoothing, z-scored with the mean and SD over the NREM windows.
An event is a run with z >= EDGE_Z containing a peak >= PEAK_Z, lasting 15-250 ms; events closer
than 20 ms are merged; events whose reference-channel z at the peak is >= REF_Z are rejected.
Ripple time = the envelope peak.
"""
import os
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.ndimage import gaussian_filter1d

NOBAK = Path(os.environ.get("DISCOFLOW_NOBAK", "/Volumes/npx_nfs/nobak/discoflow"))
BAND = (120.0, 220.0)
PEAK_Z, EDGE_Z, REF_Z = 3.0, 1.0, 3.0
DUR_MS = (15.0, 250.0)
MERGE_MS = 20.0
SMOOTH_MS = 8.0
CHUNK = 187500


def open_lf(subject, experiment, probe):
    import xarray as xr
    z = xr.open_zarr(NOBAK / experiment / subject / f"{probe}.lf.zarr")
    return z, float(z.lfp.attrs["fs"])


def in_windows(t, lo, hi):
    m = np.zeros(t.size, bool)
    for a, b in zip(lo, hi):
        i, j = np.searchsorted(t, [a, b])
        m[i:j] = True
    return m


def pick_channels(z, fs, ca1_depths, lo, hi, pad_um=150.0, ref_offset_um=800.0):
    """(ripple channel, reference channel, ripple-band power per channel) from the 5-min block
    with the most NREM."""
    t = z.time.values
    nchunk = int(np.ceil(t.size / CHUNK))
    cov = [np.clip(np.minimum(hi, t[min((k + 1) * CHUNK, t.size) - 1]) - np.maximum(lo, t[k * CHUNK]), 0, None).sum()
           for k in range(nchunk)]
    k = int(np.argmax(cov))
    X = z.lfp.isel(time=slice(k * CHUNK, (k + 1) * CHUNK)).values
    m = in_windows(t[k * CHUNK:(k + 1) * CHUNK], lo, hi)
    sos = butter(4, BAND, btype="band", fs=fs, output="sos")
    pw = (sosfiltfilt(sos, X - X.mean(0), axis=0)[m] ** 2).mean(0)
    y = z.y.values
    cand = (y >= np.min(ca1_depths) - pad_um) & (y <= np.max(ca1_depths) + pad_um) & np.isfinite(pw)
    ch = int(np.flatnonzero(cand)[np.argmax(pw[cand])])
    ref = int(np.argmin(np.abs(y - (y[ch] + ref_offset_um))))
    return ch, ref, pw


def contrast(pw, ch):
    """Ripple-band power of the chosen channel relative to the probe's median channel."""
    return float(pw[ch] / np.nanmedian(pw))


def ca1_burst(peaks, ca1_spikes, half=0.02, base=(-1.3, -0.3), alpha=0.01):
    """Per event: CA1 population spike count in [peak - half, peak + half), its Poisson upper-tail p
    against the rate in [peak + base[0], peak + base[1]), and whether p < alpha. A sharp-wave ripple is
    defined by a CA1 population burst, so this separates ripples from other 120-220 Hz events."""
    from scipy.stats import poisson
    s = np.asarray(ca1_spikes)
    n_in = np.searchsorted(s, peaks + half) - np.searchsorted(s, peaks - half)
    n_bl = np.searchsorted(s, peaks + base[1]) - np.searchsorted(s, peaks + base[0])
    lam = np.maximum(n_bl / (base[1] - base[0]) * 2 * half, 1e-3)
    p = poisson.sf(n_in - 1, lam)
    return n_in, p, p < alpha


def read_channels(z, chans):
    """Full recording of a few channels, read chunk by chunk (each chunk holds all channels)."""
    n = z.sizes["time"]
    out = np.empty((n, len(chans)), np.float32)
    for k in range(0, n, CHUNK):
        out[k:k + CHUNK] = z.lfp.isel(time=slice(k, k + CHUNK), channel=list(chans)).values
    return out


def envelope_z(x, fs, mask):
    sos = butter(4, BAND, btype="band", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x - np.mean(x))))
    env = gaussian_filter1d(env, SMOOTH_MS / 1000 * fs)
    mu, sd = env[mask].mean(), env[mask].std()
    return (env - mu) / sd


def detect(t, zr, zref, fs):
    """Events (peak_time, start, end, peak_z) from the z-scored ripple and reference envelopes."""
    above = zr >= EDGE_Z
    d = np.diff(np.r_[0, above.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    gap = MERGE_MS / 1000 * fs
    if st.size:                                                  # merge runs closer than MERGE_MS
        keep = np.r_[True, st[1:] - en[:-1] > gap]
        grp = np.cumsum(keep) - 1
        st = st[keep]
        en = np.array([en[grp == g].max() for g in range(grp.max() + 1)])
    ev = []
    for a, b in zip(st, en):
        seg = zr[a:b]
        pk = a + int(np.argmax(seg))
        dur = (b - a) / fs * 1000
        if seg.max() < PEAK_Z or not (DUR_MS[0] <= dur <= DUR_MS[1]) or zref[pk] >= REF_Z:
            continue
        ev.append((t[pk], t[a], t[min(b, t.size - 1)], float(seg.max())))
    return np.array(ev).reshape(-1, 4)
