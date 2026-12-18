import sys, traceback, numpy as np
sys.dont_write_bytecode = True        # keep the upstream submodule clean
sys.path.insert(0, sys.argv[1])
import ccg as up
from jitter_python import jitter
rng = np.random.default_rng(0)
n_ori, n_rep, n_t, lag = 2, 60, 500, 5           # 1 ms bins, 500 ms trials, B follows A by 5 ms
A = (rng.random((n_ori, n_rep, n_t)) < 0.02).astype(float)
B = (rng.random((n_ori, n_rep, n_t)) < 0.01).astype(float)
B[:, :, lag:] = np.maximum(B[:, :, lag:], A[:, :, :-lag] * (rng.random((n_ori, n_rep, n_t-lag)) < 0.5))
spikes = np.stack([A, B])                         # neuron*ori*trial*time
FR = spikes.sum(-1).mean((1, 2)) / (n_t/1000)     # Hz
print("FR", FR)
try:
    out = up.get_ccgjitter(spikes, FR, 25); print("upstream ran, shape", np.shape(out))
except Exception as e:
    print("UPSTREAM CRASH:", type(e).__name__, e)
# patched: trim+average raw CCG exactly like the jitter term
n_unit = 2; NFFT = int(up.nextpow2(2*n_t))
t = np.arange(-(n_t-1), (n_t-1)); theta = n_t-np.abs(t)
target = np.array([int(i) for i in NFFT/2+np.arange((-n_t+2), n_t)])
t1, t2 = spikes[0], spikes[1]
raw = np.nanmean(up.xcorrfft(t1, t2, NFFT)[:, :, target], axis=1)
r1 = np.rollaxis(np.rollaxis(t1, 2, 0), 2, 1); r2 = np.rollaxis(np.rollaxis(t2, 2, 0), 2, 1)
jit = up.xcorrfft(np.rollaxis(np.rollaxis(jitter(r1, 25), 2, 0), 2, 1), np.rollaxis(np.rollaxis(jitter(r2, 25), 2, 0), 2, 1), NFFT)
jit = np.nanmean(jit[:, :, target], axis=1)
cc = (np.real(raw - jit) / (np.sqrt(FR[0]*FR[1]) * theta)).mean(0)   # average over "ori"
lags = target - NFFT/2
k = np.argmax(cc); print("patched: peak at lag index", int(lags[k]), "ms (truth: B lags A by +5 ms)")
z = lags == 0; w = (np.sum(cc[(lags > 0) & (lags <= 13)]) - np.sum(cc[(lags < 0) & (lags >= -13)]))
print("weight sum(0..13) - sum(-13..0) =", float(w), "-> sign", np.sign(w))
print("notebook np.fliplr then puts the peak at", int(-lags[k]))
