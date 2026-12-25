"""Full jitter-corrected CCG of every connection in the atlas set (200 ms jitter, stimulus-free windows, 1 % rule), oriented so the
labelled leader is the reference unit (positive lag = the follower fires after the leader).

Connections: `scripts/brain_graph_atlas.py` edge_set("slow", "free") (the per-session equal-number set that the atlas draws). Windows
and jitter as `scripts/all_pairs.py`: back-to-back 1 s pseudo-trials in the stimulus-free gaps of each state, PSTH-jitter (L = 200 ms)
from all pseudo-trials of the state; CCG(tau) = sum over trials of follower(t + tau) leader(t), raw minus jitter expectation, divided
by (T - |tau|), the number of trials and sqrt(fr_leader fr_follower) (Hz), as Jia et al. Per connection: P = mean CCG over lags
1..W (follower after), N = mean over -W..-1 (follower before), W = 100; the weight is P - N. M = P + N > 0 means the asymmetry
sits on a net excess (a peak); M < 0 on a net deficit (a trough), i.e. the labelled follower is suppressed before the leader fires
(equivalently the leader is suppressed after the follower fires).
Output (git-ignored): outputs/ccg_shape_check/<session>.npz (state, a, b = atlas unit indices, ccg (n, 2 * LAGS + 1), P, N, n_trials).
Process name ctxflow_ccgshape:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_ccgshape -B \\
        scripts/ccg_shape_check.py --workers 3 > outputs/ccg_shape_check/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg.jitter_ccg import nfft_for, _expect_with                     # noqa: E402

OUT = ROOT / "outputs" / "ccg_shape_check"
T, L, W, LAGS, CHUNK, PB = 1000, 200, 100, 200, 150, 400
NFFT = nfft_for(T)


def one_session(s, sub):
    """sub: atlas connections of session s (columns state, a, b, ua, ub = session unit indices)."""
    t0 = time.time()
    try:
        import all_pairs as AP
        subj, exp = s.split("_")
        U = pd.read_parquet(ROOT / "outputs" / "slow_edges" / f"{s}_units.parquet").reset_index(drop=True)
        need = np.unique(np.r_[sub.ua.to_numpy(), sub.ub.to_numpy()]); pos = {u: i for i, u in enumerate(need)}
        SP = {p: AP.spikes_for(subj, exp, p, U.cluster_id.to_numpy()[need][U.probe.to_numpy()[need] == p].tolist())
              for p in dict.fromkeys(U.probe.to_numpy()[need])}
        trains = [np.asarray(SP[U.probe[u]][int(U.cluster_id[u])], float) for u in need]
        ti = D.trial_info(subj, exp)
        lag = np.arange(-LAGS, LAGS + 1); idx = np.where(lag >= 0, lag, NFFT + lag); theta = (T - np.abs(lag)).astype(float)
        out = {k: [] for k in ("state", "a", "b", "ccg", "P", "N", "n_trials")}
        for st, g in sub.groupby("state"):
            lo, hi = D.state_windows(ti, st)
            starts = D.pseudo_trials(lo, hi)
            if starts.size < 20:
                continue
            Xall = D.bin_trials(trains, starts, dtype=np.uint8)                  # (units, trials, T)
            psth = Xall.mean(axis=1, dtype=np.float64)
            la = np.array([pos[u] for u in g.ua]); lb = np.array([pos[u] for u in g.ub])
            R = np.zeros((len(g), NFFT // 2 + 1), np.complex128); J = np.zeros_like(R)
            for c in range(0, starts.size, CHUNK):
                X = Xall[:, c:c + CHUNK].astype(np.float32)
                A = np.fft.rfft(X, NFFT, axis=-1); B = np.fft.rfft(_expect_with(X, psth, L).astype(np.float32), NFFT, axis=-1)
                for k in range(0, len(g), PB):
                    i, j = la[k:k + PB], lb[k:k + PB]
                    R[k:k + PB] += (np.conj(A[i]) * A[j]).sum(1); J[k:k + PB] += (np.conj(B[i]) * B[j]).sum(1)
            fr = Xall.sum(axis=(1, 2)) / (starts.size * T / 1000.0)
            ccg = (np.fft.irfft(R, NFFT, axis=-1) - np.fft.irfft(J, NFFT, axis=-1))[:, idx] / theta
            ccg /= starts.size * np.sqrt(fr[la] * fr[lb])[:, None]
            P = ccg[:, LAGS + 1:LAGS + 1 + W].mean(1); N = ccg[:, LAGS - W:LAGS].mean(1)
            out["state"] += [st] * len(g); out["a"].append(g.a.to_numpy()); out["b"].append(g.b.to_numpy())
            out["ccg"].append(ccg.astype(np.float32)); out["P"].append(P); out["N"].append(N); out["n_trials"] += [starts.size] * len(g)
            del Xall
        if not out["ccg"]:
            return s, "no state with windows"
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / f"{s}.npz", state=np.array(out["state"]), a=np.concatenate(out["a"]), b=np.concatenate(out["b"]),
                 ccg=np.concatenate(out["ccg"]), P=np.concatenate(out["P"]), N=np.concatenate(out["N"]), n_trials=np.array(out["n_trials"]), lags=lag)
        return s, f"ok ({len(sub)} connections, {len(need)} units, {time.time() - t0:.0f}s)"
    except Exception:
        return s, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--only", default=""); a = ap.parse_args()
    import brain_graph_atlas as BG
    BU, PA, _ = BG.units(); E = BG.edge_set("slow", "free")
    E = E.assign(ua=BU.unit.to_numpy()[E.a], ub=BU.unit.to_numpy()[E.b])
    jobs = [(s, g[["state", "a", "b", "ua", "ub"]].reset_index(drop=True)) for s, g in E.groupby("session") if a.only in s]
    jobs = [j for j in jobs if not (OUT / f"{j[0]}.npz").exists()]
    print(f"{len(jobs)} sessions, {sum(len(g) for _, g in jobs)} connections", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, s, g): s for s, g in sorted(jobs, key=lambda j: -len(j[1]))}
        for i, c in enumerate(as_completed(fut), 1):
            s, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(jobs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
