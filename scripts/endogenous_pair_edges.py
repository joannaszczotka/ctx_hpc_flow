"""Reproducible directed connections between every pair of units around endogenous events (and around matched random moments).

Events: per session, the endogenous events of `scripts/detect_endogenous_events.py` in its all-units mode (every unit of each cortical
population detects; outputs/endogenous_events_all/), pooled over the session's populations and thinned to SEP_MS apart (strongest first),
per state (W, Nup, R). Controls: the
matched random moments of the same table, pooled and thinned the same way, drawn at random to the events' number. Variant "persist": only
the more persistent half of each population's events (decay score of `scripts/endogenous_persistence.py`, cosine retention 100-300 ms
after the peak minus its unit-shuffle floor, all units; outputs/endogenous_persistence_all/), split at the median within population and
state, with as many control moments.
Each event (or control moment) is a trial [-T_MS/2, +T_MS/2). For every pair of units Jia et al.'s directed jitter-corrected weight
at L ms jitter on all trials, computed exactly without forming the full correlogram:
    w_ij = sum_tau K(tau) [C_ij(tau) - J_ij(tau)] / (n_trials sqrt(fr_i fr_j)) / W,   K(tau) = sign(tau) / (T - |tau|) for 1 <= |tau| <= W
where C is the raw coincidence count summed over trials (unit j at lag tau after unit i), J the same for the PSTH-jitter expectation of
both trains (each unit's count in every L-ms window spread by the condition's PSTH within it), W = WEIGHT_WIN[L]; both sums are matrix
products of the binned trains with their lagged, K-weighted copies. A pair is a connection (Jia et al.) when both units fire above
MIN_HZ (2 Hz) in those trials and |weight| > THR (1e-6); the unit that fires first leads. At most CAP trials per state and variant (a
random draw).
Outputs (git-ignored): outputs/event_edges_L<L>/<session>_edges.parquet (cond events, events_ctrl, events_persist, events_persist_ctrl;
one row per connection, columns as in fast_edges plus n_trials, n_tested) and <session>_units.parquet (copy of the fast_edges units);
outputs/event_weights/<session>.npz: every pair's weight ("<cond>|<state>|L<L>", np.triu_indices order), each unit's rate
("<cond>|<state>|fr") and the trial count ("<cond>|<state>|n_trials"). Populations of >= 8 units; with CTXFLOW_ENDO_MINU=<n> the
*_u<n> event and persistence outputs are read and the outputs get the same suffix.
Process name ctxflow_evpairs:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_evpairs -B \\
        scripts/endogenous_pair_edges.py --workers 6 > outputs/event_edges_L200/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import correlate1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg.jitter_ccg import WEIGHT_WIN                                 # noqa: E402

import os                                                                  # noqa: E402
MIN_POP = int(os.environ.get("CTXFLOW_ENDO_MINU", "8"))                    # population size of the event detection (CTXFLOW_ENDO_MINU)
SUF = f"_u{MIN_POP}" if MIN_POP != 8 else ""
RUN, EV, PERS, FE = (ROOT / "outputs" / x for x in ("all_pairs", f"endogenous_events_all{SUF}", f"endogenous_persistence_all{SUF}", "fast_edges"))
T_MS, SEP_MS, LS, MIN_HZ, THR, CHUNK, MIN_TR, CAP = 400, 400, (25, 200), 2.0, 1e-6, 120, 20, 1000
DECAY_LAGS = tuple(range(100, 301, 25))
CONDS = ("W", "Nup", "R"); STATE_OUT = {"W": "W", "Nup": "N", "R": "R"}


def thin(t, h, gap):
    o = np.argsort(-h, kind="stable"); keep = []; taken = np.array([], float)
    for i in o:
        if not len(taken) or np.min(np.abs(taken - t[i])) >= gap:
            keep.append(i); taken = np.append(taken, t[i])
    return np.sort(np.array(keep, int))


def kernel(W):
    tau = np.arange(-W, W + 1); k = np.sign(tau) / (T_MS - np.abs(tau)); k[W] = 0.0
    return k.astype(np.float32)


def weights(trains, starts):
    """Directed weights per L (n x n, row unit first = positive) on all trials, and firing rates (Hz) in those trials."""
    n = len(trains); T = T_MS / 1000
    psth = np.zeros((n, T_MS))
    for c in range(0, len(starts), CHUNK):
        psth += D.bin_trials(trains, starts[c:c + CHUNK], trial_s=T).sum(1)
    psth /= len(starts)
    K = {L: kernel(WEIGHT_WIN[L]) for L in LS}
    Dr = {L: np.zeros((n, n)) for L in LS}; Dj = {L: np.zeros((n, n)) for L in LS}; spk = np.zeros(n)
    for c in range(0, len(starts), CHUNK):
        X = D.bin_trials(trains, starts[c:c + CHUNK], trial_s=T).astype(np.float32); spk += X.sum((1, 2))
        Xf = X.reshape(n, -1)
        for L in LS:
            Dr[L] += Xf @ correlate1d(X, K[L], axis=2, mode="constant").reshape(n, -1).T
            pw = psth.reshape(n, 1, T_MS // L, L); ps = pw.sum(-1, keepdims=True)
            share = np.divide(pw, ps, out=np.zeros_like(pw), where=ps > 0)
            Y = (X.reshape(n, X.shape[1], T_MS // L, L).sum(-1, keepdims=True) * share).reshape(X.shape).astype(np.float32)
            Dj[L] += Y.reshape(n, -1) @ correlate1d(Y, K[L], axis=2, mode="constant").reshape(n, -1).T
    fr = spk / (len(starts) * T)
    nrm = np.sqrt(np.outer(fr, fr)) * len(starts)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {L: (Dr[L] - Dj[L]) / nrm / WEIGHT_WIN[L] for L in LS}, fr


def edges(W, fr, U, cond, state, ntr):
    """Connections (Jia et al.): both units above MIN_HZ in these trials and |weight| > THR; the unit that fires first leads."""
    rows = {}
    iu = np.triu_indices(len(U), 1); m = (fr[iu[0]] > MIN_HZ) & (fr[iu[1]] > MIN_HZ)
    a, b = iu[0][m], iu[1][m]
    for L in LS:
        x = W[L][a, b]; sel = np.isfinite(x) & (np.abs(x) > THR)
        lead = np.where(x[sel] > 0, a[sel], b[sel]); fol = np.where(x[sel] > 0, b[sel], a[sel])
        rows[L] = pd.DataFrame(dict(cond=cond, state=state, leader=lead, follower=fol, w_all=np.abs(x[sel]),
                                    lead_probe=U.probe.to_numpy()[lead], fol_probe=U.probe.to_numpy()[fol], lead_region=U.region.to_numpy()[lead],
                                    fol_region=U.region.to_numpy()[fol], lead_division=U.division.to_numpy()[lead], fol_division=U.division.to_numpy()[fol],
                                    lead_layer=U.layer.to_numpy()[lead], fol_layer=U.layer.to_numpy()[fol], n_trials=ntr, n_tested=int(m.sum())))
    return rows


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        E, UT = pd.read_parquet(EV / f"{stem}.parquet"), pd.read_parquet(EV / f"{stem}_units.parquet")
        E = E[E.fold == 0]
        PT = pd.read_parquet(PERS / f"{stem}.parquet"); PT = PT[PT.fold == 0]
        PT["P"] = np.nanmean(np.stack([(PT[f"cos_{l}"] - PT[f"floor_{l}"]).to_numpy() for l in DECAY_LAGS]), axis=0)
        E = E.merge(PT[["region", "probe", "cond", "kind", "t", "P"]], on=["region", "probe", "cond", "kind", "t"], how="left")
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        rng = np.random.default_rng(zlib.crc32(stem.encode())); out = {L: [] for L in LS}; gap = SEP_MS / 1000; store = {}
        for cond in CONDS:
            ev = E[(E.cond == cond) & (E.kind == "event")]; ct = E[(E.cond == cond) & (E.kind == "control")]
            if len(ev) < 2 * MIN_TR:
                continue
            pers = ev.groupby(["region", "probe"], group_keys=False).apply(lambda d: d[d.P >= d.P.median()])
            for variant, evs in (("events", ev), ("events_persist", pers)):
                te = evs.t.to_numpy()[thin(evs.t.to_numpy(), evs.height.to_numpy(), gap)]
                tc = ct.t.to_numpy()[thin(ct.t.to_numpy(), rng.random(len(ct)), gap)]
                n = min(len(te), len(tc), CAP)
                if n < MIN_TR:
                    continue
                te = np.sort(rng.choice(te, n, replace=False)) if len(te) > n else np.sort(te)
                tc = np.sort(rng.choice(tc, n, replace=False))
                for cname, tt in ((variant, te), (variant + "_ctrl", tc)):
                    W, fr = weights(trains, np.sort(tt - T_MS / 2000)); iu = np.triu_indices(len(U), 1); key = f"{cname}|{STATE_OUT[cond]}"
                    store[f"{key}|fr"] = fr.astype(np.float32); store[f"{key}|n_trials"] = np.array(n)
                    for L in LS:
                        store[f"{key}|L{L}"] = W[L][iu].astype(np.float32)
                    for L, df in edges(W, fr, U, cname, STATE_OUT[cond], n).items():
                        out[L].append(df.assign(session=stem))
        msg = []; wd = ROOT / "outputs" / f"event_weights{SUF}"; wd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(wd / f".tmp_{stem}.npz", **store); (wd / f".tmp_{stem}.npz").rename(wd / f"{stem}.npz")
        for L in LS:
            od = ROOT / "outputs" / f"event_edges{SUF}_L{L}"; od.mkdir(parents=True, exist_ok=True)
            df = pd.concat(out[L], ignore_index=True) if out[L] else pd.DataFrame()
            tmp = od / f".tmp_{stem}_edges.parquet"; df.to_parquet(tmp, index=False); tmp.rename(od / f"{stem}_edges.parquet")
            U.to_parquet(od / f"{stem}_units.parquet", index=False); msg.append(f"L{L} {len(df)}")
        return stem, f"ok ({', '.join(msg)} connections, {len(trains)} units, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", default="")
    a = ap.parse_args()
    stems = [f.name.replace("_units.parquet", "") for f in sorted(EV.glob("*_units.parquet")) if a.only in f.name]
    stems = [s for s in stems if (PERS / f"{s}.parquet").exists() and (FE / f"{s}_units.parquet").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, s): s for s in stems}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
