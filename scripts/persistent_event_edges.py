"""Directed connections between every pair of units around persistent endogenous events (and matched random moments), aligned on
the event onset.

Events: `scripts/detect_persistent_events.py` (outputs/persistent_events/): per session and state (W, N = within NREM UP states, R), the
onsets of all its populations' events, onsets within MERGE_MS of each other merged into one (the earliest onset, the largest peak),
kept when the trial [onset - PRE_MS, onset - PRE_MS + T_MS) lies inside the state's stimulus-free stretches, then thinned to >= T_MS
apart (largest peak first) so that no two trials overlap. Controls: the same table's matched random onsets, merged, checked and
thinned the same way (in random order), drawn at random to the events' number. At least MIN_TR events per state.
Weights and connections as in `scripts/endogenous_pair_edges.py` (its functions, with this trial length and these jitter windows):
Jia et al.'s directed jitter-corrected weight at L ms jitter for every pair of units, on odd and even trials and on all trials; main
connections = among the strongest 1 % of |weight| in both halves with the same sign (both units >= 0.5 Hz); Jia et al.'s connections
= both units > 2 Hz and |weight| > 1e-6 on all trials. At most CAP trials per state (a random draw).
Output (git-ignored): outputs/event_edges_L<L>/ (main) and outputs/event_edges_jia_L<L>/, <session>_edges.parquet (cond events,
events_ctrl) and <session>_units.parquet; outputs/event_weights/<session>.npz: every pair's weight ("<cond>|<state>|<odd|even|all>|L<L>",
np.triu_indices order), each unit's rate and the trial count; outputs/persistent_events/<session>_trials.parquet: the onsets used
(session, state, cond, onset in s).
CTXFLOW_EVT_WINDOW=pre or post: the same events and matched moments for both, selected with their whole [onset - 400, onset + 400) ms inside
the stretches and >= 800 ms apart; weights on [onset - 400, onset) (pre) or [onset, onset + 400) (post), into outputs/event_edges[_jia]_<pre|post>_L<L>/,
outputs/event_weights_<pre|post>/ and outputs/persistent_events/<session>_trials_<pre|post>.parquet (the main files are not touched).
CTXFLOW_EVT_ORIGIN=A or P: only the events that start (earliest population onset of the merged event) in a cortical area anterior (A) or
posterior (P) to the median Allen AP centre of the state's event-carrying areas (outputs/persistent_events/area_ap_centres.csv), with as many
matched moments, into folders and files suffixed _origA or _origP.
Process name ctxflow_evpairs:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_evpairs -B \\
        scripts/persistent_event_edges.py --workers 6 > outputs/event_edges_L200/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
import endogenous_pair_edges as EPE                                       # noqa: E402

PE, RUN, FE = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges"))
T_MS, PRE_MS, MERGE_MS, LS, MIN_TR, CAP = 600, 200, 200, (25, 100, 200), 5, 1000
WIN = __import__("os").environ.get("CTXFLOW_EVT_WINDOW", "")               # "", "pre" or "post"
SEL_PRE_MS, SEL_T_MS = (400, 800) if WIN else (PRE_MS, T_MS)             # window that must lie inside the stretches; spacing of onsets
W_OFF_MS, W_T_MS = {"pre": (400, 400), "post": (0, 400)}.get(WIN, (PRE_MS, T_MS))   # weights on [onset - W_OFF_MS, onset - W_OFF_MS + W_T_MS)
ORIG = __import__("os").environ.get("CTXFLOW_EVT_ORIGIN", "")              # "", "A" or "P"
APC = pd.read_csv(PE / "area_ap_centres.csv").set_index("region").ap_mm.to_dict() if ORIG else {}
SFX = (f"_{WIN}" if WIN else "") + (f"_orig{ORIG}" if ORIG else "")
EPE.T_MS, EPE.LS = W_T_MS, LS                                             # trial length and jitter windows of the shared functions


def onsets(d, lo, hi, rng, by_peak, origin=""):
    """Merged, in-stretch, non-overlapping onsets of one state; with origin, only merged events whose earliest population lies anterior (A) or
    posterior (P) to the median AP centre of the state's event-carrying areas."""
    d = d.sort_values("onset"); t, pk = d.onset.to_numpy(), (d.peak.fillna(0).to_numpy() if by_peak else rng.random(len(d)))
    ap = d.region.astype(str).map(APC).to_numpy(dtype=float) if origin else np.zeros(len(d))
    keep_t, keep_p, keep_a = [], [], []
    for ti_, p_, a_ in zip(t, pk, ap):
        if keep_t and ti_ - keep_t[-1] < MERGE_MS / 1000:
            keep_p[-1] = max(keep_p[-1], p_)
        else:
            keep_t.append(ti_); keep_p.append(p_); keep_a.append(a_)
    t, pk, aa = np.array(keep_t), np.array(keep_p), np.array(keep_a)
    if origin and len(t):
        mid = np.nanmedian(np.unique(ap[np.isfinite(ap)])) if np.isfinite(ap).any() else np.nan
        sel = (aa < mid) if origin == "A" else (aa > mid)
        t, pk = t[sel], pk[sel]
    a, b = t - SEL_PRE_MS / 1000, t - SEL_PRE_MS / 1000 + SEL_T_MS / 1000
    w = np.searchsorted(lo, a, side="right") - 1
    ok = (w >= 0) & (b <= hi[np.clip(w, 0, len(hi) - 1)])
    t, pk = t[ok], pk[ok]
    return t[EPE.thin(t, pk, SEL_T_MS / 1000)] if len(t) else t


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        P = pd.read_parquet(PE / f"{stem}.parquet"); U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        ti = D.trial_info(s, e); rng = np.random.default_rng(zlib.crc32(stem.encode()))
        store, out, outj, iu = {}, {L: [] for L in LS}, {L: [] for L in LS}, np.triu_indices(len(U), 1)
        used = []
        for st in "WNR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo):
                continue
            te = onsets(P[(P.state == st) & (P.kind == "event")], lo, hi, rng, True, ORIG)
            tc = onsets(P[(P.state == st) & (P.kind == "control")], lo, hi, rng, False)
            n = min(len(te), len(tc), CAP)
            if n < MIN_TR:
                continue
            te = np.sort(rng.choice(te, n, replace=False)) if len(te) > n else np.sort(te)
            tc = np.sort(rng.choice(tc, n, replace=False)) if len(tc) > n else np.sort(tc)
            for cname, tt in (("events", te), ("events_ctrl", tc)):
                used.append(pd.DataFrame(dict(session=stem, state=st, cond=cname, onset=tt)))
                key = f"{cname}|{st}"; res = EPE.weights(trains, np.sort(tt - W_OFF_MS / 1000))
                for h in ("odd", "even", "all"):
                    W, fr, nt = res[h]; store[f"{key}|{h}|fr"] = fr.astype(np.float32); store[f"{key}|{h}|n_trials"] = np.array(nt)
                    for L in LS:
                        store[f"{key}|{h}|L{L}"] = W[L][iu].astype(np.float32)
                for L, df in EPE.edges_top(res, U, cname, st, n).items():
                    if df is not None: out[L].append(df.assign(session=stem))
                W, fr, nt = res["all"]
                for L, df in EPE.edges_jia(W, fr, U, cname, st, nt).items():
                    outj[L].append(df.assign(session=stem))
        if not store:
            return stem, f"fewer than {MIN_TR} events in every state"
        pd.concat(used, ignore_index=True).to_parquet(PE / f"{stem}_trials{SFX}.parquet", index=False)   # the onsets that entered
        wd = ROOT / "outputs" / f"event_weights{SFX}"; wd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(wd / f".tmp_{stem}.npz", **store); (wd / f".tmp_{stem}.npz").rename(wd / f"{stem}.npz")
        msg = []
        for L in LS:
            for tag, parts in (("", out), ("_jia", outj)):
                od = ROOT / "outputs" / f"event_edges{tag}{SFX}_L{L}"; od.mkdir(parents=True, exist_ok=True)
                df = pd.concat(parts[L], ignore_index=True) if parts[L] else pd.DataFrame()
                tmp = od / f".tmp_{stem}_edges.parquet"; df.to_parquet(tmp, index=False); tmp.rename(od / f"{stem}_edges.parquet")
                U.to_parquet(od / f"{stem}_units.parquet", index=False); msg.append(f"L{L}{tag} {len(df)}")
        ntr = {k.split("|")[1]: int(v) for k, v in store.items() if k.startswith("events|") and k.endswith("|all|n_trials")}
        return stem, f"ok (events per state {ntr}; {', '.join(msg)} connections, {len(trains)} units, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if "_trials" not in f.stem and not f.stem.endswith("_up") and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists() and (RUN / f"{x}.npz").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
