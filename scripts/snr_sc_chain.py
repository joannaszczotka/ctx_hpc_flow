"""SNr -> SC -> LP -> posterior cortex: does an SNr pause precede posterior cortical events?

A. Event-triggered (backward). Events of `scripts/detect_persistent_events.py`, grouped by the population that detected them: posterior
(visual areas and RSP) or other cortex (control). Per session, state (W, N = within NREM UP states, R) and group: onsets merged within
MERGE_MS (the earliest), kept when [onset - 500 ms, onset + 300 ms] lies in the state's stimulus-free stretches (NREM: [onset - 500 ms,
onset] inside one UP state of the detecting probe). Region groups (>= MIN_UNITS units): SNr, SC deep/intermediate (SCm: SCig, SCiw,
SCdg, SCdw), SC superficial (SCs: SCsg, SCop, SCzo), LP, LGd, posterior cortex (VIS*, RSP), frontal cortex (MOs, MOp, ACA, PL, ILA,
ORB*). Trace = the group's summed spikes per unit in 10 ms bins over EV_WIN, averaged over events, smoothed (SG x 10 ms Gaussian),
as relative change from its own mean in EV_BASE. Per event: each group's spikes in [-200, 0) ms minus [-500, -300) ms, per unit.
B. SNr-pause-triggered (forward). The SNr population (>= MIN_UNITS units) in 10 ms bins, smoothed with a 50 ms Gaussian, z-scored within
each state's stimulus-free stretches; a pause = >= PAUSE_MIN_MS below -K_PAUSE SD (onset = first bin), a surge the same above +K_PAUSE
SD; onsets >= 1 s apart, with PAUSE_WIN inside the stretch. Traces of the other groups over PAUSE_WIN, relative to PAUSE_BASE; and the
number of posterior-cortex event onsets in the 500 ms after vs the 500 ms before each pause or surge.
Output (git-ignored): outputs/snr_sc_chain/<session>_events.parquet, <session>_pertrial.parquet, <session>_pauses.parquet.
Process name ctxflow_snrchain:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_snrchain -B \\
        scripts/snr_sc_chain.py --workers 4 > outputs/snr_sc_chain/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from spont_cosine import smooth                                           # noqa: E402

PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "snr_sc_chain"))
GROUPS = {"SNr": {"SNr"}, "SCm": {"SCig", "SCiw", "SCdg", "SCdw", "SCm"}, "SCs": {"SCsg", "SCop", "SCzo", "SCs"}, "LP": {"LP"}, "LGd": {"LGd"}}
MERGE_MS, MIN_UNITS, SG, K_PAUSE, PAUSE_MIN_MS = 200, 3, 2.0, 2.0, 50
EV_WIN, EV_BASE, PAUSE_WIN, PAUSE_BASE = (-500, 300), (-500, -300), (-300, 500), (-300, -100)


def group_of(region, division):
    for g, regs in GROUPS.items():
        if region in regs: return g
    if division == "Isocortex" and (region.startswith("VIS") or region.startswith("RSP")): return "post_ctx"
    if division == "Isocortex" and (region in {"MOs", "MOp", "ACA", "PL", "ILA"} or region.startswith("ORB")): return "front_ctx"
    return None


def trace(trains_g, t, win, base):
    """Mean spikes per unit per 10 ms bin around onsets t, smoothed, as relative change from the baseline window."""
    edges = np.arange(win[0], win[1] + 5, 10) / 1000; H = np.zeros(len(edges) - 1)
    for x in trains_g:
        a, b = np.searchsorted(x, t + edges[0]), np.searchsorted(x, t + edges[-1])
        rel = np.concatenate([x[i:j] - t0 for i, j, t0 in zip(a, b, t)]) if len(t) else np.zeros(0)
        H += np.histogram(rel, bins=edges)[0]
    H = smooth((H / (len(trains_g) * max(len(t), 1)))[None], SG)[0]; lag = (edges[:-1] + 0.005) * 1000
    b = H[(lag >= base[0]) & (lag < base[1])].mean()
    return H / b - 1 if b > 0 else np.full_like(H, np.nan), lag


def win_counts(trains_g, t, a_ms, b_ms):
    return sum(np.searchsorted(x, t + b_ms / 1000) - np.searchsorted(x, t + a_ms / 1000) for x in trains_g) / len(trains_g)


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        P = pd.read_parquet(PE / f"{stem}.parquet"); upf = PE / f"{stem}_up.parquet"; ups = pd.read_parquet(upf) if upf.exists() else None
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        grp = np.array([group_of(r, d) for r, d in zip(U.region.astype(str), U.division.astype(str))], dtype=object)
        need = [u for u in range(len(U)) if grp[u] is not None]
        if not need:
            return stem, "no unit in any group"
        SP = {}
        for p in dict.fromkeys(probes[need]):
            SP[p] = AP.spikes_for(s, e, p, [int(cids[u]) for u in need if probes[u] == p])
        G = {g: [np.asarray(SP[probes[u]][int(cids[u])], float) for u in need if grp[u] == g] for g in set(grp[need])}
        G = {g: v for g, v in G.items() if len(v) >= MIN_UNITS}
        ti = D.trial_info(s, e); ev_rows, tr_rows, pa_rows = [], [], []
        P["egrp"] = np.where(P.region.str.startswith(("VIS", "RSP")), "posterior", "other")
        for st in "WNR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo):
                continue
            for eg in ("posterior", "other"):                                # A. event-triggered
                d = P[(P.kind == "event") & (P.state == st) & (P.egrp == eg)].sort_values("onset"); keep = []
                for r in d.itertuples():
                    if keep and r.onset - keep[-1][0] < MERGE_MS / 1000: continue
                    keep.append((r.onset, r.probe))
                t = []
                for tt, pr in keep:
                    a, b = tt + EV_WIN[0] / 1000, tt + EV_WIN[1] / 1000; w = np.searchsorted(lo, a, side="right") - 1
                    if w < 0 or b > hi[w]: continue
                    if st == "N":
                        if ups is None: continue
                        u = ups[ups.probe == pr]
                        if not ((u.lo <= a) & (u.hi >= tt)).any(): continue
                    t.append(tt)
                t = np.array(t)
                if len(t) < 10:
                    continue
                for g, tr in G.items():
                    y, lag = trace(tr, t, EV_WIN, EV_BASE)
                    ev_rows.append(dict(session=stem, mouse=s, state=st, events=eg, group=g, n_units=len(tr), n_events=len(t), trace=y.tolist()))
                per = pd.DataFrame({g: win_counts(tr, t, -200, 0) - win_counts(tr, t, -500, -300) for g, tr in G.items()})
                tr_rows.append(per.assign(session=stem, mouse=s, state=st, events=eg, onset=t))
            if "SNr" in G:                                                   # B. SNr-pause-triggered
                X = [np.histogram(np.concatenate([x[(x >= l) & (x < h)] for x in G["SNr"]]), bins=np.arange(l, h + 0.005, 0.01))[0].astype(float) for l, h in zip(lo, hi)]
                S = [smooth(x[None], 5.0)[0] for x in X]; allv = np.concatenate(S); mu, sd = allv.mean(), max(allv.std(), 1e-9)
                post_on = np.sort(P[(P.kind == "event") & (P.state == st) & (P.egrp == "posterior")].onset.to_numpy())
                for kind, sign in (("pause", -1), ("surge", 1)):
                    on = []
                    for (l, h), sv in zip(zip(lo, hi), S):
                        zz = (sv - mu) / sd; m = (zz < -K_PAUSE) if sign < 0 else (zz > K_PAUSE)
                        k = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); last = -np.inf
                        for a_, b_ in zip(k[::2], k[1::2]):
                            if (b_ - a_) * 10 < PAUSE_MIN_MS: continue
                            tt = l + a_ * 0.01
                            if tt + PAUSE_WIN[0] / 1000 < l or tt + PAUSE_WIN[1] / 1000 > h or tt - last < 1.0: continue
                            on.append(tt); last = tt
                    on = np.array(on)
                    if len(on) < 10:
                        continue
                    rec = dict(session=stem, mouse=s, state=st, kind=kind, n_snr=len(G["SNr"]), n=len(on),
                               post_events_after=int(sum(np.sum((post_on >= x) & (post_on < x + 0.5)) for x in on)),
                               post_events_before=int(sum(np.sum((post_on >= x - 0.5) & (post_on < x)) for x in on)))
                    for g, tr in G.items():
                        y, lag = trace(tr, on, PAUSE_WIN, PAUSE_BASE); rec[f"trace_{g}"] = y.tolist(); rec[f"n_{g}"] = len(tr)
                    pa_rows.append(rec)
        OUT.mkdir(parents=True, exist_ok=True)
        if ev_rows: pd.DataFrame(ev_rows).to_parquet(OUT / f"{stem}_events.parquet", index=False)
        if tr_rows: pd.concat(tr_rows, ignore_index=True).to_parquet(OUT / f"{stem}_pertrial.parquet", index=False)
        if pa_rows: pd.DataFrame(pa_rows).to_parquet(OUT / f"{stem}_pauses.parquet", index=False)
        return stem, f"ok (groups {sorted(G)}, {len(ev_rows)} event traces, {len(pa_rows)} pause/surge sets, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists() and (RUN / f"{x}.npz").exists()]
    print(f"{len(stems)} sessions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
