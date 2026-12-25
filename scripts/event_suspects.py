"""Who rises before persistent endogenous events? A unit-level pre-onset ramp test and event-by-event leaders, per state.

Onsets: `scripts/detect_persistent_events.py` (outputs/persistent_events/), per session and state (W, N = within NREM UP states, R):
all populations' events, onsets within MERGE_MS merged (the earliest, keeping its population's probe), kept when [onset - BASE[0],
onset + SEARCH[1]) lies inside the state's stimulus-free stretches; in NREM, [onset - BASE[0], onset) must also lie inside one UP
state of that probe (outputs/persistent_events/<session>_up.parquet), so no DOWN state enters the baseline. No random moments: every
unit and region is compared with its own activity before the event.
Unit ramp: per unit, spikes in PRE (ms before onset) minus spikes in BASE (equal length), event by event; Wilcoxon signed-rank across
events in both directions: early-up unit = p(increase) < P_EARLY, early-down unit = p(decrease) < P_EARLY (an inhibitory output such as
SNr can act by pausing). Units >= MIN_HZ in the state's events.
Event-by-event leader: per region with >= MIN_UNITS units, the population count in 20 ms bins over SEARCH, against that event's BASE
bins (mean, SD); a region rises at the first bin of two consecutive bins above mean + K_SD x SD, and dips at the first of two below
mean - K_SD x SD (SD floored at 1 spike); the rise leader is the region rising first and the dip leader the region dipping first (ties:
the larger excursion). Expected leads of a region = sum over events of 1 / (regions crossing in that event), i.e. if the regions that
crossed did so in random order.
Output (git-ignored): outputs/event_suspects/<session>_units.parquet (unit x state) and <session>_leaders.parquet (event x state, with
each region's crossing time). Process name ctxflow_suspects:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_suspects -B \\
        scripts/event_suspects.py --workers 4 > outputs/event_suspects/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402

PE, RUN, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "fast_edges", "event_suspects"))
MERGE_MS, BASE, PRE, SEARCH = 200, (500, 300), (200, 0), (-300, 100)       # BASE / PRE: ms before onset; SEARCH: ms from onset
MIN_HZ, P_EARLY, MIN_UNITS, K_SD, BIN_L = 0.5, 0.01, 5, 2.0, 20
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB"}
DIVS_OK = ("Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB")


def onsets(P, st, lo, hi, ups):
    d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); keep = []
    for r in d.itertuples():
        if keep and r.onset - keep[-1][0] < MERGE_MS / 1000:
            continue
        keep.append((r.onset, r.probe))
    out = []
    for t, pr in keep:
        a, b = t - BASE[0] / 1000, t + SEARCH[1] / 1000; w = np.searchsorted(lo, a, side="right") - 1
        if w < 0 or b > hi[w]:
            continue
        if st == "N":
            u = ups[ups.probe == pr]
            if not ((u.lo <= a) & (u.hi >= t)).any():
                continue
        out.append(t)
    return np.array(out)


def counts(x, t, a_ms, b_ms):
    """Spikes of one unit in [t + a_ms, t + b_ms) for every onset t."""
    return np.searchsorted(x, t + b_ms / 1000) - np.searchsorted(x, t + a_ms / 1000)


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        P = pd.read_parquet(PE / f"{stem}.parquet"); upf = PE / f"{stem}_up.parquet"; ups = pd.read_parquet(upf) if upf.exists() else None
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
        reg = U.region.replace(ALIAS).to_numpy(); div = U.division.to_numpy(); ti = D.trial_info(s, e)
        urows, lrows = [], []
        edges = np.arange(SEARCH[0], SEARCH[1] + 1, BIN_L); nb = int((BASE[0] - BASE[1]) / BIN_L)
        for st in "WNR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo) or (st == "N" and ups is None):
                continue
            t = onsets(P, st, lo, hi, ups)
            if len(t) < 10:
                continue
            fr = np.array([counts(x, t, -BASE[0], SEARCH[1]).sum() for x in trains]) / (len(t) * (BASE[0] + SEARCH[1]) / 1000)
            ok = (fr >= MIN_HZ) & np.isin(div, DIVS_OK)
            for u in np.flatnonzero(ok):
                pre = counts(trains[u], t, -PRE[0], -PRE[1]); base = counts(trains[u], t, -BASE[0], -BASE[1]); dlt = pre - base
                nz = np.any(dlt != 0)
                pu = wilcoxon(dlt, alternative="greater").pvalue if nz else 1.0; pd_ = wilcoxon(dlt, alternative="less").pvalue if nz else 1.0
                urows.append(dict(session=stem, mouse=s, state=st, unit=int(u), region=reg[u], division=div[u], rate=float(fr[u]), n_events=len(t),
                                  delta=float(np.mean(dlt)), rel=float(np.mean(dlt) / max(np.mean(base), 1e-9)), p_up=float(pu), p_down=float(pd_),
                                  early_up=bool(pu < P_EARLY and np.mean(dlt) > 0), early_down=bool(pd_ < P_EARLY and np.mean(dlt) < 0)))
            regs = [r for r in np.unique(reg[ok]) if np.sum(ok & (reg == r)) >= MIN_UNITS]
            cross = {}
            for r in regs:
                us = np.flatnonzero(ok & (reg == r))
                H = np.stack([sum(np.stack([counts(trains[u], t, a, a + BIN_L) for u in us]), 0) for a in edges[:-1]], 1)            # events x bins
                Bb = np.stack([sum(np.stack([counts(trains[u], t, -BASE[0] + k * BIN_L, -BASE[0] + (k + 1) * BIN_L) for u in us]), 0) for k in range(nb)], 1)
                mu, sd = Bb.mean(1), np.maximum(Bb.std(1), 1.0)
                for sign, key in ((1, r), (-1, ("dip", r))):                  # a rise above, or a dip below, the event's own baseline
                    thr = mu + sign * K_SD * sd
                    above = (H > thr[:, None]) if sign > 0 else (H < thr[:, None]); two = above[:, :-1] & above[:, 1:]
                    first = np.where(two.any(1), np.argmax(two, 1), -1)
                    cross[key] = (np.where(first >= 0, edges[np.maximum(first, 0)], np.nan),
                                  np.where(first >= 0, sign * (H[np.arange(len(t)), np.maximum(first, 0)] - thr), np.nan))
            for i, tt in enumerate(t):
                rec = dict(session=stem, mouse=s, state=st, onset=float(tt), n_regions=len(regs))
                for tag, keyf in (("", lambda r: r), ("dip_", lambda r: ("dip", r))):
                    ct = {r: cross[keyf(r)][0][i] for r in regs if np.isfinite(cross[keyf(r)][0][i])}
                    rec[f"{tag}n_crossing"] = len(ct)
                    if ct:
                        m = min(ct.values()); cand = [r for r, v in ct.items() if v == m]
                        rec[f"{tag}leader"] = max(cand, key=lambda r: cross[keyf(r)][1][i]); rec[f"{tag}leader_ms"] = float(m)
                        rec.update({f"{tag}x_{r}": float(v) for r, v in ct.items()})
                if rec["n_crossing"] or rec["dip_n_crossing"]:
                    lrows.append(rec)
        if not urows:
            return stem, "no state with enough events"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(urows).to_parquet(OUT / f"{stem}_units.parquet", index=False)
        pd.DataFrame(lrows).to_parquet(OUT / f"{stem}_leaders.parquet", index=False)
        return stem, f"ok ({len(urows)} unit x state, {len(lrows)} events with a leader, {time.time() - t0:.0f}s)"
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
