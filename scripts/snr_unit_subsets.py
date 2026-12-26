"""SNr unit by unit before persistent endogenous events, wake and REM: do subsets of SNr units rise or pause where the SNr average is flat?

Events, windows and baseline as `scripts/event_slow_ramps.py`: isolated persistent events (onsets merged within 200 ms, nothing in the
4 s before, [onset - 2 s, onset + 0.5 s] inside the state's stimulus-free stretches); BASE -2.0 to -1.5 s; windows 1.5-1.0, 1.0-0.5 and
0.5-0 s before onset. Per unit (>= 0.5 Hz around the state's events), per window: the change per event (spikes in the window minus
spikes in BASE, equal lengths), its mean relative to the baseline count and a two-sided Wilcoxon signed-rank p across events; and the
Spearman correlation, event by event, of that change with the summed change of the session's SC deep/intermediate units (SCm: SCig,
SCiw, SCdg, SCdw) and of its MRN units (>= MIN_POP units each; a unit's own spikes are left out of its population's sum). Units: every
SNr unit, and as reference every other midbrain unit of the same sessions (not SNr, not SCm).
SNr unit labels: firing rate in the state's stimulus-free stretches; stimulus response from W and N trials (>= STIM_MIN per state x
modality): spikes/s 20-150 ms after click, flash or puff onset minus the 1 s before, Wilcoxon p < STIM_P -> pausing (decreases only),
excited (increases only), mixed (both) or none; and whether the unit has >= 1 suppressed SC partner in the same state
(outputs/snr_sc_pairs).
Output (git-ignored): outputs/snr_unit_subsets/<session>.parquet, one row per unit x state. Process name ctxflow_snrunits:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_snrunits -B \\
        scripts/snr_unit_subsets.py --workers 4 > outputs/snr_unit_subsets/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from event_slow_ramps import BASE, WINS, MIN_EVENTS, MIN_HZ, onsets, cnt  # noqa: E402

PE, FE, PAIRS, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "fast_edges", "snr_sc_pairs", "snr_unit_subsets"))
SCM = {"SCig", "SCiw", "SCdg", "SCdw", "SCm"}
MIN_POP, STIM_WIN, STIM_BASE, STIM_P, STIM_MIN = 3, (0.020, 0.150), 1.0, 0.01, 5


def stim_class(x, ti):
    pause = excite = False
    for (st, stim), g in ti.groupby(["state", "stimulus"]):
        if st not in ("W", "N") or stim not in ("flash", "click", "puff") or len(g) < STIM_MIN:
            continue
        t = np.sort(g.ephys_time.to_numpy(float))
        base = (np.searchsorted(x, t) - np.searchsorted(x, t - STIM_BASE)) / STIM_BASE
        early = (np.searchsorted(x, t + STIM_WIN[1]) - np.searchsorted(x, t + STIM_WIN[0])) / (STIM_WIN[1] - STIM_WIN[0])
        dl = early - base
        if np.any(dl != 0) and wilcoxon(dl).pvalue < STIM_P:
            pause |= dl.mean() < 0; excite |= dl.mean() > 0
    return "pausing" if pause and not excite else "excited" if excite and not pause else "mixed" if pause else "none"


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        reg, div = U.region.astype(str).to_numpy(), U.division.astype(str).to_numpy()
        snr = np.flatnonzero(reg == "SNr")
        if not len(snr):
            return stem, "no SNr unit"
        scm, mrn = np.flatnonzero(np.isin(reg, list(SCM))), np.flatnonzero(reg == "MRN")
        ref = np.flatnonzero((div == "MB") & (reg != "SNr") & ~np.isin(reg, list(SCM)))
        need = np.unique(np.r_[snr, scm, mrn, ref]).astype(int)
        SP = {}
        for p, g in U.iloc[need].groupby("probe"):
            SP.update({(p, int(c)): v for c, v in AP.spikes_for(s, e, p, g.cluster_id.astype(int).tolist()).items()})
        tr = {u: np.asarray(SP[(U.probe[u], int(U.cluster_id[u]))], float) for u in need}
        P = pd.read_parquet(PE / f"{stem}.parquet"); ti = D.trial_info(s, e)
        pf = PAIRS / f"{stem}.parquet"; pairs = pd.read_parquet(pf) if pf.exists() else None
        cls = {u: stim_class(tr[u], ti) for u in snr}
        rows = []
        for st in "WR":
            lo, hi = D.state_windows(ti, st)
            if not len(lo):
                continue
            t = onsets(P, st, lo, hi)
            if len(t) < MIN_EVENTS:
                continue
            dur = float(np.sum(hi - lo))
            keep = [u for u in need if cnt(tr[u], t, -2000, 500).sum() / (len(t) * 2.5) >= MIN_HZ]
            base = {u: cnt(tr[u], t, *BASE) for u in keep}
            ch = {u: {k: cnt(tr[u], t, a, b) - base[u] for k, (a, b) in WINS.items()} for u in keep}
            pops = {n: [u for u in grp if u in ch] for n, grp in (("SCm", scm), ("MRN", mrn))}
            pops = {n: v for n, v in pops.items() if len(v) >= MIN_POP}
            popch = {n: {k: sum(ch[u][k] for u in v) for k in WINS} for n, v in pops.items()}
            supp = set(pairs[(pairs.state == st) & (pairs.cls == "suppressed")].snr.astype(int)) if pairs is not None else set()
            for u in keep:
                if reg[u] != "SNr" and u not in ref:
                    continue
                rate = sum(np.searchsorted(tr[u], h) - np.searchsorted(tr[u], l) for l, h in zip(lo, hi)) / dur
                rec = dict(session=stem, mouse=s, state=st, unit=int(u), region=reg[u], snr=bool(reg[u] == "SNr"), n_events=len(t),
                           rate=float(rate), n_scm=len(pops.get("SCm", [])), n_mrn=len(pops.get("MRN", [])))
                if reg[u] == "SNr":
                    rec.update(stim=cls[u], sc_suppressor=bool(u in supp), pairs_tested=pairs is not None)
                for k in WINS:
                    dl = ch[u][k]
                    rec[f"rel {k}"] = float(dl.mean() / max(base[u].mean(), 1e-9))
                    rec[f"p {k}"] = float(wilcoxon(dl).pvalue) if np.any(dl != 0) else 1.0
                    for n, v in pops.items():
                        y = popch[n][k] - (dl if u in v else 0)
                        if len(v) - (u in v) < MIN_POP or dl.std() == 0 or y.std() == 0:
                            rec[f"r_{n} {k}"], rec[f"pr_{n} {k}"] = np.nan, np.nan; continue
                        rho, pv = spearmanr(dl, y); rec[f"r_{n} {k}"], rec[f"pr_{n} {k}"] = float(rho), float(pv)
                rows.append(rec)
        if not rows:
            return stem, "no state with enough isolated events"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows); R.to_parquet(OUT / f"{stem}.parquet", index=False)
        n = R[R.snr].groupby("state").size().to_dict()
        return stem, f"ok (SNr units {n}, SCm {sorted(R.n_scm.unique())}, MRN {sorted(R.n_mrn.unique())}, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.stem for f in sorted(PE.glob("*.parquet")) if not f.stem.endswith(("_up", "_trials", "_cosine")) and a.only in f.stem]
    stems = [x for x in stems if (FE / f"{x}_units.parquet").exists()]
    stems = [x for x in stems if (pd.read_parquet(FE / f"{x}_units.parquet").region.astype(str) == "SNr").any()]
    print(f"{len(stems)} sessions with SNr units", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in stems}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(stems)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
