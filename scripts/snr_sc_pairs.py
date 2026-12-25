"""SNr -> SC unit pairs: are the SC units that SNr suppresses released before posterior cortical events?

Pairs: every SNr unit x SC unit (deep/intermediate SCm: SCig, SCiw, SCdg, SCdw; superficial SCs: SCsg, SCop, SCzo) of a session.
Suppression, per state (stimulus-free windows): the part of the 25 ms jitter-corrected CCG in which the SC unit fires AFTER the SNr unit
(lags +1..+13 ms), from the stored block terms (outputs/all_pairs/: after minus before; outputs/all_pairs_pos/: after), per window,
normalised by the window's trials and sqrt(rate x rate); z = mean / (SD / sqrt(windows)). Suppressed pair: z < -Z; excited: z > +Z.
Events: those of `scripts/detect_persistent_events.py` detected in posterior cortex (visual areas, RSP), per state, onsets merged within
MERGE_MS, [onset - 500, onset + 300] ms in stimulus-free stretches (NREM: [onset - 500, onset] inside one UP state of the detecting probe).
Per unit and event: spikes in [-200, 0) ms minus [-500, -300) ms; per unit the mean, relative to its baseline count. Per pair: the
correlation across events of the two units' changes.
Output (git-ignored): outputs/snr_sc_pairs/<session>.parquet, one row per pair and state. Process name ctxflow_snrpairs:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_snrpairs -B \\
        scripts/snr_sc_pairs.py --workers 3 > outputs/snr_sc_pairs/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402

PE, RUN, POS, FE, OUT = (ROOT / "outputs" / x for x in ("persistent_events", "all_pairs", "all_pairs_pos", "fast_edges", "snr_sc_pairs"))
SCM, SCS = {"SCig", "SCiw", "SCdg", "SCdw", "SCm"}, {"SCsg", "SCop", "SCzo", "SCs"}
L, Z, MERGE_MS, MIN_EVENTS = 25, 2.5, 200, 10


def pair_index(i, j, n):
    i, j = np.minimum(i, j), np.maximum(i, j)
    return i * n - i * (i + 1) // 2 + (j - i - 1)


def onsets(P, st, lo, hi, ups):
    d = P[(P.kind == "event") & (P.state == st) & P.region.str.startswith(("VIS", "RSP"))].sort_values("onset"); keep, out = [], []
    for r in d.itertuples():
        if keep and r.onset - keep[-1][0] < MERGE_MS / 1000: continue
        keep.append((r.onset, r.probe))
    for t, pr in keep:
        a, b = t - 0.5, t + 0.3; w = np.searchsorted(lo, a, side="right") - 1
        if w < 0 or b > hi[w]: continue
        if st == "N":
            if ups is None: continue
            u = ups[ups.probe == pr]
            if not ((u.lo <= a) & (u.hi >= t)).any(): continue
        out.append(t)
    return np.array(out)


def one_session(stem):
    t0 = time.time(); s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True); reg = U.region.astype(str).to_numpy(); n = len(U)
        snr = np.flatnonzero(reg == "SNr"); sc = np.flatnonzero(np.isin(reg, list(SCM | SCS)))
        if not len(snr) or not len(sc):
            return stem, "no SNr or no SC units"
        z = np.load(RUN / f"{stem}.npz"); zp = np.load(POS / f"{stem}.npz")
        ii, jj = np.meshgrid(snr, sc, indexing="ij"); ii, jj = ii.ravel(), jj.ravel(); k = pair_index(ii, jj, n)
        d, dp = z[f"free_d{L}"][:, k].astype(np.float64), zp[f"free_d{L}"][:, k].astype(np.float64)
        after = np.where(ii < jj, dp, dp - d)           # SC after SNr: positive lags when SNr is the lower index, else the negative-lag part
        fs, spk, ntr = z["free_state"].astype(str), z["free_spk"], z["free_ntr"]
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        need = np.unique(np.r_[snr, sc]); SP = {p: AP.spikes_for(s, e, p, [int(cids[u]) for u in need if probes[u] == p]) for p in dict.fromkeys(probes[need])}
        tr = {u: np.asarray(SP[probes[u]][int(cids[u])], float) for u in need}
        P = pd.read_parquet(PE / f"{stem}.parquet"); upf = PE / f"{stem}_up.parquet"; ups = pd.read_parquet(upf) if upf.exists() else None
        ti = D.trial_info(s, e); rows = []
        for st in "WNR":
            sel = np.flatnonzero(fs == st)
            if sel.size < 10: continue
            fr = spk[sel].sum(0) / ntr[sel].sum(); fr_blk = spk[sel] / np.maximum(ntr[sel], 1)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                a = after[sel] / ntr[sel][:, None] / np.sqrt(fr[ii] * fr[jj])[None, :]
            zz = np.nanmean(a, 0) / (np.nanstd(a, 0) / np.sqrt(np.isfinite(a).sum(0)))
            lo, hi = D.state_windows(ti, st); t = onsets(P, st, lo, hi, ups) if len(lo) else np.array([])
            ch = {}
            if len(t) >= MIN_EVENTS:
                for u in need:
                    x = tr[u]; pre = np.searchsorted(x, t) - np.searchsorted(x, t - 0.2); base = np.searchsorted(x, t - 0.3) - np.searchsorted(x, t - 0.5)
                    ch[u] = (pre - base, base)
            for q in range(len(k)):
                i_, j_ = int(ii[q]), int(jj[q])
                rec = dict(session=stem, mouse=s, state=st, snr=i_, sc=j_, sc_layer="SCm" if reg[j_] in SCM else "SCs", z_after=float(zz[q]),
                           cls="suppressed" if zz[q] < -Z else ("excited" if zz[q] > Z else "neither"), rate_snr=float(fr[i_]), rate_sc=float(fr[j_]),
                           n_events=len(t))
                if ch:
                    (di, bi), (dj, bj) = ch[i_], ch[j_]
                    rec.update(snr_rel=float(di.mean() / max(bi.mean(), 1e-9)), sc_rel=float(dj.mean() / max(bj.mean(), 1e-9)),
                               r_event=float(np.corrcoef(di, dj)[0, 1]) if di.std() > 0 and dj.std() > 0 else np.nan)
                rows.append(rec)
        if not rows:
            return stem, "no state with enough windows"
        OUT.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows)
        tmp = OUT / f".tmp_{stem}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        c = df.groupby("cls").size().to_dict()
        return stem, f"ok ({len(snr)} SNr x {len(sc)} SC units, classes {c}, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--only", default=""); a = ap.parse_args()
    stems = [f.name.replace("_units.parquet", "") for f in sorted(FE.glob("*_units.parquet")) if a.only in f.name]
    keep = []
    for x in stems:
        U = pd.read_parquet(FE / f"{x}_units.parquet")
        if (U.region == "SNr").any() and U.region.isin(list(SCM | SCS)).any() and (PE / f"{x}.parquet").exists() and (POS / f"{x}.npz").exists():
            keep.append(x)
    print(f"{len(keep)} sessions with SNr and SC units", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, x): x for x in keep}
        for i, c in enumerate(as_completed(fut), 1):
            x, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(keep)}] {x}: {msg}", flush=True)


if __name__ == "__main__":
    main()
