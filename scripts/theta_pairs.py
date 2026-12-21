"""Do hippocampal theta phases explain the directed pair weights? All unit pairs, brain-wide, per state.

Per session: the scoring 'HC' channel (flowccg.theta.load_hc); band = the session's REM theta peak +- 2 Hz (as in
scripts/rem_theta_phase.py, taken from outputs/theta/sessions.csv when there), used for every state. Windows: the stimulus-
free windows of scripts/all_pairs.py (flowccg.data.state_windows; the whole 1 s pseudo-trials of each window = one block
of its free_* arrays). Units: the curated single units of outputs/all_pairs/<session>.npz.

Per unit and state: spikes, rate, PPC1 across windows, resultant vector m (length R, preferred phase), Rayleigh p.
Theta-only prediction of a pair's directed weight: for rates lambda (1 + 2 R cos(theta - phi)), the CCG has the theta term
2 R_i R_j cos(w tau - (phi_j - phi_i)); the weight (mean over lags 1..W minus mean over -W..-1, normalised as in all_pairs.py) is then
    pred_ij = 4e-6 (S_W / W) sqrt(fr_i fr_j) Im(conj(m_i) m_j),   S_W = sum_{tau=1..W} sin(2 pi f tau / 1000 s),
positive when unit i fires earlier on the cycle (i leads j), as the observed weights (both as Jia et al.'s mean over the W
lags). The 25 ms jitter removes most of a
theta-rate modulation, the 200 ms jitter keeps it, so the prediction is meant for the slow weight (both are reported).
Cross-validation: windows split into odd and even; phases, R and rates from one half predict the observed weights of the
other half (r_theta), against the split-half reliability of the observed weights themselves (r_rel = odd vs even).
Units >= MIN_HZ in the state; pair class = the two units' major divisions (HPF also by subfield, from histology).
Outputs (git-ignored) in outputs/theta_pairs/: <session>_units.parquet, <session>_pairs.parquet, <session>.json.
Process name ctxflow_thetapairs:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_thetapairs -B \\
        scripts/theta_pairs.py --workers 8 > outputs/theta_pairs/run.log 2>&1
"""
import argparse, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                            # noqa: E402
from flowccg import theta as TH                                          # noqa: E402

RUN, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "theta_pairs"
STATES, LS, MIN_HZ, MIN_PAIRS = ["W", "N", "R"], {25: 13, 200: 100}, 0.5, 50
DIV = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]
ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"


def atlas_division():
    st = pd.read_csv(ATLAS / "structures.csv")
    acr_id = dict(zip(st.acronym, st.id))
    path = {int(i): [int(x) for x in str(p).strip("/").split("/") if x] for i, p in zip(st.id, st.structure_id_path)}
    excl = {acr_id["fiber tracts"], acr_id["VS"]}
    div_id = {d: acr_id[d] for d in DIV}

    def division(acr):
        i = acr_id.get(acr)
        if i is None or any(x in path[i] for x in excl):
            return "other"
        return next((d for d in DIV if div_id[d] in path[i]), "other")
    return division


def subfield(h):
    h = str(h)
    for k in ("CA1", "CA2", "CA3"):
        if h.startswith(k):
            return k
    if h.startswith("DG"):
        return "DG"
    if h.split("-")[0] in ("SUB", "ProS", "PRE", "POST", "PAR"):
        return "Subicular"
    return "HPF other"


def theta_band(s, e, x, fs, t0, ti):
    f_ = ROOT / "outputs" / "theta" / "sessions.csv"
    if f_.exists():
        q = pd.read_csv(f_)
        q = q[(q.subject == s) & (q.experiment == e) & (q.status == "ok")]
        if len(q) and np.isfinite(q.peak_R.iloc[0]):
            return float(q.peak_R.iloc[0]), (float(q.band_lo.iloc[0]), float(q.band_hi.iloc[0]))
    lo, hi = D.state_windows(ti, "R")
    f, P = TH.band_power(x, fs, lo, hi, t0)
    if f is None:
        raise ValueError("no REM windows for the theta peak")
    pk = TH.theta_peak(f, P)
    return pk, (pk - 2.0, pk + 2.0)


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_PAIRS:
        return np.nan, np.nan
    return float(stats.spearmanr(a[ok], b[ok])[0]), float(np.corrcoef(a[ok], b[ok])[0, 1])


def one_session(f):
    t0_ = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        division = atlas_division()
        z = np.load(f)
        t0, fs, x = TH.load_hc(s, e)
        ti = D.trial_info(s, e)
        f0, band = theta_band(s, e, x, fs, t0, ti)
        za = TH.analytic(x, fs, band)
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        reg, hist = z["units_region_base"].astype(str), z["units_histology"].astype(str)
        divs = np.array([division(r) for r in reg])
        cls = np.array([("HPF " + subfield(h)) if d == "HPF" else d for d, h in zip(divs, hist)])
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        trains = [SP[p][int(c)] for p, c in zip(probes, cids)]
        n = len(trains); ia, ib = np.triu_indices(n, 1)
        fst, fnt, fsp = z["free_state"], z["free_ntr"], z["free_spk"]
        urows, prows, halves = [], [], {}
        for st in STATES:
            blk = np.flatnonzero(fst == st)
            if blk.size < 8:
                continue
            lo, hi = D.state_windows(ti, st); k = np.floor(hi - lo); keep = k >= 1
            lo, hi = lo[keep], lo[keep] + k[keep]
            if lo.size != blk.size or not np.array_equal(k[keep].astype(int), fnt[blk]):
                raise ValueError(f"{st}: {lo.size} windows vs {blk.size} blocks")
            par = np.arange(lo.size) % 2                                   # 0 = even windows, 1 = odd
            T_h = np.array([fnt[blk][par == h].sum() for h in (0, 1)], float)
            M = np.full((2, n), np.nan + 0j); FR = np.zeros((2, n)); full = []
            for u, ts in enumerate(trains):
                w = TH.window_of(ts, lo, hi); inw = w >= 0
                ph = TH.spike_phasors(za, t0, fs, ts[inw]); wu = w[inw]
                L_ = TH.locking(ph, wu, lo.size); L_["fr"] = inw.sum() / T_h.sum(); full.append(L_)
                for h in (0, 1):
                    sel = (par[wu] == h) & np.isfinite(ph)
                    FR[h, u] = sel.sum() / T_h[h]
                    M[h, u] = ph[sel].mean() if sel.any() else np.nan
            U = pd.DataFrame(full).assign(state=st, unit=np.arange(n), probe=probes, cluster_id=cids, region_base=reg,
                                          histology=hist, division=divs, cls=cls)
            urows.append(U)
            halves[st] = (blk, par, M, FR, U.fr.to_numpy(), U.R.to_numpy() * np.exp(1j * U.phase.to_numpy()))
        if not halves:
            return stem, "no state with enough stimulus-free windows"
        for L, W in LS.items():
            d = z[f"free_d{L}"]
            S_W = np.sin(2 * np.pi * f0 * np.arange(1, W + 1) / 1000.0).sum()
            for st, (blk, par, M, FR, fr_full, m_full) in halves.items():
                w_h = []
                for h in (0, 1):
                    b = blk[par == h]; frb = fsp[b].sum(0) / fnt[b].sum()
                    with np.errstate(divide="ignore", invalid="ignore"):
                        w_h.append(d[b].sum(0, dtype=np.float64) / fnt[b].sum() / np.sqrt(frb[ia] * frb[ib]) / W)
                frf = fsp[blk].sum(0) / fnt[blk].sum()
                with np.errstate(divide="ignore", invalid="ignore"):
                    w_full = d[blk].sum(0, dtype=np.float64) / fnt[blk].sum() / np.sqrt(frf[ia] * frf[ib]) / W
                pred = [4e-6 * S_W / W * np.sqrt(FR[h, ia] * FR[h, ib]) * np.imag(np.conj(M[h, ia]) * M[h, ib]) for h in (0, 1)]
                pred_full = 4e-6 * S_W / W * np.sqrt(fr_full[ia] * fr_full[ib]) * np.imag(np.conj(m_full[ia]) * m_full[ib])
                ok = (frf[ia] >= MIN_HZ) & (frf[ib] >= MIN_HZ) & np.isfinite(w_full)
                ca, cb = cls[ia], cls[ib]; da, db = divs[ia], divs[ib]
                order = {c: i for i, c in enumerate(DIV + ["other"])}
                swap = np.array([order.get(a_, 99) > order.get(b_, 99) for a_, b_ in zip(da, db)])
                dcls = np.where(swap, np.char.add(np.char.add(db, " × "), da), np.char.add(np.char.add(da, " × "), db))
                groups = {"all": ok}
                for c in np.unique(dcls[ok]):
                    groups[c] = ok & (dcls == c)
                hp = ok & (da == "HPF") & (db == "HPF")
                for c in np.unique(np.char.add(np.char.add(ca[hp], " × "), cb[hp])):
                    groups["HPF: " + c] = hp & (np.char.add(np.char.add(ca, " × "), cb) == c)
                for g, m_ in groups.items():
                    if m_.sum() < MIN_PAIRS:
                        continue
                    r_rel = corr(w_h[0][m_], w_h[1][m_]); r_t1 = corr(pred[1][m_], w_h[0][m_]); r_t2 = corr(pred[0][m_], w_h[1][m_])
                    r_same = corr(pred_full[m_], w_full[m_])
                    x_, y_ = np.concatenate([pred[1][m_], pred[0][m_]]), np.concatenate([w_h[0][m_], w_h[1][m_]])
                    okk = np.isfinite(x_) & np.isfinite(y_)
                    slope = float(np.sum(x_[okk] * y_[okk]) / np.sum(x_[okk] ** 2)) if okk.sum() else np.nan
                    sg = np.isfinite(pred_full[m_]) & (pred_full[m_] != 0)
                    prows.append(dict(state=st, L=L, group=g, n_pairs=int(m_.sum()), r_rel=r_rel[0], r_rel_p=r_rel[1],
                                      r_theta=np.nanmean([r_t1[0], r_t2[0]]), r_theta_p=np.nanmean([r_t1[1], r_t2[1]]),
                                      r_theta_same=r_same[0], slope=slope,
                                      sign_agree=float(np.mean(np.sign(pred_full[m_][sg]) == np.sign(w_full[m_][sg]))) if sg.any() else np.nan))
            del d
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(urows, ignore_index=True).assign(session=stem, subject=s, f_theta=f0).to_parquet(OUT / f"{stem}_units.parquet")
        pd.DataFrame(prows).assign(session=stem, subject=s, f_theta=f0).to_parquet(OUT / f"{stem}_pairs.parquet")
        (OUT / f"{stem}.json").write_text(json.dumps(dict(session=stem, f_theta=f0, band=band, n_units=n, seconds=round(time.time() - t0_))))
        return stem, f"ok ({n} units, theta {f0:.2f} Hz, states {list(halves)}, {time.time() - t0_:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in RUN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only:
        files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}_pairs.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {stem}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
