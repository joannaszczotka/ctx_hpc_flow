"""Fast directed flow in the stimulus response window (0-200 ms after onset) against spontaneous activity, per stimulus type and state.

Input: outputs/response_window/all/<session>.npz (scripts/response_window_pairs.py --all): every stimulus type x state on
0-200 ms trials, and every stimulus-free window of W, N, R, IS, D cut into 200 ms pseudo-trials (one block per window).
Per session, condition = state x stimulus type (click, flash, puff; never pooled) with >= MIN_TR trials (the all-pairs
minimum); spontaneous = all stimulus-free windows of the same state (of NREM for "Arousal from N"). Units >= MIN_HZ (Hz over
200 ms trials) in the condition and in the spontaneous windows. 25 ms jitter, weight over +-13 ms.
  pathways      mean directed weight A -> B (positive = A leads) over all trials of the condition and over all spontaneous
                windows, for major division pairs and sensory routes (visual thalamus LGd/LGv/LP, somatosensory thalamus
                VPM/VPL/PO/PoT, visual cortex VIS*, somatosensory cortex SSp/SSs, superficial SC).
  shared order  region-pair mean weights (regions with >= MIN_REG_UNITS units); evoked trials split into alternate blocks
                (a, b), spontaneous windows into alternate windows (s1, s2); Spearman correlation across region pairs:
                rel_ev = r(a, b), rel_sp = r(s1, s2), cross = mean(r(a, s2), r(b, s1)), shared = cross / sqrt(rel_ev rel_sp)
                (1 = the evoked region-pair order is the spontaneous one up to noise), when both reliabilities exceed MIN_REL;
                all region pairs and per division-pair class (>= MIN_RP region pairs).
Outputs (git-ignored): outputs/window200_flow/<session>.parquet. Process name ctxflow_win200:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_win200 -B \\
        scripts/window200_flow.py --workers 8 > outputs/window200_flow/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from theta_pairs import atlas_division, DIV                               # noqa: E402

IN, OUT = ROOT / "outputs" / "response_window" / "all", ROOT / "outputs" / "window200_flow"
STATES, STIMS = ["W", "N", "R", "D", "Arousal from N"], ["click", "flash", "puff"]
WIN, MIN_TR, MIN_HZ, MIN_REL, MIN_PAIRS, MIN_REG_UNITS, MIN_RP = 0.2, 5, 0.5, 0.05, 50, 5, 10
MAIN_DIV = ["Isocortex", "HPF", "TH", "MB", "STR"]


def sensory(r):
    if r.startswith("VIS") and not r.startswith("VISC"): return "VISctx"
    if r.startswith("SSp") or r.startswith("SSs"): return "SSctx"
    if r.startswith("AUD"): return "AUDctx"
    if r in ("LGd", "LGv", "LP"): return "visTH"
    if r in ("VPM", "VPL", "PO", "PoT"): return "somTH"
    if r in ("MGd", "MGv", "MGm"): return "audTH"
    if r in ("SCsg", "SCop", "SCzo"): return "SCs"
    return ""


ROUTES = [("visTH", "VISctx"), ("somTH", "SSctx"), ("visTH", "SSctx"), ("somTH", "VISctx"), ("visTH", "SCs"), ("SCs", "VISctx")]


def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[ok], b[ok])[0]) if ok.sum() >= MIN_PAIRS else np.nan


def sp2(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[ok], b[ok])[0]) if ok.sum() >= MIN_RP else np.nan


def wts(d, spk, ntr, sel, ia, ib):
    fr = spk[sel].sum(0) / (ntr[sel].sum() * WIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        return d[sel].sum(0, dtype=np.float64) / ntr[sel].sum() / np.sqrt(fr[ia] * fr[ib]) / 13, fr   # Jia et al.: mean over the 13 lags


def pick(blocks, ntr, target, rng):
    o = rng.permutation(blocks); c = np.cumsum(ntr[o])
    return o[: min(int(np.searchsorted(c, target)) + 1, len(o))]


def one_session(f):
    t0 = time.time(); stem = f.stem
    try:
        division = atlas_division()
        z = np.load(f)
        reg = z["units_region_base"].astype(str); n = len(reg); ia, ib = np.triu_indices(n, 1)
        div = np.array([division(r) for r in reg]); sen = np.array([sensory(r) for r in reg])
        oi = np.array([DIV.index(d) if d in DIV else 99 for d in div])
        sd, ss, snt, sst, ssm = z["stim_d25"], z["stim_spk"], z["stim_ntr"], z["stim_state"], z["stim_stimulus"]
        fd, fs, fnt, fst = z["free_d25"], z["free_spk"], z["free_ntr"], z["free_state"]
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        sw = oi[ia] > oi[ib]; da = np.where(sw, div[ib], div[ia]); db = np.where(sw, div[ia], div[ib]); sg = np.where(sw, -1.0, 1.0)
        dcls = np.char.add(np.char.add(da, " × "), db)
        rows = []
        for st in STATES:
            base = st.replace("Arousal from ", "")
            F = np.flatnonzero(fst == base)
            for stim in STIMS:
                E = np.flatnonzero((sst == st) & (ssm == stim))
                if snt[E].sum() < MIN_TR or F.size < 2:
                    continue
                w_all, fr_e = wts(sd, ss, snt, E, ia, ib); w_sp, fr_s = wts(fd, fs, fnt, F, ia, ib)
                ok_u = (fr_e >= MIN_HZ) & (fr_s >= MIN_HZ); okp = ok_u[ia] & ok_u[ib] & np.isfinite(w_all) & np.isfinite(w_sp)
                info = dict(state=st, stimulus=stim, trials=int(snt[E].sum()), spont_trials=int(fnt[F].sum()))
                # shared order at the region-pair level
                cnt = pd.Series(reg[ok_u]).value_counts(); good = np.array(sorted(cnt.index[cnt >= MIN_REG_UNITS]))
                if good.size >= 3 and E.size >= 2:
                    fr_ = reg[ia] > reg[ib]; RA = np.where(fr_, reg[ib], reg[ia]); RB = np.where(fr_, reg[ia], reg[ib]); sgr = np.where(fr_, -1.0, 1.0)
                    m_ = okp & (RA != RB) & np.isin(RA, good) & np.isin(RB, good)
                    key = np.char.add(np.char.add(RA[m_], "|"), RB[m_])
                    dA = np.array([division(r) for r in RA[m_]]); dB = np.array([division(r) for r in RB[m_]])
                    kcls = np.where(np.array([DIV.index(x) if x in DIV else 99 for x in dA]) <= np.array([DIV.index(x) if x in DIV else 99 for x in dB]),
                                    np.char.add(np.char.add(dA, " × "), dB), np.char.add(np.char.add(dB, " × "), dA))
                    V = {}
                    for nm, (dd, sp_, nt_, bl) in {"a": (sd, ss, snt, E[0::2]), "b": (sd, ss, snt, E[1::2]), "s1": (fd, fs, fnt, F[0::2]), "s2": (fd, fs, fnt, F[1::2])}.items():
                        w_, _ = wts(dd, sp_, nt_, bl, ia, ib)
                        V[nm] = pd.Series((w_ * sgr)[m_]).groupby(key).mean()
                    kc = pd.Series(kcls).groupby(key).first()
                    for g in ["all"] + sorted(set(kc)):
                        idx = kc.index if g == "all" else kc.index[kc == g]
                        if len(idx) < MIN_RP:
                            continue
                        v = {k_: V[k_].reindex(idx).to_numpy() for k_ in V}
                        r_ev, r_sp = sp2(v["a"], v["b"]), sp2(v["s1"], v["s2"])
                        cross = np.nanmean([sp2(v["a"], v["s2"]), sp2(v["b"], v["s1"])])
                        rows.append(dict(kind="shared", group=g, n_region_pairs=len(idx), rel_ev=r_ev, rel_sp=r_sp, cross=cross,
                                         shared=cross / np.sqrt(r_ev * r_sp) if (r_ev > MIN_REL and r_sp > MIN_REL) else np.nan, **info))
                # pathways: division pairs (DIV order) and sensory routes
                for c in MAIN_DIV:
                    for c2 in MAIN_DIV[MAIN_DIV.index(c) + 1:]:
                        m_ = okp & (da == c) & (db == c2)
                        if m_.sum() >= 20:
                            rows.append(dict(kind="path", group=f"{c}→{c2}", n_pairs=int(m_.sum()), w_ev=float(np.mean((w_all * sg)[m_])),
                                             w_sp=float(np.mean((w_sp * sg)[m_])), **info))
                for a_, b_ in ROUTES:
                    fwd = okp & (sen[ia] == a_) & (sen[ib] == b_); bwd = okp & (sen[ia] == b_) & (sen[ib] == a_)
                    k = int(fwd.sum() + bwd.sum())
                    if k >= 20:
                        rows.append(dict(kind="path", group=f"{a_}→{b_}", n_pairs=k,
                                         w_ev=float((w_all[fwd].sum() - w_all[bwd].sum()) / k), w_sp=float((w_sp[fwd].sum() - w_sp[bwd].sum()) / k), **info))
        if not rows:
            return stem, "no condition with enough trials"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).assign(session=stem, subject=stem.split("_")[0]).to_parquet(OUT / f"{stem}.parquet")
        return stem, f"ok ({n} units, {time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted((f for f in IN.glob("*.npz") if not f.name.endswith(".tmp.npz")), key=lambda f: -f.stat().st_size)
    if a.only:
        files = [f for f in files if f.stem in a.only]
    files = [f for f in files if not (OUT / f"{f.stem}.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(files)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, f) for f in files]), 1):
            stem, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(files)}] {stem}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
