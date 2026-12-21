"""Thalamus at NREM UP-state onsets and ends: onset definition from cortex, thalamus or hippocampus; per-event lead; nucleus classes.

Per session (all single units of scripts/all_pairs.py; divisions and regions from outputs/sequence_raster/), all NREM stimulus-free
windows. DOWN periods = silences in the pooled train of a detection population longer than max(GAP_MS, K_RATE / pooled rate), so the
chance of a gap of that length in a Poisson train of the same rate is <= exp(-K_RATE); UP onset = end of the silence, DOWN onset =
its start. Four onset definitions, each from a random half of one division's units: cortex (isocortex), thalamus, hippocampal formation, midbrain;
every unit not in the detection half is measured against each definition.
  per unit: peri-onset rate (-150..+300 ms, 5 ms bins) and half-rise latency (rise from the -120..-30 ms baseline to the 50..250 ms
            UP level), per definition; UP-state rate; end-of-UP index = rate in the 100 ms before DOWN onset / rate 300..150 ms before;
            burst spikes (first spike of an ISI < 4 ms run after >= 100 ms of the unit's own silence) per second in those two windows.
  per event (every definition): half-rise time of the pooled measured thalamic units and of the pooled measured cortical units in
            that single UP state (5 ms bins, 25 ms running mean; rise from the -140..-50 ms level to the 50..250 ms level).
Outputs (git-ignored) in outputs/thalamus_upstate/: <session>_units.parquet, <session>_events.parquet, <session>_defs.parquet.
Process name ctxflow_thalup:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_thalup -B \\
        scripts/thalamus_upstate.py --workers 8 > outputs/thalamus_upstate/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
from flowccg.upstates import off_periods                                   # noqa: E402

RUN, SR, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "sequence_raster", ROOT / "outputs" / "thalamus_upstate"
GAP_MS, K_RATE, MIN_DET, MIN_EVENTS = 50, 5.0, 10, 100
T = np.arange(-0.15, 0.30, 0.005) + 0.0025; BIN = 0.005
NCLASS = {**{k: "first-order" for k in ["VPM", "VPL", "VPMpc", "VPLpc", "LGd", "LGd-sh", "LGd-co", "LGd-ip", "MGv"]},
          **{k: "higher-order" for k in ["PO", "LP", "LD", "MD", "MGd", "MGm", "POL", "SGN", "Eth"]},
          **{k: "intralaminar (CM/CL/PF)" for k in ["CM", "CL", "PF", "PCN"]},
          **{k: "midline" for k in ["PVT", "RE", "RH", "IMD", "SMT", "PT", "IAD", "IAM", "Xi", "CM"]},
          **{k: "motor" for k in ["VAL", "VM", "VA"]}, **{k: "reticular" for k in ["RT"]}}
NCLASS["CM"] = "intralaminar (CM/CL/PF)"


def detect(pool, lo, hi):
    dur = np.sum(hi - lo); rate = len(pool) / max(dur, 1e-9); gap = max(GAP_MS / 1000, K_RATE / max(rate, 1e-9))
    ss, ee, _ = off_periods(pool, lo, hi, gap); return ss, ee, gap


def peth(train, ev, t0, t1):
    edges = np.arange(t0, t1 + BIN / 2, BIN); a = np.searchsorted(train, ev + t0); b = np.searchsorted(train, ev + t1)
    rel = np.concatenate([train[i:j] - e for i, j, e in zip(a, b, ev)]) if len(ev) else np.zeros(0)
    return np.histogram(rel, edges)[0] / max(len(ev), 1) / BIN


def halfrise(r):
    rr = np.convolve(r, np.ones(3) / 3, "same"); b = rr[(T > -0.12) & (T < -0.03)].mean(); top = rr[(T > 0.05) & (T < 0.25)].mean()
    i = np.flatnonzero((T > -0.05) & (rr >= b + 0.5 * (top - b))); return float(T[i[0]] * 1000) if len(i) and top > 1.2 * b else np.nan


def burst_starts(t):
    if len(t) < 3: return np.zeros(0)
    isi = np.diff(t); pre = np.r_[np.inf, isi]
    return t[:-1][(pre[:-1] >= 0.1) & (isi < 0.004)]


def one_session(f):
    t0_ = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import all_pairs as AP
        U = pd.read_parquet(SR / f"{stem}_units.parquet"); z = np.load(f); n = len(U)
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        div, reg = U.division.to_numpy(), U.region.to_numpy()
        groups = {"cortex": np.flatnonzero(div == "Isocortex"), "thalamus": np.flatnonzero(div == "TH"), "hippocampus": np.flatnonzero(div == "HPF"), "midbrain": np.flatnonzero(div == "MB")}
        if len(groups["thalamus"]) < MIN_DET or len(groups["cortex"]) < MIN_DET: return stem, "too few thalamic or cortical units"
        SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
        train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(n)]
        ti = D.trial_info(s, e); lo, hi = D.state_windows(ti, "N")
        keep = [i for i, (l, h) in enumerate(zip(lo, hi)) if D.pseudo_trials([l], [h]).size]; lo, hi = lo[keep], hi[keep]
        if not len(lo): return stem, "no NREM windows"
        def inwin(t):
            a = np.searchsorted(t, lo); b = np.searchsorted(t, hi); return np.concatenate([t[i:j] for i, j in zip(a, b)])
        nrem_dur = np.sum(hi - lo); units = U[["session", "subject", "unit", "division", "region"]].copy()
        units["nclass"] = np.where(div == "TH", pd.Series(reg).map(NCLASS).fillna("other thalamus"), None)
        rng = np.random.default_rng(zlib.crc32(stem.encode())); defs, evrows = [], []
        cortex_onsets = None
        for dname in ("cortex", "thalamus", "hippocampus", "midbrain"):
            g = groups[dname]
            if len(g) < MIN_DET: continue
            det = rng.permutation(g)[: len(g) // 2]; pool = np.sort(np.concatenate([inwin(train[u]) for u in det]))
            ss, ee, gap = detect(pool, lo, hi)
            wi = np.searchsorted(lo, ee, side="right") - 1; okw = (wi >= 0) & (ee - 0.15 >= lo[np.maximum(wi, 0)]) & (ee + 0.30 <= hi[np.maximum(wi, 0)])
            ev = ee[okw]
            if len(ev) < MIN_EVENTS:
                defs.append(dict(session=stem, definition=dname, onsets=len(ev), gap_ms=gap * 1000)); continue
            if dname == "cortex": cortex_onsets = ev; ctx_ss = ss
            match = float(np.mean(np.min(np.abs(ev[:, None] - cortex_onsets[None, :]), axis=1) <= 0.05)) if cortex_onsets is not None and dname != "cortex" else np.nan
            defs.append(dict(session=stem, definition=dname, onsets=len(ev), gap_ms=gap * 1000, detect_units=len(det), within_50ms_of_cortex=match))
            meas = np.setdiff1d(np.arange(n), det); lat = np.full(n, np.nan); uprate = np.full(n, np.nan)
            for u in meas:
                r = peth(train[u], ev, -0.15, 0.30); lat[u] = halfrise(r); uprate[u] = r[(T > 0.05) & (T < 0.25)].mean()
            units[f"lat_{dname}"] = lat
            if dname == "cortex": units["uprate"] = uprate
            # per event: half-rise time of the pooled measured thalamic and cortical populations in that single UP state
            th = np.intersect1d(meas, groups["thalamus"]); cx = np.intersect1d(meas, groups["cortex"])
            if len(th) >= 5 and len(cx) >= 5:
                pt = np.sort(np.concatenate([train[u] for u in th])); pc = np.sort(np.concatenate([train[u] for u in cx]))
                edges = np.arange(-0.15, 0.30 + BIN / 2, BIN)
                def per_event(pool):
                    a = np.searchsorted(pool, ev - 0.15); b = np.searchsorted(pool, ev + 0.30)
                    H = np.stack([np.histogram(pool[i:j] - x, edges)[0] for i, j, x in zip(a, b, ev)]).astype(float)
                    k = np.ones(5) / 5; Hs = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, H)
                    base = Hs[:, (T > -0.14) & (T < -0.05)].mean(1); top = Hs[:, (T > 0.05) & (T < 0.25)].mean(1); half = base + 0.5 * (top - base)
                    out = np.full(len(ev), np.nan); ok_ = top > base + 1e-9
                    for i in np.flatnonzero(ok_):
                        j = np.flatnonzero((T > -0.10) & (Hs[i] >= half[i])); out[i] = T[j[0]] * 1000 if len(j) else np.nan
                    return out, H.sum(1)
                ht, nt = per_event(pt); hc, nc = per_event(pc)
                for i in range(len(ev)):
                    evrows.append(dict(session=stem, definition=dname, event=i, rise_th=ht[i], rise_ctx=hc[i], spikes_th=int(nt[i]), spikes_ctx=int(nc[i]), n_th=len(th), n_ctx=len(cx)))
        # end of UP states (cortex-defined DOWN onsets)
        if cortex_onsets is not None:
            wi = np.searchsorted(lo, ctx_ss, side="right") - 1; okd = (wi >= 0) & (ctx_ss - 0.40 >= lo[np.maximum(wi, 0)])
            dn = ctx_ss[okd]; endi = np.full(n, np.nan); b_end = np.full(n, np.nan); b_mid = np.full(n, np.nan)
            for u in range(n):
                t = train[u]
                r_end = (np.searchsorted(t, dn) - np.searchsorted(t, dn - 0.1)).sum() / (len(dn) * 0.1)
                r_mid = (np.searchsorted(t, dn - 0.15) - np.searchsorted(t, dn - 0.30)).sum() / (len(dn) * 0.15)
                endi[u] = r_end / r_mid if r_mid > 0 else np.nan
                bs = burst_starts(inwin(t))
                b_end[u] = (np.searchsorted(bs, dn) - np.searchsorted(bs, dn - 0.1)).sum() / (len(dn) * 0.1)
                b_mid[u] = (np.searchsorted(bs, dn - 0.15) - np.searchsorted(bs, dn - 0.30)).sum() / (len(dn) * 0.15)
            units["end_index"], units["burst_end_hz"], units["burst_mid_hz"] = endi, b_end, b_mid; units["down_onsets"] = len(dn)
        OUT.mkdir(parents=True, exist_ok=True)
        units.to_parquet(OUT / f"{stem}_units.parquet"); pd.DataFrame(defs).to_parquet(OUT / f"{stem}_defs.parquet")
        if evrows: pd.DataFrame(evrows).to_parquet(OUT / f"{stem}_events.parquet")
        return stem, f"ok, {n} units, defs " + ", ".join(f"{d['definition']} {d['onsets']}" for d in defs) + f" ({time.time() - t0_:.0f} s)"
    except Exception:
        return stem, "ERROR " + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    if a.only: fs = [f for f in fs if f.stem in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
