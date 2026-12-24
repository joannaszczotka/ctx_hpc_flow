"""Cortical LFP around endogenous events: event-triggered averages of the session's superficial and deep cortical scoring channels.

For every event and matched control moment of `scripts/detect_endogenous_events.py`, the session's scoring LFP (scoring_lfp.zarr,
100 Hz, the 'Sup.' and 'Deep' cortical signals; same timebase as the spikes), each channel robustly z-scored over the whole
recording (median, 1.4826 x MAD), from PRE_S before to POST_S after the moment. Per population, fold, state, channel and kind,
the mean curve and the number of moments. For wake and NREM UP also 'event_matched' and 'control_matched': N_DRAW random draws
as large as the population-fold's REM event count, averaged, so that states can be compared at equal numbers of events.
same_area flags a channel in the event population's own cortical area.
Per moment, also its amplitude on each channel (mean over AT_MS minus mean over BASE_MS), the detector's co-activation height,
and the population's absolute spike excess (pop_excess: all of the population's units, spikes in EXC_MS minus the same units'
rate in BASE_MS, in spikes/s), so that states can be compared on events of matched size.
Output (git-ignored): outputs/endogenous_lfp/<session>.parquet, one row per population x fold x state x channel x kind, with
the curve in columns v_<lag ms>; outputs/endogenous_lfp/<session>_events.parquet, one row per moment and fold.
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import theta as TH                                           # noqa: E402

RUN, EV, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "endogenous_events", ROOT / "outputs" / "endogenous_lfp"
PRE_S, POST_S, N_DRAW, MIN_N = 0.5, 0.5, 20, 5
AT_MS, BASE_MS, EXC_MS = (-30, 30), (-500, -300), (-20, 20)


def pop_excess(stem, E):
    """Per row of E: the population's spike excess at the moment, spikes/s summed over all of its units."""
    import all_pairs as AP
    s, e = stem.split("_"); UT = pd.read_parquet(EV / f"{stem}_units.parquet")
    z = np.load(RUN / f"{stem}.npz"); cids = z["units_cluster_id"].astype(int)
    out = pd.Series(np.nan, index=E.index)
    for (rg, pr), ut in UT.groupby(["region", "probe"]):
        units = np.sort(ut.unit.astype(int).unique()); sp = AP.spikes_for(s, e, pr, [int(cids[u]) for u in units])
        m = (E.region == rg) & (E.probe == pr); T = E.t[m].to_numpy(); tot = np.zeros(len(T))
        for u in units:
            tr = np.asarray(sp[int(cids[u])], float)
            c = lambda a, b: (np.searchsorted(tr, T + b / 1000) - np.searchsorted(tr, T + a / 1000)) / ((b - a) / 1000)
            tot += c(*EXC_MS) - c(*BASE_MS)
        out[m] = tot
    return out


def one_session(f):
    t0_ = time.time(); stem = f.stem; s, e = stem.split("_")
    try:
        import xarray as xr
        E = pd.read_parquet(f)
        z = xr.open_zarr(TH.NOBAK / e / s / "scoring_lfp.zarr"); da = z[list(z.data_vars)[0]]
        t = z.time.values; t0 = float(t[0]); fs = 1.0 / np.median(np.diff(t[:1000]))
        nb, na = int(round(PRE_S * fs)), int(round(POST_S * fs)); off = np.arange(-nb, na + 1); lag = np.round(off / fs * 1000).astype(int)
        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        EVR = E[["region", "probe", "fold", "cond", "kind", "t", "height"]].copy(); EVR["excess_hz"] = pop_excess(stem, E)
        at_, bs_ = (lag >= AT_MS[0]) & (lag <= AT_MS[1]), (lag >= BASE_MS[0]) & (lag < BASE_MS[1])
        for ch in [str(c) for c in z.signal.values if str(c).startswith(("Sup", "Deep"))]:
            x = da.sel(signal=ch).values.astype(float); med = np.median(x); x = (x - med) / (np.median(np.abs(x - med)) * 1.4826)
            layer, area = ("sup" if ch.startswith("Sup") else "deep"), ch.split(" ", 1)[1].strip().lower()
            def idx(tt):
                i = np.round((tt - t0) * fs).astype(int); return i[(i - nb >= 0) & (i + na < len(x))]
            def curve(i): return x[i[:, None] + off[None, :]].mean(0)
            ia = np.round((E.t.to_numpy() - t0) * fs).astype(int); ok = (ia - nb >= 0) & (ia + na < len(x)); amp = np.full(len(E), np.nan)
            W_ = x[ia[ok][:, None] + off[None, :]]; amp[ok] = W_[:, at_].mean(1) - W_[:, bs_].mean(1); EVR[f"amp_{layer}"] = amp
            for (rg, pr, fo), k in E.groupby(["region", "probe", "fold"]):
                n_r = int(((k.cond == "R") & (k.kind == "event")).sum())
                for cond, kc in k.groupby("cond"):
                    for kind in ("event", "control"):
                        ii = idx(kc[kc.kind == kind].t.to_numpy())
                        if len(ii) < MIN_N:
                            continue
                        base = dict(session=stem, subject=s, region=rg, probe=pr, fold=int(fo), cond=cond, layer=layer, channel=ch,
                                    same_area=area[:2] == rg.lower()[:2])
                        rows.append(dict(base, kind=kind, n=len(ii), **{f"v_{l}": v for l, v in zip(lag, curve(ii))}))
                        if cond != "R" and n_r >= MIN_N and len(ii) > n_r:
                            cm = np.mean([curve(rng.choice(ii, n_r, replace=False)) for _ in range(N_DRAW)], axis=0)
                            rows.append(dict(base, kind=f"{kind}_matched", n=n_r, **{f"v_{l}": v for l, v in zip(lag, cm)}))
        if not rows:
            return stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True)
        R = pd.DataFrame(rows); tmp = OUT / f".tmp_{stem}.parquet"; R.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        tmp = OUT / f".tmp_{stem}_events.parquet"; EVR.to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}_events.parquet")
        return stem, f"ok ({len(R)} curves, {time.time() - t0_:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    files = [f for f in sorted(EV.glob("*.parquet")) if not f.name.endswith("_units.parquet") and not f.name.startswith(".")]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
