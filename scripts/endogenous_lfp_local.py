"""Local cortical LFP around endogenous events, from the event population's own probe, locally re-referenced.

For every probe that carries an event population of `scripts/detect_endogenous_events.py`, the raw LF stream (<probe>.lf.zarr,
625 Hz, 384 channels) is read chunk by chunk (each chunk with WIN_S of margin on both sides). Per sample, the median over all 384
channels is subtracted (common-average reference). For each population (one cortical area on the probe) its channels are those
whose depth lies within the 5th-95th percentile of its units' depths (at least MIN_CH, else the MIN_CH nearest the median depth):
  car   mean over the population's channels after common-average referencing
  bip   upper third minus lower third of those channels (a within-area laminar difference, free of any shared signal)
  raw   mean over the population's channels without re-referencing, for comparison with the scoring channels
Per moment (event or control, every fold), its amplitude on each signal: mean over AT_MS minus mean over BASE_MS. Per population,
fold, state and kind, the mean curve from -WIN_S to +WIN_S. Each signal's robust spread (1.4826 x MAD over a subsample of the
whole recording) is stored, so that amplitudes and curves can be read in SD.
Output (git-ignored): outputs/endogenous_lfp_local/<session>_<probe>_events.parquet (one row per moment and fold, with the
population's spreads) and <session>_<probe>_curves.parquet (curve in columns v_<lag ms>, raw units).
Process name ctxflow_lfploc:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_lfploc -B \\
        scripts/endogenous_lfp_local.py --workers 6 > outputs/endogenous_lfp_local/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

NOBAK = Path("/Volumes/npx_nfs/nobak/discoflow")
EV, FE = ROOT / "outputs" / "endogenous_events", ROOT / "outputs" / "fast_edges"
OUT = ROOT / "outputs" / "endogenous_lfp_local"
WIN_S, AT_MS, BASE_MS, MIN_CH, SUB = 0.5, (-30, 30), (-500, -300), 4, 50
SIGS = ("car", "bip", "raw")


def channels(y, depths):
    lo, hi = np.percentile(depths, [5, 95]); ch = np.flatnonzero((y >= lo) & (y <= hi))
    if len(ch) < MIN_CH:
        ch = np.sort(np.argsort(np.abs(y - np.median(depths)))[:MIN_CH])
    o = ch[np.argsort(y[ch])]; k = max(len(o) // 3, 1)
    return ch, o[-k:], o[:k]                                            # all, upper third (larger y = nearer the surface), lower third


def one_probe(stem, probe):
    t0_ = time.time(); s, e = stem.split("_"); tag = f"{stem}_{probe}"
    try:
        import xarray as xr
        E, UT = pd.read_parquet(EV / f"{stem}.parquet"), pd.read_parquet(EV / f"{stem}_units.parquet")
        FU = pd.read_parquet(FE / f"{stem}_units.parquet").reset_index(drop=True)
        z = xr.open_zarr(NOBAK / e / s / f"{probe}.lf.zarr"); y = z.y.values.astype(float); tt = z.time.values
        fs = 1.0 / np.median(np.diff(tt[:2000])); n = len(tt); m = int(round(WIN_S * fs)); off = np.arange(-m, m + 1)
        lag = np.round(off / fs * 1000).astype(int); at_ = (lag >= AT_MS[0]) & (lag <= AT_MS[1]); bs_ = (lag >= BASE_MS[0]) & (lag < BASE_MS[1])
        pops = {}
        for rg, ut in UT[UT.probe == probe].groupby("region"):
            units = np.sort(ut.unit.astype(int).unique()); pops[rg] = channels(y, FU.depth.to_numpy()[units])
        Ep = E[(E.probe == probe) & E.region.isin(list(pops))].reset_index(drop=True)
        Ep["i"] = np.searchsorted(tt, Ep.t.to_numpy())
        amp = {(rg, sg): np.full(len(Ep), np.nan) for rg in pops for sg in SIGS}
        csum = {}; sub = {(rg, sg): [] for rg in pops for sg in SIGS}
        chunk = int(z.lfp.encoding.get("chunks", (187499,))[0])
        for c0 in range(0, n, chunk):
            a, b = max(c0 - m, 0), min(c0 + chunk + m, n)
            X = z.lfp.isel(time=slice(a, b)).values.astype(np.float32)
            C = X - np.median(X, axis=1, keepdims=True)
            sel = np.flatnonzero((Ep.i.to_numpy() >= max(c0, m)) & (Ep.i.to_numpy() < min(c0 + chunk, n - m)))
            for rg, (ch, up, dn) in pops.items():
                sig = {"car": C[:, ch].mean(1), "bip": C[:, up].mean(1) - C[:, dn].mean(1), "raw": X[:, ch].mean(1)}
                core = slice(c0 - a, c0 - a + min(chunk, n - c0))
                for sg, v in sig.items():
                    sub[(rg, sg)].append(v[core][::SUB])
                ks = sel[(Ep.region.to_numpy()[sel] == rg)]
                if not len(ks):
                    continue
                W_idx = (Ep.i.to_numpy()[ks] - a)[:, None] + off[None, :]
                for sg, v in sig.items():
                    Wv = v[W_idx]; amp[(rg, sg)][ks] = Wv[:, at_].mean(1) - Wv[:, bs_].mean(1)
                    for key, g in pd.Series(ks).groupby([Ep.fold.to_numpy()[ks], Ep.cond.to_numpy()[ks], Ep.kind.to_numpy()[ks]]):
                        kk = np.searchsorted(ks, g.to_numpy()); acc = csum.setdefault((rg,) + key + (sg,), [np.zeros(len(off)), 0])
                        acc[0] += Wv[kk].sum(0); acc[1] += len(kk)
            del X, C
        rows = Ep[["region", "probe", "fold", "cond", "kind", "t", "height"]].copy()
        for sg in SIGS:
            rows[f"amp_{sg}"] = np.nan
            for rg in pops:
                mk = (rows.region == rg).to_numpy(); rows.loc[mk, f"amp_{sg}"] = amp[(rg, sg)][mk]
                v = np.concatenate(sub[(rg, sg)]); rows.loc[mk, f"mad_{sg}"] = 1.4826 * np.median(np.abs(v - np.median(v)))
        for rg, (ch, up, dn) in pops.items():
            rows.loc[rows.region == rg, "n_ch"] = len(ch)
        rows.insert(0, "session", stem); rows.insert(1, "subject", s)
        crv = [dict(session=stem, subject=s, region=rg, probe=probe, fold=int(fo), cond=cd, kind=kd, signal=sg, n=acc[1],
                    **{f"v_{l}": val for l, val in zip(lag, acc[0] / max(acc[1], 1))}) for (rg, fo, cd, kd, sg), acc in csum.items()]
        OUT.mkdir(parents=True, exist_ok=True)
        for name, df in (("events", rows), ("curves", pd.DataFrame(crv))):
            tmp = OUT / f".tmp_{tag}_{name}.parquet"; df.to_parquet(tmp, index=False); tmp.rename(OUT / f"{tag}_{name}.parquet")
        return tag, f"ok ({len(pops)} populations, {len(rows)} moments, {time.time() - t0_:.0f}s)"
    except Exception:
        return tag, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", default="")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); tasks = []
    for f in sorted(EV.glob("*_units.parquet")):
        stem = f.name.replace("_units.parquet", "")
        if a.only not in stem:
            continue
        for probe in sorted(pd.read_parquet(f).probe.unique()):
            if not (OUT / f"{stem}_{probe}_events.parquet").exists():
                tasks.append((stem, probe))
    print(f"{len(tasks)} probes -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(one_probe, *t): t for t in tasks}
        for i, c in enumerate(as_completed(fut), 1):
            tag, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(tasks)}] {tag}: {msg}", flush=True)


if __name__ == "__main__":
    main()
