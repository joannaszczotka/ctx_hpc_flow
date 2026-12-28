"""Population firing of cortex and of the stimulus-excited and stimulus-paused SNr, SC and LP units around exogenous and endogenous onsets.

One onset set per recording and state, shared by every population (the rules of the Figure 6 cells):
  endogenous: persistent events (outputs/persistent_events, any cortical population of the recording) merged when they start < 200 ms
              apart, the 0.5 s before onset free of other events, -0.5..+0.5 s inside one stimulus-free stretch of the state;
  exogenous:  flash, click and puff trials scored in the state, no other stimulus from -2 s to +1.5 s.
A recording and state is used when it has >= MIN_ON onsets of each kind.
Populations: cortex = every curated isocortex unit of the recording; SNr / SC (all layers) / LP = the units classed "excited" or "pausing"
by their response to stimuli (outputs/snr_unit_subsets, outputs/sc_celltype/sc_stim_class.parquet, outputs/thal_celltype/LP_stim_class.parquet).
Exogenous onsets are also kept per modality (flash, click, puff; >= MIN_ON onsets of that modality). Per population and onset: spikes summed over units in 10 ms bins from -0.5 to +0.5 s, the 190-220 ms bins bridged by interpolation, divided by
the recording's mean rate from -0.5 to -0.3 s, minus 1. Kept when that baseline is >= 2 spikes/s.
Output (git-ignored): outputs/subcortical_triggers/traces.pkl, one row per recording x state x population with the mean and s.e.m. trace for
each kind of onset. Run (process name ctxflow_subtrig):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_subtrig -B scripts/subcortical_triggers.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
import all_pairs as AP                                                    # noqa: E402

OUTD = ROOT / "outputs"; OUT = OUTD / "subcortical_triggers"
EDG = np.round(np.arange(-0.5, 0.5001, 0.01), 3); LAG = (EDG[:-1] + EDG[1:]) / 2
BASE = (LAG >= -0.5) & (LAG < -0.3); MASK = (EDG[:-1] < 0.22) & (EDG[1:] > 0.19); MIN_ON = 5


def onsets(ses, st):
    s, e = ses.split("_"); ti = D.trial_info(s, e); lo, hi = D.state_windows(ti, st); P = pd.read_parquet(OUTD / "persistent_events" / f"{ses}.parquet")
    d = P[(P.kind == "event") & (P.state == st)].sort_values("onset"); on, off = [], []
    for r in d.itertuples():
        if on and r.onset - on[-1] < 0.2: off[-1] = max(off[-1], r.offset); continue
        on.append(r.onset); off.append(r.offset)
    on, off = np.array(on), np.array(off); endo = np.zeros(0)
    if len(on) and len(lo):
        w = np.searchsorted(lo, on - 0.5, side="right") - 1
        ok = (w >= 0) & (on + 0.5 <= hi[np.clip(w, 0, len(hi) - 1)]) & (on - np.r_[-np.inf, off[:-1]] >= 0.5)
        endo = on[ok]
    allst = np.sort(ti.ephys_time.to_numpy(float))
    t = np.sort(ti[(ti.state == st) & ti.stimulus.isin(["flash", "click", "puff"])].ephys_time.to_numpy(float)); i = np.searchsorted(allst, t)
    prev = np.where(i > 0, allst[np.clip(i - 1, 0, None)], -np.inf); nxt = np.where(i + 1 < len(allst), allst[np.clip(i + 1, None, len(allst) - 1)], np.inf)
    exo = t[(t - prev >= 2.0) & (nxt - t >= 1.5)]
    mod = ti.set_index("ephys_time").stimulus; mod = mod[~mod.index.duplicated()]
    return {"endo": endo, "exo": exo, **{m: exo[mod.reindex(exo).to_numpy() == m] for m in ("flash", "click", "puff")}}


def pop_trace(x, t):
    """x: the population's spikes, merged and sorted. Returns (n_onsets, n_bins) relative rate, or None when the baseline is < 2 spikes/s."""
    M = np.zeros((len(t), len(LAG)))
    a, b = np.searchsorted(x, t - 0.5), np.searchsorted(x, t + 0.5)
    for k, (i, j) in enumerate(zip(a, b)):
        if j > i: M[k] = np.histogram(x[i:j] - t[k], bins=EDG)[0]
    M = M / 0.01
    for k in range(len(M)): M[k, MASK] = np.interp(LAG[MASK], LAG[~MASK], M[k, ~MASK])
    bl = M[:, BASE].mean()
    return (M / bl - 1) if bl >= 2.0 else None


def main():
    CL = {"SNr": pd.concat([pd.read_parquet(f, columns=["session", "unit", "stim"]) for f in sorted((OUTD / "snr_unit_subsets").glob("*.parquet"))])
                   .dropna().drop_duplicates(["session", "unit"])
                   .merge(pd.read_parquet(OUTD / "snr_celltype" / "snr_units.parquet")[["session", "unit"]], on=["session", "unit"]),
          "SC": pd.read_parquet(OUTD / "sc_celltype" / "sc_stim_class.parquet")[["session", "unit", "stim"]],
          "LP": pd.read_parquet(OUTD / "thal_celltype" / "LP_stim_class.parquet")[["session", "unit", "stim"]]}
    CL = {k: v[v.stim.isin(["excited", "pausing"])] for k, v in CL.items()}
    sessions = sorted(f.name.replace(".parquet", "") for f in (OUTD / "persistent_events").glob("*.parquet")
                      if "_" in f.name and (OUTD / "fast_edges" / f"{f.name.replace('.parquet', '')}_units.parquet").exists())
    rows = []
    for ses in sessions:
        if ses.count("_") != 1: continue
        s, e = ses.split("_"); F = pd.read_parquet(OUTD / "fast_edges" / f"{ses}_units.parquet").reset_index(drop=True)
        pops = {"cortex": np.flatnonzero((F.division == "Isocortex").to_numpy())}
        for reg, c in CL.items():
            for cls, g in c[c.session == ses].groupby("stim"): pops[f"{reg} {cls}"] = g.unit.to_numpy(int)
        pops = {k: v for k, v in pops.items() if len(v)}
        if not pops: continue
        need = np.unique(np.concatenate(list(pops.values()))); sp = {}
        for p, gg in F.iloc[need].groupby("probe"):
            got = AP.spikes_for(s, e, p, gg.cluster_id.astype(int).tolist())
            sp.update({u: np.asarray(got[int(c)], float) for u, c in zip(gg.index, gg.cluster_id)})
        X = {k: np.sort(np.concatenate([sp[u] for u in v])) for k, v in pops.items()}
        for st in "WR":
            T = onsets(ses, st)
            if min(len(T["endo"]), len(T["exo"])) < MIN_ON: continue
            for pop, x in X.items():
                tr = {k: pop_trace(x, t) for k, t in T.items() if k in ("endo", "exo") or len(t) >= MIN_ON}
                if tr["endo"] is None or tr["exo"] is None: continue
                tr = {k: v for k, v in tr.items() if v is not None}
                rows.append(dict(session=ses, mouse=s.split("-")[1], state=st, pop=pop, units=len(pops[pop]),
                                 **{f"n_{k}": len(T[k]) for k in T}, **{f"tr_{k}": v.mean(0) for k, v in tr.items()},
                                 **{f"se_{k}": v.std(0, ddof=1) / np.sqrt(len(v)) for k, v in tr.items()}))
        print(ses, {k: len(v) for k, v in pops.items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows); df.to_pickle(OUT / "traces.pkl")
    print(df.groupby(["pop", "state"]).agg(rec=("session", "size"), mice=("mouse", "nunique"), units=("units", "sum")).to_string())


if __name__ == "__main__":
    main()
