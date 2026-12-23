"""Display data for single REM P-waves on ANPIX44-Bert day 1, with the endogenous cortical events around them.

Two sets of examples from the P-waves of `scripts/bert_pwaves.py`: the N_EX deepest P-waves followed by an endogenous event
(`scripts/detect_endogenous_events.py`, any population, either fold) within WITH_MS, and the N_EX deepest with no event within
+/- WITHOUT_S. For each: the pontine-band LFP (CAR'd pontine channel mean, 5-30 Hz, in units of REM's spread), the spikes of
every unit of the pons, midbrain, thalamus, hippocampus, RSP and VISp, and the endogenous event times by population, from
-PRE_S to +POST_S around the trough. Counts of each kind are stored with them.
Output (git-ignored): outputs/pwave_examples/ANPIX44-Bert_discoflow-day1.npz
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import bert_pwaves as BP                                                  # noqa: E402
from flowccg import data as D                                             # noqa: E402

STEM = "ANPIX44-Bert_discoflow-day1"
OUT = ROOT / "outputs" / "pwave_examples"
PRE_S, POST_S, N_EX, WITH_MS, WITHOUT_S = 1.0, 1.5, 3, 300, 1.0
GROUPS = [("pons", lambda r, d, p: np.isin(r, ["P", "PRNc", "CS"]) & (p == "imec2")), ("MB", lambda r, d, p: d == "MB"),
          ("TH", lambda r, d, p: d == "TH"), ("HPF", lambda r, d, p: d == "HPF"), ("RSP", lambda r, d, p: r == "RSP"),
          ("VISp", lambda r, d, p: r == "VISp")]


def main():
    import all_pairs as AP
    s, e = STEM.split("_"); day = e.split("-")[1]
    lo, hi = D.state_windows(D.trial_info(s, e), "R")
    segs, fs, _ = BP.pontine_signal(day, lo, hi)
    pw, filt, (mu, sd) = BP.detect(segs, fs)
    E = pd.read_parquet(ROOT / "outputs" / "endogenous_events" / f"{STEM}.parquet")
    E = E[(E.kind == "event") & (E.cond == "R")].copy(); E["pop"] = E.region + " " + E.probe
    ET = np.sort(E.t.values)
    has_after = np.array([np.any((ET > t) & (ET <= t + WITH_MS / 1000)) for t in pw[:, 0]])
    none_near = np.array([not np.any(np.abs(ET - t) <= WITHOUT_S) for t in pw[:, 0]])
    inside = np.array([any(tt[0] <= t - PRE_S and tt[-1] >= t + POST_S for tt, _ in filt) for t in pw[:, 0]])
    order = np.argsort(pw[:, 1])                                          # deepest trough first
    pick_w = [i for i in order if has_after[i] and inside[i]][:N_EX]
    pick_o = [i for i in order if none_near[i] and inside[i]][:N_EX]

    z = np.load(ROOT / "outputs" / "all_pairs" / f"{STEM}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
    depth = z["units_depth"].astype(float)
    U = pd.read_parquet(ROOT / "outputs" / "sequence_raster" / f"{STEM}_units.parquet"); div, reg = U.division.values, U.region.values
    SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
    units, glab = [], []
    for g, f in GROUPS:
        us = np.flatnonzero(f(reg, div, probes)); us = us[np.argsort(-depth[us])]
        units += list(us); glab += [g] * len(us)
    units = np.array(units)
    out = dict(groups=np.array([g for g, _ in GROUPS]), unit_group=np.array(glab), n_with=int((has_after & inside).sum()),
               n_without=int((none_near & inside).sum()), n_pw=len(pw), pre=PRE_S, post=POST_S)
    for kind, picks in (("with", pick_w), ("without", pick_o)):
        for j, i in enumerate(picks):
            t0, zz = pw[i]
            tt, xx = next((a, b) for a, b in filt if a[0] <= t0 - PRE_S and a[-1] >= t0 + POST_S)
            m = (tt >= t0 - PRE_S) & (tt <= t0 + POST_S)
            out[f"{kind}{j}_lfp_t"] = tt[m] - t0; out[f"{kind}{j}_lfp"] = (xx[m] - 0.0) / sd
            st, su = [], []
            for k, u in enumerate(units):
                tr = np.asarray(SP[probes[u]][int(cids[u])], float)
                a, b = np.searchsorted(tr, t0 - PRE_S), np.searchsorted(tr, t0 + POST_S)
                st.append(tr[a:b] - t0); su.append(np.full(b - a, k))
            out[f"{kind}{j}_spk_t"] = np.concatenate(st); out[f"{kind}{j}_spk_u"] = np.concatenate(su)
            ev = E[(E.t >= t0 - PRE_S) & (E.t <= t0 + POST_S)]
            out[f"{kind}{j}_ev_t"] = ev.t.values - t0; out[f"{kind}{j}_ev_pop"] = ev["pop"].values.astype(str)
            out[f"{kind}{j}_z"] = zz; out[f"{kind}{j}_time"] = t0
    out["pops"] = np.array(sorted(E["pop"].unique()))
    OUT.mkdir(parents=True, exist_ok=True); np.savez(OUT / f"{STEM}.npz", **out)
    print(f"{len(pw)} REM P-waves; {out['n_with']} followed by an event within {WITH_MS} ms, {out['n_without']} with none within "
          f"+/-{WITHOUT_S} s; examples with {len(pick_w)}, without {len(pick_o)}; {len(units)} units")


if __name__ == "__main__":
    main()
