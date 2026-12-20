"""Cortex x hippocampus order in the intermediate state (IS) between NREM and REM.

Every stimulus-free gap of every cohort session (consecutive stimuli 12-18 s apart, 2 s margins, 1 s pseudo-trials)
is classified by the states of its two bounding stimuli: N-N, N-IS (either order), IS-IS, IS-R (either order),
R-R. Per probe and class: population CCG sums (flowccg.population.block_ccgs, blocks = gaps; 25 and 200 ms
PSTH-jitter), cortex x hippocampus; per gap: HC theta (5-10 Hz) / delta (1-4 Hz).

Outputs (git-ignored): outputs/is_gaps/<sep>_is.npz, outputs/is_gaps/gaps.csv.
Run (process name ctxflow_is): nice -n 19 outputs/bin/ctxflow_is -B scripts/is_gaps.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg import theta as TH                                 # noqa: E402
from flowccg.population import block_ccgs                       # noqa: E402

ISI, MARGIN, LS, KEEP = (12.0, 18.0), 2.0, (25, 200), 150
CLASSES = {("N", "N"): "N-N", ("N", "IS"): "N-IS", ("IS", "N"): "N-IS", ("IS", "IS"): "IS-IS",
           ("IS", "R"): "IS-R", ("R", "IS"): "IS-R", ("R", "R"): "R-R"}
OUT = ROOT / "outputs" / "is_gaps"
CACHE = ROOT / "outputs" / "cache"


def main():
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"]
    OUT.mkdir(parents=True, exist_ok=True)
    allg = []
    for (s, e), g in man.groupby(["subject", "experiment"]):
        t = D.trial_info(s, e).sort_values("ephys_time").reset_index(drop=True)
        tm, st = t.ephys_time.to_numpy(float), t.state.astype(str).to_numpy()
        rows = []
        for i in range(len(tm) - 1):
            c = CLASSES.get((st[i], st[i + 1]))
            if c and ISI[0] <= tm[i + 1] - tm[i] <= ISI[1]:
                rows.append(dict(subject=s, experiment=e, gap=i, cls=c, lo=tm[i] + MARGIN, hi=tm[i + 1] - MARGIN))
        G = pd.DataFrame(rows)
        if G.empty or not (G.cls.str.contains("IS")).any():
            continue
        try:
            t0, fs, x = TH.load_hc(s, e)
            td = []
            for r in G.itertuples():
                f, P = TH.band_power(x, fs, [r.lo], [r.hi], t0)
                td.append(P[(f >= 5) & (f <= 10)].mean() / P[(f >= 1) & (f <= 4)].mean() if f is not None else np.nan)
            G["theta_delta"] = td
        except Exception:
            G["theta_delta"] = np.nan
        blocks = [D.pseudo_trials([r.lo], [r.hi]) for r in G.itertuples()]
        keep = np.array([b.size > 0 for b in blocks])
        G = G[keep].reset_index(drop=True); blocks = [b for b in blocks if b.size]
        starts = np.concatenate(blocks); bstart = np.r_[0, np.cumsum([b.size for b in blocks])[:-1]]
        allg.append(G)
        for p in g.probe:
            sep = f"{s}_{e}_{p}"
            u = D.probe_units(s, e, p); u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
            z = np.load(CACHE / f"{sep}_spikes.npz"); have = set(int(c) for c in z["cluster_id"])
            u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
            ia, ib = u.index[u.group == "ctx"], u.index[u.group == "hpc"]
            if len(ia) < 3 or len(ib) < 3:
                continue
            Xa = D.bin_trials([np.sort(np.concatenate([z[f"u{int(u.cluster_id[i])}"] for i in ia]))], starts, dtype=np.int32)[0]
            Xb = D.bin_trials([np.sort(np.concatenate([z[f"u{int(u.cluster_id[i])}"] for i in ib]))], starts, dtype=np.int32)[0]
            r = block_ccgs(Xa, Xb, bstart, LS, KEEP)
            np.savez_compressed(OUT / f"{sep}_is.npz", gaps=G.gap.to_numpy(), n_ctx=np.int64(len(ia)), n_hpc=np.int64(len(ib)),
                                **{k: v for k, v in r.items()}, meta=np.array(json.dumps({"sep": sep, "Ls": LS})))
        print(s, e, G.cls.value_counts().to_dict(), flush=True)
    pd.concat(allg, ignore_index=True).to_csv(OUT / "gaps.csv", index=False)


if __name__ == "__main__":
    main()
