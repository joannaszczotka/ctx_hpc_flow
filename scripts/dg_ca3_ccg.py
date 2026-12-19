"""Direction check on a known one-way pathway: dentate gyrus -> CA3 (mossy fibres).

Every DG x CA3 unit pair on every cohort probe that has both, stimulus-free 1 s pseudo-trials per
state (as the cohort runs), Jia et al.'s estimator (25 ms PSTH-jitter), lags -50..50 ms.
Positive lag = CA3 spike after DG spike; directed weight > 0 = DG leads.
Per pair also: the peak of |corrected CCG| within +-13 ms and its lag, and a peak z against the
SD of the corrected CCG at |lag| >= 30 ms.

Output (git-ignored): outputs/direction/<sep>_dgca3.npz and outputs/direction/pairs.csv.
Run (process name ctxflow_dgca3): nice -n 19 outputs/bin/ctxflow_dgca3 -B scripts/dg_ca3_ccg.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                   # noqa: E402
from flowccg.jitter_ccg import MultiCCGAccumulator, directed_weight   # noqa: E402

STATES = ["W", "N", "R"]
L, KEEP, CHUNK = 25, 50, 128
OUT = ROOT / "outputs" / "direction"
CACHE = ROOT / "outputs" / "cache"


def main():
    man = pd.read_csv(ROOT / "outputs" / "cohort" / "manifest.csv")
    man = man[man.status == "ok"]
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for sep in man.sep:
        s, e, p = sep.split("_")
        u = D.probe_units(s, e, p)
        h = u.histology.astype(str)
        dg = u[h.str.startswith("DG")]
        ca3 = u[h.isin(["CA3", "CA2"])]
        if dg.empty or ca3.empty:
            continue
        z = np.load(CACHE / f"{sep}_spikes.npz")
        have = set(int(c) for c in z["cluster_id"])
        dg = dg[dg.cluster_id.map(lambda c: int(c) in have)]
        ca3 = ca3[ca3.cluster_id.map(lambda c: int(c) in have)]
        if dg.empty or ca3.empty:
            continue
        sa = [z[f"u{int(c)}"] for c in dg.cluster_id]
        sb = [z[f"u{int(c)}"] for c in ca3.cluster_id]
        ti = D.trial_info(s, e)
        res = {"dg_cluster_id": dg.cluster_id.to_numpy(), "ca3_cluster_id": ca3.cluster_id.to_numpy(),
               "dg_histology": dg.histology.to_numpy().astype(str), "ca3_histology": ca3.histology.to_numpy().astype(str)}
        for st in STATES:
            starts = D.pseudo_trials(*D.state_windows(ti, st))
            if starts.size < 120:
                continue
            Xa, Xb = D.bin_trials(sa, starts), D.bin_trials(sb, starts)
            acc = MultiCCGAccumulator(Xa.mean(axis=1, dtype=float), Xb.mean(axis=1, dtype=float), (L,), KEEP)
            for i in range(0, starts.size, CHUNK):
                acc.add(Xa[:, i:i + CHUNK], Xb[:, i:i + CHUNK])
            r = acc.result()
            c, lag = r[L], r["lag"]
            res[f"ccg_{st}"] = c.astype(np.float32)
            res[f"fr_dg_{st}"], res[f"fr_ca3_{st}"] = r["fr_a"], r["fr_b"]
            res["lag_ms"] = lag
            w = directed_weight(c, lag, 13)
            core, flank = (np.abs(lag) <= 13) & (lag != 0), np.abs(lag) >= 30
            for i, ca in enumerate(dg.cluster_id):
                for j, cb in enumerate(ca3.cluster_id):
                    x = c[i, j]
                    k = np.argmax(np.abs(x[core]))
                    sd = np.nanstd(x[flank])
                    rows.append(dict(sep=sep, subject=s, state=st, dg=int(ca), ca3=int(cb), fr_dg=r["fr_a"][i], fr_ca3=r["fr_b"][j],
                                     n_trials=int(starts.size), w=float(w[i, j]), peak_lag=int(lag[core][k]),
                                     peak=float(x[core][k]), peak_z=float(x[core][k] / sd) if sd > 0 else np.nan))
        np.savez_compressed(OUT / f"{sep}_dgca3.npz", **res)
        print(sep, f"{len(dg)} DG x {len(ca3)} CA3", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)


if __name__ == "__main__":
    main()
