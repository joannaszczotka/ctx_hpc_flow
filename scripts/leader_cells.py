"""Who leads endogenous events: one table of held-out units with their latency, layer, waveform class and firing rate.

Per-unit latencies come from `scripts/endogenous_origin.py` (centre of mass of each held-out unit's rise above baseline around
its population's endogenous events, units with >= MIN_SPK spikes in the window). Each latency is taken relative to the median of
its population and state, and the earliest third of each population and state are flagged as leaders, so that area, probe and
state differences do not enter the comparison. Layer from the histology labels (`outputs/fast_edges`), waveform class from
`outputs/cell_types` (narrow: trough-to-peak < 0.4 ms), firing rate from the stimulus-free spike counts stored by
`scripts/all_pairs.py`.
Output (git-ignored): outputs/leader_cells/units.parquet
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OR, OUT = ROOT / "outputs" / "endogenous_origin", ROOT / "outputs" / "leader_cells"
MIN_SPK = 20


def main():
    D = pd.concat([pd.read_parquet(f) for f in sorted(OR.glob("ANPIX*.parquet"))], ignore_index=True)
    U = D[(D.kind_row == "unit") & (D.n_spk >= MIN_SPK) & np.isfinite(D.lat)].copy(); U["unit"] = U.unit.astype(int)
    meta = []
    for ses in U.session.unique():
        z = np.load(ROOT / "outputs" / "all_pairs" / f"{ses}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        spk, ntr, st = z["free_spk"], z["free_ntr"], z["free_state"].astype(str)
        rate = {s: spk[st == s].sum(0) / max(ntr[st == s].sum(), 1) for s in ("W", "N", "R") if (st == s).any()}
        fe = pd.read_parquet(ROOT / "outputs" / "fast_edges" / f"{ses}_units.parquet")
        lay = {(str(p), int(c)): str(l) for p, c, l in zip(fe.probe, fe.cluster_id, fe.layer)}
        ctf = ROOT / "outputs" / "cell_types" / f"{ses}_units.parquet"; typ = {}
        if ctf.exists():
            ct = pd.read_parquet(ctf); typ = {(str(p), int(c)): str(t) for p, c, t in zip(ct.probe, ct.cluster_id, ct.type)}
        for u in U[U.session == ses].unit.unique():
            k = (probes[u], int(cids[u]))
            meta.append(dict(session=ses, unit=int(u), layer=lay.get(k, ""), wtype=typ.get(k, ""),
                             **{f"rate_{s}": float(r[u]) for s, r in rate.items()}))
    U = U.merge(pd.DataFrame(meta), on=["session", "unit"], how="left")
    U["layer_group"] = np.where(U.layer.isin(["1", "2/3"]), "supra", np.where(U.layer == "4", "L4",
                                np.where(U.layer.isin(["5", "6"]), "infra", "")))
    U["population"] = U.session + "|" + U.region + "|" + U.probe + "|" + U.fold.astype(str)
    U["rel_lat"] = U.lat - U.groupby(["population", "cond"]).lat.transform("median")
    U["leader"] = U.groupby(["population", "cond"]).lat.rank(pct=True) <= 1 / 3
    U["rate"] = np.select([U.cond == "W", U.cond == "Nup", U.cond == "R"],
                          [U.get("rate_W", np.nan), U.get("rate_N", np.nan), U.get("rate_R", np.nan)], np.nan)
    cols = ["session", "subject", "region", "probe", "fold", "population", "cond", "unit", "n_events", "n_spk", "lat", "rel_lat",
            "leader", "layer", "layer_group", "wtype", "rate"]
    OUT.mkdir(parents=True, exist_ok=True); U[cols].to_parquet(OUT / "units.parquet", index=False)
    print(U.groupby("cond").size().to_dict(), "units;", U.subject.nunique(), "mice")


if __name__ == "__main__":
    main()
