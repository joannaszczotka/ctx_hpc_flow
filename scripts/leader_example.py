"""Display data for one population: how each of its held-out cells fires around endogenous events, in two halves of the events.

For EXAMPLE (session, region, probe, fold) of `scripts/detect_endogenous_events.py`, every held-out unit's spike counts around each
event (the grid and latency measure of `scripts/endogenous_origin.py`: BIN_MS bins, centre of mass of the firing above the unit's
BASE_MS baseline within COM_MS). The events of each state, in time order, are dealt alternately into two halves; per half, each
unit's mean rate profile (Hz) and its latency. Wake, NREM UP and REM.
Output (git-ignored): outputs/leader_example/<session>__<region>_<probe>_f<fold>.npz with t_ms, units, and per state X:
X_P0, X_P1 (units x bins, Hz), X_lat0, X_lat1 (ms), X_n0, X_n1 (events per half).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from endogenous_origin import counts, com, BIN_MS, PRE_MS, POST_MS, BASE_MS, COM_MS   # noqa: E402

RUN, EV, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "endogenous_events", ROOT / "outputs" / "leader_example"
EXAMPLE = ("ANPIX33-Arvid_discoflow-day2", "RSP", "imec3", 0)
CONDS = ("W", "Nup", "R")


def main():
    stem, rg, pr, fold = EXAMPLE; s, e = stem.split("_")
    import all_pairs as AP
    E, UT = pd.read_parquet(EV / f"{stem}.parquet"), pd.read_parquet(EV / f"{stem}_units.parquet")
    z = np.load(RUN / f"{stem}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
    ut = UT[(UT.region == rg) & (UT.probe == pr) & (UT.fold == fold)]
    held = np.sort(ut[ut.role == "held"].unit.astype(int).to_numpy())
    sp = AP.spikes_for(s, e, pr, [int(cids[u]) for u in held])
    train = {u: np.asarray(sp[int(cids[u])], float) for u in held}
    nb = (PRE_MS + POST_MS) // BIN_MS; t_ms = (np.arange(nb) + 0.5) * BIN_MS - PRE_MS
    bsel = (t_ms >= BASE_MS[0]) & (t_ms < BASE_MS[1]); wsel = (t_ms >= COM_MS[0]) & (t_ms <= COM_MS[1])
    out = dict(t_ms=t_ms, units=held)
    for cond in CONDS:
        T = np.sort(E[(E.region == rg) & (E.probe == pr) & (E.fold == fold) & (E.cond == cond) & (E.kind == "event")].t.to_numpy())
        for h in (0, 1):
            Th = T[h::2]
            P = np.stack([counts(train[u], Th, nb).mean(0) / (BIN_MS / 1000) for u in held])
            out[f"{cond}_P{h}"] = P; out[f"{cond}_n{h}"] = len(Th)
            out[f"{cond}_lat{h}"] = np.array([com(p, t_ms, bsel, wsel) for p in P])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{stem}__{rg}_{pr}_f{fold}.npz", **out)
    print(f"{stem} {rg} {pr} f{fold}: {len(held)} held-out units; events per half " +
          ", ".join(f"{c} {out[f'{c}_n0']}/{out[f'{c}_n1']}" for c in CONDS))


if __name__ == "__main__":
    main()
