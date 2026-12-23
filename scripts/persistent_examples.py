"""Display data for single endogenous events that hold their ensemble pattern, and one that does not, per state.

Population: ANPIX33-Arvid day 2, RSP on imec3 (the population of Figure 11), fold FOLD of
`scripts/detect_endogenous_events.py`. In each state the events are ranked by the persistence that the detector stored (held-
out pattern cosine minus its shifted floor, averaged over 20, 50 and 100 ms); the N_TOP highest and the lowest of the events whose whole
+/- WIN_MS window lies inside one stimulus-free epoch are kept. For
each: the detector half's co-activation and threshold, the spikes of both halves, the held-out units' smoothed rates z-scored
within the state (the vectors whose cosine defines persistence), and the cosine between the held-out pattern at the event and
the pattern at every lag from -WIN_MS to +WIN_MS, beside the same on circularly shifted units.
Output (git-ignored): outputs/persistent_examples/<session>_<region>_<probe>.npz
"""
import sys, zlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import detect_endogenous_events as DE                                    # noqa: E402
from transmission_controls import state_epochs                            # noqa: E402
from pattern_dwell import binned_t, unitise                               # noqa: E402
from spont_cosine import smooth                                           # noqa: E402

STEM, REGION, PROBE, FOLD = "ANPIX33-Arvid_discoflow-day2", "RSP", "imec3", 0
OUT = ROOT / "outputs" / "persistent_examples"
N_TOP, WIN_MS, STATES = 2, 2000, ("W", "R")


def main():
    import all_pairs as AP
    s, e = STEM.split("_")
    z = np.load(ROOT / "outputs" / "all_pairs" / f"{STEM}.npz"); probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
    U_ = pd.read_parquet(ROOT / "outputs" / "sequence_raster" / f"{STEM}_units.parquet"); div = U_.division.to_numpy()
    SP = {p: AP.spikes_for(s, e, p, cids[probes == p].tolist()) for p in dict.fromkeys(probes)}
    train = [np.asarray(SP[probes[u]][int(cids[u])], float) for u in range(len(probes))]
    EP = state_epochs(s, e, STEM, train, div)
    UT = pd.read_parquet(ROOT / "outputs" / "endogenous_events" / f"{STEM}_units.parquet")
    ut = UT[(UT.region == REGION) & (UT.probe == PROBE) & (UT.fold == FOLD)]
    det, held = ut[ut.role == "detector"].unit.to_numpy(int), ut[ut.role == "held"].unit.to_numpy(int)
    E = pd.read_parquet(ROOT / "outputs" / "endogenous_events" / f"{STEM}.parquet")
    E = E[(E.region == REGION) & (E.probe == PROBE) & (E.fold == FOLD) & (E.kind == "event")].copy()
    E["score"] = np.mean([E[f"cos_{l}"] - E[f"cos_{l}_floor"] for l in (20, 50, 100)], axis=0)
    bs, sg = DE.BIN_MS / 1000, DE.SMOOTH_MS / DE.BIN_MS; L = int(WIN_MS / DE.BIN_MS)
    rng = np.random.default_rng(zlib.crc32(STEM.encode()))
    out = dict(session=STEM, region=REGION, probe=PROBE, n_det=len(det), n_held=len(held), bin_ms=DE.BIN_MS, win_ms=WIN_MS)

    def spikes_of(units):
        tA = [train[u] for u in units]; tg = np.concatenate(tA); ug = np.concatenate([np.full(len(t), i) for i, t in enumerate(tA)])
        o = np.argsort(tg, kind="stable"); return tg[o], ug[o]
    tgd, ugd = spikes_of(det); tgh, ugh = spikes_of(held)
    for st in STATES:
        lo, hi = EP[st]
        Xd, eid, tmid = binned_t(tgd, ugd, len(det), lo, hi, bs, DE.CAP)
        Xh, _, _ = binned_t(tgh, ugh, len(held), lo, hi, bs, DE.CAP)
        Rd = smooth(Xd, sg); co = (Rd - Rd.mean(1, keepdims=True)).mean(0) / max(float(Rd.mean(1).mean()), 1e-12)
        thr = float(E[E.cond == st].thr.iloc[0])
        Z = DE.pattern(Xh, sg); V = unitise(Z)
        Vs = unitise(np.stack([np.roll(Z[i], int(rng.integers(Z.shape[1]))) for i in range(len(held))]))
        ev = E[E.cond == st].sort_values("score", ascending=False)
        def fits(r):                                                      # the whole display window inside one epoch
            k = int(np.argmin(np.abs(tmid - r.t)))
            return 0 <= k - L and k + L < len(tmid) and eid[k - L] == eid[k] == eid[k + L]
        ok = [r for r in ev.itertuples() if fits(r)]
        picks = [("most", r) for r in ok[:N_TOP]] + [("least", ok[-1])]
        out[f"{st}_n_fit"] = len(ok)
        for j, (lab, r) in enumerate(picks):
            k = int(np.argmin(np.abs(tmid - r.t)))
            sl = slice(k - L, k + L + 1); key = f"{st}{j}"
            out[f"{key}_label"] = lab; out[f"{key}_t"] = r.t; out[f"{key}_height"] = r.height; out[f"{key}_score"] = r.score
            out[f"{key}_co"] = co[sl]; out[f"{key}_thr"] = thr; out[f"{key}_Z"] = Z[:, sl]
            out[f"{key}_cos"] = (V[:, [k]] * V[:, sl]).sum(0); out[f"{key}_cos_floor"] = (Vs[:, [k]] * Vs[:, sl]).sum(0)
            for name, units in (("det", det), ("held", held)):
                st_, su_ = [], []
                for q, u in enumerate(units):
                    a, b = np.searchsorted(train[u], r.t - WIN_MS / 1000), np.searchsorted(train[u], r.t + WIN_MS / 1000)
                    st_.append(train[u][a:b] - r.t); su_.append(np.full(b - a, q))
                out[f"{key}_{name}_spk_t"] = np.concatenate(st_); out[f"{key}_{name}_spk_u"] = np.concatenate(su_)
        out[f"{st}_n_events"] = len(ev); out[f"{st}_score_median"] = float(ev.score.median())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{STEM}_{REGION}_{PROBE}.npz", **out)
    print({k: (round(float(v), 3) if np.ndim(v) == 0 and not isinstance(v, str) else v) for k, v in out.items()
           if k.endswith(("_label", "_score", "_height", "_n_events", "_score_median"))})


if __name__ == "__main__":
    main()
