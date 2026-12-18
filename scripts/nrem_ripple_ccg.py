"""NREM sharp-wave ripples: does the fast hippocampus-first timing live in ripples?

Per session with a CA1 probe (>= 3 CA1 units; the probe with most CA1 units): ripples detected
from that probe's pyramidal-layer LFP (flowccg.ripples). Then, on every cohort probe of the
session, in the stimulus-free NREM windows of the other runs:

  PETH      firing of each population (ctx, ctx:<area>, hpc, CA1, DG, SUB) around ripple peaks,
            -500 .. +500 ms, 1 ms bins
  trials    ripple-aligned: [peak - 200, peak + 200) ms, ripples whose trial lies inside a
            window (trials may overlap); ripple-free: back-to-back 400 ms pseudo-trials with no
            ripple peak within 200 ms of either edge; all-NREM: every 400 ms pseudo-trial
  population CCGs (summed trains, flowccg.population.block_ccgs, blocks = windows): ctx x each
            hippocampal population, ctx area x hpc. Ripple-aligned with PSTH-jitter (ripple
            envelope removed) and uniform jitter (envelope kept); ripple-free; all-NREM
  pair CCGs (Jia et al.'s estimator, flowccg.jitter_ccg.MultiCCGAccumulator): every cortex x
            hippocampus pair, ripple-aligned vs ripple-free, odd / even trials for reliability
Jitter windows 25 ms (weight +-13 ms) and 200 ms (+-100 ms). Positive = cortex leads.

Outputs (git-ignored) in outputs/ripples/:
  <subject>_<experiment>_ripples.npz     events (peak, start, end, peak z), channel choice,
                                         ripple-band depth profile, rates per state,
                                         ripple-triggered LFP averages
  <subject>_<experiment>_<probe>_ripccg.npz   PETHs, population and pair CCGs
  manifest.csv
Run (polite; process name ctxflow_ripples, see README):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nohup nice -n 19 ionice -c3 \\
        outputs/bin/ctxflow_ripples scripts/nrem_ripple_ccg.py --workers 3 > outputs/ripples/run.log 2>&1 &
"""
import argparse, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                    # noqa: E402
from flowccg import ripples as RP                                # noqa: E402
from flowccg.population import block_ccgs                        # noqa: E402
from flowccg.upstates import bin_overlapping                     # noqa: E402
from flowccg.jitter_ccg import MultiCCGAccumulator, directed_weight   # noqa: E402

STATES = ["W", "N", "R"]
LS = (25, 200)
WIN = {25: 13, 200: 100}
HALF = 0.2                       # ripple-aligned trial: [peak - HALF, peak + HALF)
T_BINS = 400
PETH_HALF = 0.5
KEEP_POP, KEEP_PAIR = 150, 100
CHUNK = 128
MIN_CA1, MIN_SUB = 3, 3
SUBFIELDS = {"CA1": lambda h: h == "CA1", "DG": lambda h: h.startswith("DG"),
             "SUB": lambda h: h in ("SUB", "ProS", "PRE", "POST", "PAR")}
OUT = ROOT / "outputs" / "ripples"
COH = ROOT / "outputs" / "cohort"
CACHE = ROOT / "outputs" / "cache"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def window_index(x, lo, hi, pad):
    """Index of the window holding [x - pad, x + pad), -1 if none."""
    x = np.asarray(x, float)
    if len(lo) == 0:
        return np.full(x.size, -1)
    k = np.searchsorted(lo, x - pad, side="right") - 1
    ok = (k >= 0) & (x + pad <= np.asarray(hi)[np.maximum(k, 0)]) & (x - pad >= np.asarray(lo)[np.maximum(k, 0)])
    return np.where(ok, k, -1)


def detect_session(s, e, ca1_probe, W):
    z, fs = RP.open_lf(s, e, ca1_probe)
    cn = np.load(COH / f"{s}_{e}_{ca1_probe}_popccg.npz")
    h, dep = cn["units_histology"].astype(str), cn["units_depth"]
    ch, ref, pw = RP.pick_channels(z, fs, dep[h == "CA1"], *W["N"])
    X = RP.read_channels(z, [ch, ref])
    t = z.time.values
    mN = RP.in_windows(t, *W["N"])
    zr = RP.envelope_z(X[:, 0], fs, mN)
    zf = RP.envelope_z(X[:, 1], fs, mN)
    ev = RP.detect(t, zr, zf, fs)
    out = {"events": ev, "channel": np.int64(ch), "ref_channel": np.int64(ref), "y": z.y.values,
           "ripple_power_profile": pw, "fs": np.float64(fs), "ca1_probe": np.array(ca1_probe)}
    for st, (lo, hi) in W.items():
        k = window_index(ev[:, 0], lo, hi, 0.0) >= 0 if len(ev) else np.zeros(0, bool)
        out[f"n_{st}"] = np.int64(k.sum())
        out[f"minutes_{st}"] = np.float64((hi - lo).sum() / 60)
    # ripple-triggered LFP (NREM ripples), +-100 ms, both channels, raw and z-envelope
    kN = window_index(ev[:, 0], *W["N"], 0.1) >= 0 if len(ev) else np.zeros(0, bool)
    idx = np.searchsorted(t, ev[kN, 0])
    w = int(round(0.1 * fs))
    idx = idx[(idx > w) & (idx < t.size - w)]
    if idx.size:
        seg = np.arange(-w, w + 1)
        out["lfp_avg"] = X[idx[:, None] + seg].mean(0).astype(np.float32)          # (2w+1, 2)
        out["env_avg"] = np.c_[zr[idx[:, None] + seg].mean(0), zf[idx[:, None] + seg].mean(0)].astype(np.float32)
        out["lfp_example"] = X[idx[:20, None] + seg].astype(np.float32)          # first 20 ripples
        out["lag_s"] = seg / fs
    return out


def pair_run(Xa, Xb, trials):
    acc = MultiCCGAccumulator(Xa[:, trials].mean(axis=1, dtype=float),
                              Xb[:, trials].mean(axis=1, dtype=float), LS, KEEP_PAIR)
    for i in range(0, trials.size, CHUNK):
        tt = trials[i:i + CHUNK]
        acc.add(Xa[:, tt], Xb[:, tt])
    return acc.result()


def one_probe(s, e, p, ev, W):
    sep = f"{s}_{e}_{p}"
    u = D.probe_units(s, e, p)
    u = u[u.group.isin(["ctx", "hpc"])].reset_index(drop=True)
    zc = np.load(CACHE / f"{sep}_spikes.npz")
    have = set(int(c) for c in zc["cluster_id"])
    u = u[u.cluster_id.map(lambda c: int(c) in have)].reset_index(drop=True)
    spikes = [zc[f"u{int(c)}"] for c in u.cluster_id]
    ia = np.flatnonzero(u.group.to_numpy() == "ctx")
    ib = np.flatnonzero(u.group.to_numpy() == "hpc")
    pops = {"ctx": ia, "hpc": ib}
    hh = u.iloc[ib]
    for name, test in SUBFIELDS.items():
        ix = hh.index[hh.histology.map(test).to_numpy(bool)].to_numpy()
        if ix.size >= MIN_SUB:
            pops[name] = ix
    areas = u.iloc[ia].groupby("region_base").groups
    big = {a: np.asarray(ix) for a, ix in areas.items() if len(ix) >= 3}
    if len(big) > 1:
        pops.update({f"ctx:{a}": ix for a, ix in big.items()})
    trains = {k: np.sort(np.concatenate([spikes[i] for i in ix])) for k, ix in pops.items()}
    res = {"ia": ia, "ib": ib}
    for col in ["cluster_id", "depth", "histology", "region_base", "group"]:
        v = u[col].to_numpy()
        res[f"units_{col}"] = v.astype(str) if v.dtype == object else v
    for k, ix in pops.items():
        res[f"members|{k}"] = ix
    row = {"sep": sep, "n_ctx": ia.size, "n_hpc": ib.size, "pops": "|".join(pops)}
    lo, hi = W["N"]
    pk = ev[:, 0] if len(ev) else np.zeros(0)
    pk = pk[(pk >= lo.min()) & (pk <= hi.max())] if pk.size else pk

    # PETH
    kp = window_index(pk, lo, hi, PETH_HALF) >= 0
    res["peth_n"] = np.int64(kp.sum())
    for k, tr in trains.items():
        res[f"peth|{k}"] = bin_overlapping(tr, pk[kp] - PETH_HALF, n_bins=int(2 * PETH_HALF * 1000)).mean(0).astype(np.float32)

    # trial sets
    wi = window_index(pk, lo, hi, HALF)
    rip_starts = pk[wi >= 0] - HALF
    rip_blocks = np.r_[0, np.flatnonzero(np.diff(wi[wi >= 0])) + 1] if rip_starts.size else np.zeros(1, int)
    allst = D.pseudo_trials(lo, hi, trial_s=T_BINS / 1000)
    near = np.zeros(allst.size, bool)
    if pk.size:
        j = np.searchsorted(pk, allst - HALF)
        near = (j < pk.size) & (pk[np.minimum(j, pk.size - 1)] < allst + T_BINS / 1000 + HALF)
    free_starts = allst[~near]
    row.update(n_rip_trials=int(rip_starts.size), n_free_trials=int(free_starts.size), n_all_trials=int(allst.size))
    res["n_rip_trials"], res["n_free_trials"] = np.int64(rip_starts.size), np.int64(free_starts.size)

    def blocks_of(starts):
        w = np.searchsorted(lo, starts, side="right") - 1
        return np.r_[0, np.flatnonzero(np.diff(w)) + 1]

    # population CCGs
    hb_pops = [k for k in pops if not k.startswith("ctx")]
    pairs = [("ctx", h) for h in hb_pops] + [(c, "hpc") for c in pops if c.startswith("ctx:")]
    sets = {"rip": (rip_starts, rip_blocks, True), "free": (free_starts, blocks_of(free_starts), False),
            "all": (allst, blocks_of(allst), False)}
    for name, (starts, bl, flat) in sets.items():
        if starts.size < 50:
            continue
        Xp = {k: bin_overlapping(tr, starts, n_bins=T_BINS) for k, tr in trains.items()}
        for ca, hb in pairs:
            r = block_ccgs(Xp[ca], Xp[hb], bl, LS, KEEP_POP, flat=flat)
            for k, v in r.items():
                if k != "lag":
                    res[f"pop|{name}|{ca}|{hb}|{k}"] = v
            res["pop_lag_ms"] = r["lag"]

    # pair CCGs
    for name in ("rip", "free"):
        starts = sets[name][0]
        if starts.size < 50 or ia.size == 0 or ib.size == 0:
            continue
        X = np.stack([bin_overlapping(sp, starts, n_bins=T_BINS) for sp in spikes]).astype(np.uint8)
        res[f"fr_{name}"] = X.sum(axis=(1, 2)) / (starts.size * T_BINS / 1000)
        Xa, Xb = X[ia], X[ib]
        n = starts.size
        full = pair_run(Xa, Xb, np.arange(n))
        for L in LS:
            if L == 25:
                res[f"ccg_{L}_{name}"] = full[L].astype(np.float32)
            res[f"w_{L}_{name}"] = directed_weight(full[L], full["lag"], WIN[L]).astype(np.float32)
        for half, tr in (("odd", np.arange(1, n, 2)), ("even", np.arange(0, n, 2))):
            r = pair_run(Xa, Xb, tr)
            for L in LS:
                res[f"w_{L}_{name}_{half}"] = directed_weight(r[L], r["lag"], WIN[L]).astype(np.float32)
        res["pair_lag_ms"] = full["lag"]
        del X, Xa, Xb
    res["meta"] = np.array(json.dumps({"sep": sep, "Ls": LS, "win": WIN, "half_s": HALF, "t_bins": T_BINS,
                                       "peth_half_s": PETH_HALF, "pairs": pairs, "hpc_pops": hb_pops}))
    np.savez_compressed(OUT / f"{sep}_ripccg.npz", **res)
    return row


def one_session(s, e, probes, ca1_probe):
    t0 = time.time()
    rows = []
    srow = {"subject": s, "experiment": e, "ca1_probe": ca1_probe}
    try:
        ti = D.trial_info(s, e)
        W = {st: D.state_windows(ti, st) for st in STATES}
        det = detect_session(s, e, ca1_probe, W)
        np.savez_compressed(OUT / f"{s}_{e}_ripples.npz", **det)
        for st in STATES:
            srow[f"rate_{st}"] = det[f"n_{st}"] / max(det[f"minutes_{st}"] * 60, 1e-9)
        srow["n_N"] = int(det["n_N"])
        srow["detect_s"] = round(time.time() - t0, 1)
        for p in probes:
            t1 = time.time()
            r = {"subject": s, "experiment": e, "probe": p, "same_probe": p == ca1_probe}
            try:
                r.update(one_probe(s, e, p, det["events"], W))
                r["status"] = "ok"
            except Exception as ex:
                r["status"] = f"error: {ex!r}"
                r["traceback"] = traceback.format_exc(limit=3)
            r["seconds"] = round(time.time() - t1, 1)
            rows.append(r)
        srow["status"] = "ok"
    except Exception as ex:                                       # one bad session must not stop the run
        srow["status"] = f"error: {ex!r}"
        srow["traceback"] = traceback.format_exc(limit=3)
    srow["seconds"] = round(time.time() - t0, 1)
    return srow, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="subject_experiment keys")
    a = ap.parse_args()
    man = pd.read_csv(COH / "manifest.csv")
    man = man[man.status == "ok"]
    jobs = []
    for (s, e), g in man.groupby(["subject", "experiment"]):
        n_ca1 = {}
        for p in g.probe:
            zz = np.load(COH / f"{s}_{e}_{p}_popccg.npz")
            n_ca1[p] = int((zz["units_histology"].astype(str) == "CA1").sum())
        best = max(n_ca1, key=n_ca1.get)
        if n_ca1[best] >= MIN_CA1:
            jobs.append((s, e, list(g.probe), best))
    if a.only:
        jobs = [j for j in jobs if f"{j[0]}_{j[1]}" in a.only]
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"{len(jobs)} sessions with a CA1 probe, {sum(len(j[2]) for j in jobs)} probes, {a.workers} workers")
    S, P = [], []
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(one_session, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            srow, rows = f.result()
            S.append(srow); P += rows
            log(f"[{i}/{len(jobs)}] {srow['subject']} {srow['experiment']}: {srow['status']} "
                f"(NREM ripples {srow.get('n_N', '?')}, rate N {srow.get('rate_N', float('nan')):.2f}/s, "
                f"R {srow.get('rate_R', float('nan')):.3f}/s; {len(rows)} probes, {srow['seconds']} s)")
    tag = "" if not a.only else "_partial"
    pd.DataFrame(S).to_csv(OUT / f"sessions{tag}.csv", index=False)
    pd.DataFrame(P).to_csv(OUT / f"manifest{tag}.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
