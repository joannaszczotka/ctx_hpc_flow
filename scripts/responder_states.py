"""Wake-defined stimulus responders followed across states in stimulus-free activity (fixed unit set).

Timescales 25, 50 and 200 ms jitter (50 ms from outputs/all_pairs_j50/).
Responders: excitatory responders in WAKE per stimulus type (click, flash, puff; never pooled) from the Disconnection responder
table (artifact-masked variant). Per session with >= MIN_REM_TR REM trials: units >= MIN_HZ in all three states (the same units
and pairs in every state); stimulus-free windows of each state, wake and NREM drawn at random to the session's REM trial count.
  reliability  each pair's weight on alternate windows (two halves) per state; Pearson r between halves per distance bin
               (same probe: depth separation; different probes) and pair class (both responders / neither / one);
  rate control responders and non-responders matched one-to-one on wake firing rate (log rate, nearest neighbour without
               replacement; the smaller group kept whole, the larger matched to it): pair classes 'both_matched' /
               'neither_matched' for the reliability, subnetworks 'responders (rate-matched)' / 'non-responders (rate-matched)';
  structure    the responder subnetwork (>= MIN_UNITS) and a random non-responder subnetwork of the same size: windows dealt to
               three folds, planes of the antisymmetric matrix found on one fold, reproducible energy on the other two (as in
               scripts/skew_structure.py); plane-1 overlap between states and unit angles from each state's full matrix.
Outputs (git-ignored) in outputs/responder_states/: reliability.csv, structure.csv, overlap.csv, units.parquet.
Process name ctxflow_respstates:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_respstates -B \\
        scripts/responder_states.py --workers 6 > outputs/responder_states/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402
from skew_structure import planes                                         # noqa: E402

RUN, RUN50, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "all_pairs_j50", ROOT / "outputs" / "responder_states"
RESP = Path("/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript/Disconnection/data/processed/artifact_masked/df_responders.parquet")
STATES, LS, MIN_HZ, MIN_REM_TR, MIN_UNITS, K = ["W", "N", "R"], [25, 50, 200], 0.5, 100, 30, 10
EDGES = [0, 100, 200, 400, 800, 1600, 4000]


def weights(d, spk, ntr, sel, L, fr=None):
    if fr is None: fr = spk[sel].sum(0) / max(ntr[sel].sum(), 1)
    return d[sel].sum(0, dtype=np.float64) / ntr[sel].sum(), fr


def to_matrix(D, N, fr, ia, ib, n, keep, L):
    with np.errstate(divide="ignore", invalid="ignore"):
        w = D / N / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L]
    M = np.zeros((n, n)); M[ia, ib] = np.nan_to_num(w); M[ib, ia] = -M[ia, ib]
    return M[np.ix_(keep, keep)]


def structure(Mf, Mall, sub):
    """Mf: three fold matrices (full unit set), Mall: full matrix; sub: unit indices of the subnetwork."""
    F = [M[np.ix_(sub, sub)] for M in Mf]; m = len(sub); res = np.zeros((3, K)); grad = np.zeros(3); rel = np.zeros(3)
    for r in range(3):
        b, t1, t2 = F[r], F[(r + 1) % 3], F[(r + 2) % 3]; E = float((t1 * t2).sum())
        rel[r] = E / np.sqrt((t1 ** 2).sum() * (t2 ** 2).sum())
        _, Q = planes(b, K)
        for k, q in enumerate(Q): res[r, k] = 2 * (q[:, 0] @ t1 @ q[:, 1]) * (q[:, 0] @ t2 @ q[:, 1]) / E
        s_ = b.mean(1); G = s_[:, None] - s_[None, :]; G /= np.linalg.norm(G); grad[r] = float((G * t1).sum() * (G * t2).sum() / E)
    lam, Q = planes(Mall[np.ix_(sub, sub)], 2)
    return res.mean(0), grad.mean(), rel.mean(), Q


def rate_match(a, b, fr):
    """Match the smaller of index sets a, b one-to-one to the larger on log rate; returns (a_matched, b_matched)."""
    swap = len(a) > len(b); small, large = (b, a) if swap else (a, b)
    lr = np.log(fr); pool = list(large); got = []
    for i in small[np.argsort(-lr[small])]:
        j = pool[int(np.argmin(np.abs(lr[pool] - lr[i])))]; got.append(j); pool.remove(j)
    got = np.sort(np.array(got, int)); small = np.sort(small)
    return (got, small) if swap else (small, got)


def one_session(f):
    try:
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1)
        st, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        nR = int(ntr[st == "R"].sum())
        if nR < MIN_REM_TR: return f.stem, None, f"REM trials {nR} < {MIN_REM_TR}"
        R = pd.read_parquet(RESP, columns=["subject_expt_probe", "cluster_ids", "state", "stimulus", "is_excitatory"]); R = R[R.state == "W"]
        sep = np.array([f"{f.stem}_{p}" for p in z["units_probe"]]); cid = z["units_cluster_id"]
        probe, depth = z["units_probe"], z["units_depth"].astype(float)
        dbin = np.where(probe[ia] == probe[ib], np.digitize(np.abs(depth[ia] - depth[ib]), EDGES) - 1, -1)
        rng = np.random.default_rng(zlib.crc32(f.stem.encode()))
        sel = {}
        for s in STATES:
            w = np.flatnonzero(st == s)
            if s != "R":
                o = rng.permutation(w); w = np.sort(o[: int(np.searchsorted(np.cumsum(ntr[o]), nR)) + 1])
            sel[s] = w
        rate = {s: spk[sel[s]].sum(0) / ntr[sel[s]].sum() for s in STATES}
        keep_all = np.all([rate[s] >= MIN_HZ for s in STATES], axis=0)
        resp = {}
        for m in ("click", "flash", "puff"):
            key = R[R.stimulus == m].set_index(["subject_expt_probe", "cluster_ids"]).is_excitatory
            resp[m] = np.array([bool(key.get((a, c), False)) for a, c in zip(sep, cid)])
        keep = np.flatnonzero(keep_all); okp = keep_all[ia] & keep_all[ib]
        matched = {}
        for m in ("click", "flash", "puff"):
            ra, na = np.flatnonzero(keep_all & resp[m]), np.flatnonzero(keep_all & ~resp[m])
            if min(len(ra), len(na)) >= MIN_UNITS:
                mr, mn = rate_match(ra, na, rate["W"]); inr = np.zeros(n, bool); inr[mr] = True; inn = np.zeros(n, bool); inn[mn] = True
                matched[m] = (inr, inn, float(np.median(rate["W"][mr])), float(np.median(rate["W"][mn])))
        rel_rows, str_rows, ov_rows, unit_rows = [], [], [], []
        for L in LS:
            if L == 50 and not (RUN50 / f.name).exists(): continue
            d = (np.load(RUN50 / f.name) if L == 50 else z)[f"free_d{L}"]; full = {}; folds = {}
            for s in STATES:
                fr = rate[s]
                # reliability: two halves
                h = [weights(d, spk, ntr, sel[s][i::2], L, fr)[0] for i in (0, 1)]
                nh = [ntr[sel[s][i::2]].sum() for i in (0, 1)]
                with np.errstate(divide="ignore", invalid="ignore"):
                    wo, we = (h[i] / nh[i] / np.sqrt(fr[ia] * fr[ib]) / WEIGHT_WIN[L] for i in (0, 1))
                for m in ("click", "flash", "puff"):
                    cls = np.where(resp[m][ia] & resp[m][ib], "both", np.where(~resp[m][ia] & ~resp[m][ib], "neither", "one"))
                    extra = {}
                    if m in matched:
                        inr, inn = matched[m][:2]; extra = {"both_matched": inr[ia] & inr[ib], "neither_matched": inn[ia] & inn[ib]}
                    for b in range(-1, len(EDGES) - 1):
                        for c in ("both", "neither", "one") + tuple(extra):
                            cm = extra[c] if c in extra else (cls == c)
                            mm = okp & (dbin == b) & cm & np.isfinite(wo) & np.isfinite(we)
                            if mm.sum() < 100: continue
                            rel_rows.append(dict(session=f.stem, stimulus=m, state=s, L=L, pair_class=c, pairs=int(mm.sum()), trials=nR,
                                                 dist_bin="across probes" if b < 0 else f"{EDGES[b]}-{EDGES[b + 1]}", rel=float(np.corrcoef(wo[mm], we[mm])[0, 1])))
                # structure inputs: three folds + full (state's matched windows)
                fd = [weights(d, spk, ntr, sel[s][i::3], L, fr)[0] for i in range(3)]; fn = [ntr[sel[s][i::3]].sum() for i in range(3)]
                folds[s] = [to_matrix(fd[i], fn[i], fr, ia, ib, n, keep, L) for i in range(3)]
                full[s] = to_matrix(sum(fd), sum(fn), fr, ia, ib, n, keep, L)
            for m in ("click", "flash", "puff"):
                r_ = np.flatnonzero(resp[m][keep]); nr_ = np.flatnonzero(~resp[m][keep])
                if len(r_) < MIN_UNITS: continue
                subs = {"responders": r_}
                if len(nr_) >= len(r_): subs["non-responders"] = np.sort(np.random.default_rng(zlib.crc32(f"{f.stem}{m}".encode())).choice(nr_, len(r_), replace=False))
                if m in matched:
                    pos = {u: i for i, u in enumerate(keep)}
                    subs["responders (rate-matched)"] = np.sort([pos[u] for u in np.flatnonzero(matched[m][0])])
                    subs["non-responders (rate-matched)"] = np.sort([pos[u] for u in np.flatnonzero(matched[m][1])])
                for name, sub in subs.items():
                    Qs = {}
                    for s in STATES:
                        share, grad, rel, Q = structure(folds[s], full[s], sub); Qs[s] = Q
                        str_rows.append(dict(session=f.stem, stimulus=m, subnet=name, state=s, L=L, units=len(sub), trials=nR, reliability=rel,
                                             wake_rate_median=float(np.median(rate["W"][keep[sub]])),
                                             ranking=grad, plane1=share[0], planes1_3=share[:3].sum(), planes1_10=share.sum()))
                        if name == "responders":
                            for k, q in enumerate(Q):
                                unit_rows.append(pd.DataFrame(dict(session=f.stem, stimulus=m, state=s, L=L, plane=k + 1, unit=keep[sub],
                                                                   probe=probe[keep[sub]], cluster_id=cid[keep[sub]], region_base=z["units_region_base"][keep[sub]],
                                                                   angle=np.arctan2(q[:, 1], q[:, 0]), radius=np.hypot(q[:, 0], q[:, 1]))))
                    for a, b_ in (("W", "N"), ("N", "R"), ("W", "R")):
                        ov_rows.append(dict(session=f.stem, stimulus=m, subnet=name, L=L, pair=f"{a}-{b_}", units=len(sub),
                                            overlap=float(np.sum((Qs[a][0].T @ Qs[b_][0]) ** 2) / 2), chance=2 / len(sub)))
        return f.stem, (rel_rows, str_rows, ov_rows, unit_rows), f"ok, {len(keep)} units, REM trials {nR}"
    except Exception:
        return f.stem, None, "ERROR " + traceback.format_exc()[-500:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz")); acc = ([], [], [], [])
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, res, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)
            if res:
                for j in range(4): acc[j].extend(res[j])
    pd.DataFrame(acc[0]).to_csv(OUT / "reliability.csv", index=False); pd.DataFrame(acc[1]).to_csv(OUT / "structure.csv", index=False)
    pd.DataFrame(acc[2]).to_csv(OUT / "overlap.csv", index=False); pd.concat(acc[3], ignore_index=True).to_parquet(OUT / "units.parquet")
    print("done")


if __name__ == "__main__":
    main()
