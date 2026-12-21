"""Graph theory of the reproducible directed connections, per session and state (stimulus-free wake, NREM, REM).

Nodes = single units; directed edges = reproducible connections, leader -> follower (scripts/fast_edges.py: strongest 1 % of
|weight| in both halves with the same sign; fast = 25 ms jitter, outputs/fast_edges/; slow = 200 ms jitter, outputs/slow_edges/).
Variants: "matched" = equal data and equal edge counts: wake and NREM stimulus-free windows drawn at random to REM's number of
1 s pseudo-trials (scripts/all_pairs.py terms), units >= 0.5 Hz in all three sets, connections = strongest TOP_MATCHED % of |weight|
in both alternate halves of the windows with the same sign (noise control: opposite signs), then each state's k strongest
(k = the smallest state count); "full" = all connections of each state from all its data (scripts/fast_edges.py outputs). Per graph, observed and the mean of N_NULL
degree-preserving shuffles (directed edge swaps keeping every unit's in- and out-degree, no self-loops, at most one edge per unit
pair, as in the data):
  trophic incoherence  F0 (MacKay, Johnson & Sansom 2020): trophic levels h from (diag(k_in + k_out) - A - A^T) h = k_in - k_out
                       (least squares, per weakly connected component); F0 = mean over edges of (h_j - h_i - 1)^2; 0 = every edge
                       climbs exactly one level (perfect hierarchy), 1 = no hierarchy
  motifs               directed triad census: feed-forward loops (030T: a->b, b->c, a->c) and 3-cycles (030C: a->b->c->a);
                       cycle share = 030C / (030C + 030T)
  communities          Louvain on the undirected graph: modularity Q; agreement with anatomy = adjusted Rand index between
                       communities and units' regions (and major divisions), over units with >= 1 edge
  rich club            undirected rich-club coefficient at the 90th percentile of degree
  hubs                 per unit: in- and out-degree; hub = top 5 % of total degree among units with >= 1 edge
Outputs (git-ignored) in outputs/graph_states/: <session>_graph.parquet (one row per timescale x variant x state) and
<session>_nodes.parquet (per unit). Process name ctxflow_graph:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 nice -n 19 ionice -c3 outputs/bin/ctxflow_graph -B \\
        scripts/graph_states.py --workers 8 > outputs/graph_states/run.log 2>&1
"""
import argparse, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
SRC = {"fast": ROOT / "outputs" / "fast_edges", "slow": ROOT / "outputs" / "slow_edges"}
OUT = ROOT / "outputs" / "graph_states"
STATES, N_NULL, MIN_EDGES, HUB_PCT, TOP_MATCHED, MIN_HZ = ["W", "N", "R"], 20, 20, 5.0, 2.0, 0.5
RUN = ROOT / "outputs" / "all_pairs"; LAGS = {"fast": (25, 13), "slow": (200, 100)}


def edge_swap(src, dst, rng, n_swaps):
    src, dst = src.copy(), dst.copy(); E = len(src)
    have = set(zip(src.tolist(), dst.tolist()))
    for _ in range(n_swaps):
        i, j = rng.integers(E, size=2)
        a, b, c, d = src[i], dst[i], src[j], dst[j]
        if i == j or a == d or c == b or (a, d) in have or (c, b) in have or (d, a) in have or (b, c) in have:
            continue
        have.discard((a, b)); have.discard((c, d)); have.add((a, d)); have.add((c, b))
        dst[i], dst[j] = d, b
    return src, dst


def trophic_f0(src, dst):
    nodes, inv = np.unique(np.r_[src, dst], return_inverse=True); n = nodes.size
    s, t = inv[: len(src)], inv[len(src):]
    A = np.zeros((n, n)); np.add.at(A, (s, t), 1.0)
    kin, kout = A.sum(0), A.sum(1)
    Lam = np.diag(kin + kout) - A - A.T
    h = np.linalg.lstsq(Lam, kin - kout, rcond=None)[0]
    return float(np.mean((h[t] - h[s] - 1.0) ** 2))


def metrics(src, dst, reg, div, rng):
    G = nx.DiGraph(); G.add_edges_from(zip(src.tolist(), dst.tolist()))
    tc = nx.triadic_census(G)
    ff, cy = tc["030T"], tc["030C"]
    U = G.to_undirected()
    com = nx.community.louvain_communities(U, seed=int(rng.integers(1 << 31)))
    Q = nx.community.modularity(U, com)
    lab = {u: k for k, c in enumerate(com) for u in c}; nodes = list(U.nodes)
    ari_r = adjusted_rand_score([reg[u] for u in nodes], [lab[u] for u in nodes])
    ari_d = adjusted_rand_score([div[u] for u in nodes], [lab[u] for u in nodes])
    deg = np.array([d for _, d in U.degree()]); kthr = int(np.percentile(deg, 90))
    rc = nx.rich_club_coefficient(U, normalized=False).get(kthr, np.nan) if U.number_of_edges() else np.nan
    return dict(F0=trophic_f0(src, dst), ff=ff, cyc=cy, cyc_share=cy / (cy + ff) if cy + ff else np.nan, Q=Q, ari_region=ari_r,
                ari_division=ari_d, rich=rc, n_nodes=G.number_of_nodes(), n_edges=G.number_of_edges()), kthr


def take_windows(ntr, sel, target, rng):
    o = rng.permutation(sel); c = np.cumsum(ntr[o])
    return np.sort(o[: int(np.searchsorted(c, target)) + 1])


def matched_edges(z, L, W, rng):
    """Edges per state with wake/NREM data matched to REM; returns {state: (src, dst, w)}, units kept, noise-control counts."""
    fst, fnt, fsp = z["free_state"], z["free_ntr"], z["free_spk"]
    sel = {st: np.flatnonzero(fst == st) for st in STATES}
    if any(sel[st].size < 8 for st in STATES):
        return None
    nR = fnt[sel["R"]].sum()
    sets = {"R": sel["R"], **{st: take_windows(fnt, sel[st], nR, rng) for st in ("W", "N")}}
    n = fsp.shape[1]; ia, ib = np.triu_indices(n, 1); d = z[f"free_d{L}"]
    def w_of(b):
        fr = fsp[b].sum(0) / fnt[b].sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            return d[b].sum(0, dtype=np.float64) / fnt[b].sum() / np.sqrt(fr[ia] * fr[ib]) / W, fr
    full, fr = {}, {}
    for st, b in sets.items():
        full[st], fr[st] = w_of(b)
    keep = np.all([fr[st] >= MIN_HZ for st in STATES], axis=0)
    ok0 = keep[ia] & keep[ib]
    out, noise = {}, {}
    for st, b in sets.items():
        wo, _ = w_of(b[1::2]); we, _ = w_of(b[0::2])
        ok = ok0 & np.isfinite(wo) & np.isfinite(we) & np.isfinite(full[st])
        to, te = np.percentile(np.abs(wo[ok]), 100 - TOP_MATCHED), np.percentile(np.abs(we[ok]), 100 - TOP_MATCHED)
        big = ok & (np.abs(wo) >= to) & (np.abs(we) >= te)
        e = np.flatnonzero(big & (np.sign(wo) == np.sign(we))); noise[st] = int((big & (np.sign(wo) != np.sign(we))).sum())
        w = full[st][e]
        out[st] = (np.where(w >= 0, ia[e], ib[e]), np.where(w >= 0, ib[e], ia[e]), np.abs(w))
    del d
    return out, int(keep.sum()), noise


def graph_rows(ts, variant, graphs, reg, div, rng, rows, nrows, extra):
    for st, (src, dst, w) in graphs.items():
        obs, _ = metrics(src, dst, reg, div, rng)
        nul = [metrics(*edge_swap(src, dst, rng, 10 * len(src)), reg, div, rng)[0] for _ in range(N_NULL)]
        N = pd.DataFrame(nul)
        rows.append(dict(timescale=ts, variant=variant, state=st, **obs, **extra.get(st, {}),
                         **{f"{c}_null": float(N[c].mean()) for c in ("F0", "ff", "cyc", "cyc_share", "Q", "ari_region", "ari_division", "rich")},
                         **{f"{c}_null_sd": float(N[c].std()) for c in ("F0", "cyc_share", "Q")}))
        if variant == "matched":
            G = nx.DiGraph(); G.add_edges_from(zip(src.tolist(), dst.tolist()))
            din, dout = dict(G.in_degree()), dict(G.out_degree())
            tot = np.array([din[u] + dout[u] for u in G.nodes]); thr = np.percentile(tot, 100 - HUB_PCT)
            for u in G.nodes:
                nrows.append(dict(timescale=ts, state=st, unit=int(u), region=reg[u], division=div[u], k_in=din[u], k_out=dout[u],
                                  hub=bool(din[u] + dout[u] >= thr)))


def one_session(stem):
    t0 = time.time()
    try:
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        rows, nrows = [], []
        Un = pd.read_parquet(SRC["fast"] / f"{stem}_units.parquet").reset_index(drop=True)
        reg, div = Un.region.astype(str).to_numpy(), Un.division.astype(str).to_numpy()
        z = np.load(RUN / f"{stem}.npz")
        for ts, (L, W) in LAGS.items():
            r = matched_edges(z, L, W, rng)
            if r is not None:
                g, n_keep, noise = r
                k = min(len(v[0]) for v in g.values())
                if k >= MIN_EDGES:
                    extra = {st: dict(n_detected=len(g[st][0]), n_noise=noise[st], n_units_kept=n_keep, k=k) for st in g}
                    gk = {st: tuple(a[np.argsort(-v[2])[:k]] for a in v) for st, v in g.items()}
                    graph_rows(ts, "matched", gk, reg, div, rng, rows, nrows, extra)
            fe = SRC[ts] / f"{stem}_edges.parquet"
            if fe.exists():
                E = pd.read_parquet(fe); E = E[E.cond == "free"]
                if all((E.state == st).sum() >= MIN_EDGES for st in STATES):
                    gf = {st: (E[E.state == st].leader.to_numpy(), E[E.state == st].follower.to_numpy(), E[E.state == st].w_all.to_numpy()) for st in STATES}
                    graph_rows(ts, "full", gf, reg, div, rng, rows, nrows, {})
        if not rows:
            return stem, "no timescale with enough connections in every state"
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).assign(session=stem, subject=stem.split("_")[0]).to_parquet(OUT / f"{stem}_graph.parquet")
        pd.DataFrame(nrows).assign(session=stem, subject=stem.split("_")[0]).to_parquet(OUT / f"{stem}_nodes.parquet")
        return stem, f"ok ({time.time() - t0:.0f} s)"
    except Exception as ex:
        return stem, f"error: {ex!r} {traceback.format_exc(limit=3)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    stems = sorted(f.name.replace("_edges.parquet", "") for f in SRC["fast"].glob("*_edges.parquet"))
    if a.only:
        stems = [s for s in stems if s in a.only]
    stems = [s for s in stems if not (OUT / f"{s}_graph.parquet").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(stems)} sessions to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one_session, s) for s in stems]), 1):
            s, status = fu.result(); print(time.strftime("%H:%M:%S"), f"[{k}/{len(stems)}] {s}: {status[:300]}", flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
