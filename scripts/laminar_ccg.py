"""Directed coupling between cortical layers: does the infragranular half of a population fire before the supragranular half?

The Jia et al. weight of `scripts/all_pairs.py` for every pair of one supragranular (layers 1, 2/3) and one infragranular
(layers 5, 6) unit inside the same region x probe population, stimulus-free, per state (W, N, R) and jitter timescale (25 and
200 ms, and 50 ms where `outputs/all_pairs_j50/` holds it). Layer 4 is left out. The weight of a set of blocks is rebuilt from
the stored sums exactly as in `scripts/connectome_flow.py`: summed block terms / trials / sqrt(fr_i fr_j) / weight window.

Per population, state, timescale and unit set (all units, and broad-spiking pairs only, the putative pyramidal cells):
  flow   mean weight, oriented so that positive means the infragranular unit fires first
  scale  mean absolute weight over the same pairs
  frac   summed oriented weight / summed absolute weight of the same cross-layer pairs
  frac_all  mean oriented weight / mean absolute weight of EVERY pair in the population. Both are unaffected by REM's
         shrinkage of all weights (section 13), but frac's denominator moves with the layer labels, and when a few units
         carry most of the coupling that biases it under permuted labels; frac_all's denominator does not depend on the
         labels, so its expectation under permutation is zero. frac_all is the quantity to compare across states.
Pairs closer than MIN_SEP_UM in depth are left out (shared spikes from sorting); units below MIN_HZ in the state are left out.
Null: the layer labels permuted among the population's units, N_PERM times; each observed row carries the permutation mean
and spread, and one draw per population is kept as its own row so that its spread across mice is a null for the cohort test.

The stored arrays are read by memory-mapping each uncompressed npz member and taking only the population's pair columns, so
no session's full pair matrix is loaded.
Output (git-ignored): outputs/laminar_ccg/<session>.parquet.
Process name ctxflow_lamccg:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_lamccg -B \\
        scripts/laminar_ccg.py --workers 6 > outputs/laminar_ccg/run.log 2>&1
"""
import argparse, struct, sys, time, traceback, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg.jitter_ccg import WEIGHT_WIN                                 # noqa: E402

RUN, RUN50 = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "all_pairs_j50"
FE, CT = ROOT / "outputs" / "fast_edges", ROOT / "outputs" / "cell_types"
OUT = ROOT / "outputs" / "laminar_ccg"
SUPRA, INFRA = {"1", "2/3"}, {"5", "6"}
STATES = ("W", "N", "R")
MIN_HZ, MIN_SEP_UM, MIN_PAIRS, MIN_LAYER = 0.5, 100.0, 20, 3
N_PERM = 50


def member(path, name):
    """Memory-map one uncompressed member of an npz archive."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name)
        if info.compress_type != zipfile.ZIP_STORED:
            return None
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        n_name, n_extra = struct.unpack("<HH", fh.read(30)[26:30])
        fh.seek(info.header_offset + 30 + n_name + n_extra)
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(fh) if ver == (1, 0)
                                 else np.lib.format.read_array_header_2_0(fh))
        off = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape, order="F" if fortran else "C")


def pair_index(a, b, n):
    """Column of pair (a, b), a < b, in np.triu_indices(n, 1) order."""
    return a * (2 * n - a - 1) // 2 + (b - a - 1)


def stat(gA, gB, w, scale_all):
    """gA, gB: 1 = infragranular, 0 = supragranular, for each pair's lower- and higher-index unit; w > 0: the lower one first."""
    cross = gA != gB
    if cross.sum() < MIN_PAIRS:
        return None
    o = np.where(gA[cross] == 1, 1.0, -1.0) * w[cross]; a = np.abs(w[cross])
    return dict(n_pairs=int(cross.sum()), flow=float(o.mean()), scale=float(a.mean()),
                frac=float(o.sum() / a.sum()) if a.sum() > 0 else np.nan,
                frac_all=float(o.mean() / scale_all) if scale_all > 0 else np.nan)


def one_session(f):
    t0 = time.time(); stem = f.stem; s = stem.split("_")[0]
    try:
        z = np.load(f)
        probes, cids = z["units_probe"].astype(str), z["units_cluster_id"].astype(int)
        depth = z["units_depth"].astype(float); n = len(probes)
        st_b, spk, ntr = z["free_state"].astype(str), z["free_spk"].astype(np.float64), z["free_ntr"].astype(np.float64)
        fu = pd.read_parquet(FE / f"{stem}_units.parquet")
        lab = {(str(p), int(c)): (str(r), str(d), str(l)) for p, c, r, d, l in zip(fu.probe, fu.cluster_id, fu.region, fu.division, fu.layer)}
        ctf = CT / f"{stem}_units.parquet"
        typ = {}
        if ctf.exists():
            ct = pd.read_parquet(ctf); typ = {(str(p), int(c)): str(t) for p, c, t in zip(ct.probe, ct.cluster_id, ct.type)}
        info = [lab.get((probes[u], int(cids[u])), ("", "", "")) for u in range(n)]
        reg = np.array([x[0] for x in info]); div = np.array([x[1] for x in info]); lay = np.array([x[2] for x in info])
        grp = np.where(np.isin(lay, list(SUPRA)), "supra", np.where(np.isin(lay, list(INFRA)), "infra", ""))
        broad = np.array([typ.get((probes[u], int(cids[u])), "") == "broad" for u in range(n)])

        pops = {}
        for u in np.flatnonzero((div == "Isocortex") & (grp != "")):
            pops.setdefault((reg[u], probes[u]), []).append(u)
        pops = {k: np.array(v) for k, v in pops.items()
                if (grp[v] == "supra").sum() >= MIN_LAYER and (grp[v] == "infra").sum() >= MIN_LAYER}
        if not pops:
            return stem, "no population with both layer groups"

        # every within-population pair, once per session, so a single column read serves all populations
        PA, PB, PP = [], [], []
        for k, uu in pops.items():
            uu = np.sort(uu)
            a, b = np.triu_indices(len(uu), 1)
            PA.append(uu[a]); PB.append(uu[b]); PP.append(np.full(len(a), len(PP)))
        PA, PB, PP = np.concatenate(PA), np.concatenate(PB), np.concatenate(PP)
        sep = np.abs(depth[PA] - depth[PB]) >= MIN_SEP_UM
        PA, PB, PP = PA[sep], PB[sep], PP[sep]
        cols = pair_index(PA, PB, n); o = np.argsort(cols); PA, PB, PP, cols = PA[o], PB[o], PP[o], cols[o]
        keys = list(pops)

        DW = {}
        for L, path in ((25, f), (200, f), (50, RUN50 / f.name)):
            if not path.exists():
                continue
            if L == 50:
                z50 = np.load(path)
                if not (np.array_equal(z50["units_probe"].astype(str), probes) and np.array_equal(z50["units_cluster_id"].astype(int), cids)
                        and np.array_equal(z50["free_state"].astype(str), st_b)):
                    continue
            mm = member(path, f"free_d{L}.npy")
            if mm is None:
                continue
            DW[L] = np.asarray(mm[:, cols], dtype=np.float64)       # (blocks, pairs of interest)
            del mm

        rng = np.random.default_rng(zlib.crc32(stem.encode())); rows = []
        code = (grp == "infra").astype(np.int8)
        sets = {j: np.flatnonzero(PP == j) for j in range(len(keys))}
        loc = np.full(n, -1); PERM = {}
        for j, key in enumerate(keys):                                # N_PERM label permutations per population, shared by
            uu = pops[key]; loc[uu] = np.arange(len(uu))              # every state and timescale so they stay comparable
            PERM[j] = np.stack([rng.permutation(code[uu]) for _ in range(N_PERM)])
        for state in STATES:
            sel = st_b == state
            T = ntr[sel].sum()
            if T <= 0:
                continue
            fr = spk[sel].sum(0) / T
            act = (fr[PA] >= MIN_HZ) & (fr[PB] >= MIN_HZ)
            for L, d in DW.items():
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = d[sel].sum(0) / T / np.sqrt(fr[PA] * fr[PB]) / WEIGHT_WIN[L]
                fin = np.isfinite(w) & act
                for variant, vmask in (("all", np.ones(len(PA), bool)), ("broad", broad[PA] & broad[PB])):
                    for j, key in enumerate(keys):
                        idx = sets[j]; ok = fin[idx] & vmask[idx]
                        if ok.sum() < MIN_PAIRS:
                            continue
                        wj, A, B = w[idx][ok], PA[idx][ok], PB[idx][ok]
                        scale_all = float(np.abs(wj).mean())          # every pair of the population, whatever its labels
                        res = stat(code[A], code[B], wj, scale_all)
                        if res is None:
                            continue
                        la, lb = loc[A], loc[B]
                        perm = [stat(P[la], P[lb], wj, scale_all) for P in PERM[j]]
                        perm = [r for r in perm if r is not None]
                        pf = np.array([r["frac"] for r in perm]); pa = np.array([r["frac_all"] for r in perm])
                        uu = pops[key]
                        base = dict(session=stem, subject=s, region=key[0], probe=key[1], L=L, state=state, variant=variant,
                                    n_supra=int((grp[uu] == "supra").sum()), n_infra=int((grp[uu] == "infra").sum()),
                                    scale_all=scale_all)
                        rows.append(dict(base, series="observed", **res,
                                         perm_mean_frac=float(np.nanmean(pf)) if len(pf) else np.nan,
                                         perm_sd_frac=float(np.nanstd(pf)) if len(pf) else np.nan,
                                         perm_mean_frac_all=float(np.nanmean(pa)) if len(pa) else np.nan,
                                         perm_sd_frac_all=float(np.nanstd(pa)) if len(pa) else np.nan))
                        if perm:
                            rows.append(dict(base, series="labelperm", **perm[0]))
        if not rows:
            return stem, "no population had enough active cross-layer pairs"
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f".tmp_{stem}.parquet"; pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(OUT / f"{stem}.parquet")
        return stem, f"ok ({len(pops)} populations, {len(cols):,} pairs, L={sorted(DW)}, {time.time() - t0:.0f}s)"
    except Exception:
        return stem, "FAIL " + traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(RUN.glob("*.npz")) if a.force or not (OUT / f"{f.stem}.parquet").exists()]
    print(f"{len(files)} sessions -> {OUT}", flush=True)
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        fut = {ex.submit(one_session, f): f for f in files}
        for i, c in enumerate(as_completed(fut), 1):
            stem, msg = c.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(files)}] {stem}: {msg}", flush=True)


if __name__ == "__main__":
    main()
