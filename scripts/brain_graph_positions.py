"""Atlas positions for every unit of every session, for drawing the brain-wide graph of neurons in one common space.

Each unit of `outputs/slow_edges/<session>_units.parquet` is placed at a random voxel (uniform jitter within the voxel) of its own region
in the Allen CCFv3 annotation (brainglobe allen_mouse_25um_v1.2, one hemisphere), so that units of all mice share one atlas space;
position within a region is schematic. Units whose region is not an Allen acronym (fibre tracts, unassigned) get no position, except the histology spellings of the
subiculum in ALIAS, placed in SUB from a separate random stream.
The brain's surface (a subsample of surface voxels) is stored for drawing the outline.
Output (git-ignored): outputs/brain_graph/units.parquet (session, unit index within the session's units file, region, division, probe,
ap/dv/ml in mm) and outputs/brain_graph/shell.npy (surface points, mm: ap, dv, ml).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]
ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
SE, OUT = ROOT / "outputs" / "slow_edges", ROOT / "outputs" / "brain_graph"
SEED, SHELL_STEP = 0, 40
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB"}      # histology spellings of the subiculum, placed in Allen's SUB


def main():
    A = tifffile.imread(str(ATLAS / "annotation.tiff")); A = A[:, :, A.shape[2] // 2:]          # one hemisphere, medial to lateral
    ST = pd.read_csv(ATLAS / "structures.csv"); idof = dict(zip(ST.acronym, ST.id)); path = {int(i): str(p) for i, p in zip(ST.id, ST.structure_id_path)}
    labs, inv = np.unique(A, return_inverse=True); inv = inv.reshape(A.shape)
    U = pd.concat([pd.read_parquet(f).reset_index(drop=True).assign(unit=lambda d: np.arange(len(d)))
                   for f in sorted(SE.glob("*_units.parquet"))], ignore_index=True)
    rng = np.random.default_rng(SEED); xyz = np.full((len(U), 3), np.nan)
    for rg, k in U.groupby("region"):
        if rg not in idof:
            continue
        vox = np.argwhere(np.array([f"/{idof[rg]}/" in path.get(int(l), "") for l in labs])[inv])
        if len(vox):
            xyz[k.index.to_numpy()] = (vox[rng.integers(len(vox), size=len(k))] + rng.uniform(-0.5, 0.5, (len(k), 3))) * 0.025
    rng2 = np.random.default_rng(SEED + 1)                                          # a separate stream, so no other unit moves
    for rg, k in U[U.region.isin(list(ALIAS))].groupby("region"):
        vox = np.argwhere(np.array([f"/{idof[ALIAS[rg]]}/" in path.get(int(l), "") for l in labs])[inv])
        xyz[k.index.to_numpy()] = (vox[rng2.integers(len(vox), size=len(k))] + rng2.uniform(-0.5, 0.5, (len(k), 3))) * 0.025
    U["ap"], U["dv"], U["ml"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    M = A > 0
    S = M & ~(np.roll(M, 1, 0) & np.roll(M, -1, 0) & np.roll(M, 1, 1) & np.roll(M, -1, 1) & np.roll(M, 1, 2) & np.roll(M, -1, 2))
    OUT.mkdir(parents=True, exist_ok=True)
    U[["session", "unit", "probe", "region", "division", "ap", "dv", "ml"]].to_parquet(OUT / "units.parquet", index=False)
    np.save(OUT / "shell.npy", np.argwhere(S)[::SHELL_STEP] * 0.025)
    print(f"{len(U)} units, {U.session.nunique()} sessions, {int(np.isfinite(xyz[:, 0]).sum())} placed in {U.region[np.isfinite(xyz[:, 0])].nunique()} regions")


if __name__ == "__main__":
    main()
