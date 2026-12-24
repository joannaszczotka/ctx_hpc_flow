"""A dorsal-view map of cortical areas (one hemisphere) from the Allen CCFv3 annotation, for drawing values per area.

For every anterior-posterior x medial-lateral column of the 25 um annotation volume (brainglobe allen_mouse_25um_v1.2, 'asr'
orientation; right hemisphere, the midline at the last column), the label of the first non-empty voxel from the dorsal surface,
assigned to the area of AREAS that contains it (Allen structure_id_path); -2 = other isocortex, -3 = other brain, -1 = outside.
Output (git-ignored): outputs/cortex_areas/dorsal_map.npz with D (AP x ML area index), areas, um_per_px; the row is the AP index
(anterior at 0) and the column runs from the lateral edge to the midline, so ML distance from the midline = (n_cols - 1 - col) * um_per_px,
matching outputs/cortex_areas/allen_area_centres.csv (ap_um from the front of the volume, ml_um from the midline).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]
ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
OUT = ROOT / "outputs" / "cortex_areas" / "dorsal_map.npz"
AREAS = ["MOs", "MOp", "ACA", "SSp", "SSs", "AUD", "RSP", "VISa", "VISam", "VISpm", "VISrl", "VISl", "VISp", "VISal", "VISli",
         "VISpor", "PL", "ILA", "ORB", "FRP"]


def main():
    A = tifffile.imread(str(ATLAS / "annotation.tiff")); ST = pd.read_csv(ATLAS / "structures.csv")
    idof = dict(zip(ST.acronym, ST.id)); path = {int(i): str(p) for i, p in zip(ST.id, ST.structure_id_path)}
    H = A[:, :, : A.shape[2] // 2]
    nz = H != 0; first = np.argmax(nz, axis=1)
    top = np.take_along_axis(H, first[:, None, :], axis=1)[:, 0, :]; top[~nz.any(axis=1)] = 0
    def area_of(lab):
        if lab == 0: return -1
        p = path.get(int(lab), "")
        for k, a in enumerate(AREAS):
            if f"/{idof[a]}/" in p: return k
        return -2 if f"/{idof['Isocortex']}/" in p else -3
    amap = {int(l): area_of(l) for l in np.unique(top)}
    D = np.vectorize(lambda l: amap[int(l)])(top).astype(np.int16)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, D=D, areas=np.array(AREAS), um_per_px=25.0)
    print(f"{OUT}: {D.shape}, " + ", ".join(f"{a} {int((D == k).sum())}" for k, a in enumerate(AREAS) if (D == k).any()))


if __name__ == "__main__":
    main()
