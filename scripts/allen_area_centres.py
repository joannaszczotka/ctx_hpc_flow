"""Allen CCF v3 area centres (25 um BrainGlobe atlas, one hemisphere) for the cortical areas used here.

Writes outputs/cortex_areas/allen_area_centres.csv: area, ap_um (from the atlas front; larger = more posterior),
dv_um (from the top), ml_um (from the midline), n_vox.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

REPO = Path(__file__).resolve().parents[1]
ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
AREAS = ["MOs", "MOp", "ACA", "SSp", "SSs", "AUD", "RSP", "VISa", "VISam", "VISpm", "VISrl", "VISl", "VISp",
         "VISal", "VISli", "VISpor", "PL", "ILA", "ORB", "FRP"]


def main():
    ann = tifffile.imread(ATLAS / "annotation.tiff")      # orientation asr: AP, DV, LR
    st = pd.read_csv(ATLAS / "structures.csv")
    half = ann[:, :, : ann.shape[2] // 2]
    res = 25.0
    out = []
    for a in AREAS:
        r = st[st.acronym == a]
        if r.empty:
            continue
        sid = int(r.id.iloc[0])
        desc = st[st.structure_id_path.str.contains(f"/{sid}/")].id.to_numpy()
        ap, dv, ml = np.nonzero(np.isin(half, desc))
        if ap.size == 0:
            continue
        out.append(dict(area=a, ap_um=ap.mean() * res, dv_um=dv.mean() * res,
                        ml_um=(half.shape[2] - ml).mean() * res, n_vox=ap.size))
    f = REPO / "outputs" / "cortex_areas" / "allen_area_centres.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(f, index=False)
    print("wrote", f)


if __name__ == "__main__":
    main()
