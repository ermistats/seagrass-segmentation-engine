"""Common offset between the 2011 orthophoto, to which the drone maps are tied, and Sentinel-2.

For moves on a 2.5 m raster the land share of the drone maps per cell is compared with the near infrared
of the 18 overpasses, cut at 0.12, within two cells of the shoreline. The move with the highest mean
correlation over the six flights is taken. Classes of the seabed are not used.
"""

import json

import numpy as np
from config import CACHE, DRONE, FLIGHTS, OFFSETS, SAMOS, WORK
from s1_fetch_samos import samos_acquisitions
from scipy import ndimage

from posimap.satellite.labels import count_classes, load_drone_map
from posimap.satellite.read import read_reflectance

EAST, NORTH, CUT = np.arange(-5, 12.6, 2.5), np.arange(-10, 5.1, 2.5), 0.12

if __name__ == "__main__":
    nir = np.nanmedian([read_reflectance(a, "nir", SAMOS, CACHE) for a in samos_acquisitions()], 0)
    nir = np.clip(nir, 0, CUT)
    out, total = {}, 0.0
    for code, (name, _) in FLIGHTS.items():
        cls, land, origin = load_drone_map(DRONE / f"{code}_v6.npz")
        r = np.zeros((len(NORTH), len(EAST)))
        for i, dn in enumerate(NORTH):
            for j, de in enumerate(EAST):
                n = count_classes(cls, land, origin, SAMOS, (OFFSETS[code][0] + de, OFFSETS[code][1] + dn))
                full = (n.sum(-1) == 1600) & np.isfinite(nir)
                share = n[..., 6] / 1600.0
                k = full & ndimage.binary_dilation(full & (share > 0.02) & (share < 0.98), iterations=2)
                r[i, j] = np.corrcoef(share[k], nir[k])[0, 1]
        i, j = np.unravel_index(r.argmax(), r.shape)
        out[name] = {"east": float(EAST[j]), "north": float(NORTH[i]), "r": round(float(r[i, j]), 3)}
        total = total + r
    i, j = np.unravel_index(total.argmax(), total.shape)
    out["common"] = {"east": float(EAST[j]), "north": float(NORTH[i]), "r": round(float(total[i, j] / 6), 3)}
    (WORK / "position.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
