"""Six Samos flights as training files: data/samos/<flight>.npz.

Needs the original mosaics (not public) and the frozen maps and discs of the data deposit.
Set POSIMAP_MOSAICS to the folder of the mosaics and POSIMAP_DEPOSIT to the deposit, and list the files in
data/samos/mosaics.json.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from affine import Affine

from posimap.labels import Discs
from posimap.raster import open_mosaic

FLIGHTS = {  # public name: (code in the deposit, site)
    "west1": ("M2a", "west"),
    "west2": ("M2b", "west"),
    "west3": ("BAY", "west"),
    "east1": ("M5", "east"),
    "east2": ("M6", "east"),
    "east3": ("MOU", "east"),
}


def mosaic_path(name: str) -> Path:
    """File of a mosaic, from data/samos/mosaics.json: {"west1": "path below POSIMAP_MOSAICS", ...}."""
    files = json.loads(Path("data/samos/mosaics.json").read_text())
    return Path(os.environ.get("POSIMAP_MOSAICS", ".")) / files[name]


def prepare(name: str, deposit: Path, out: Path) -> None:
    code, site = FLIGHTS[name]
    z = np.load(deposit / f"drone_map/frozen_npz/{code}_v6.npz")
    g, (h, w) = z["g"], z["C"].shape
    tr = Affine(g[0], 0, g[4], 0, g[3], g[5])
    scene = open_mosaic(mosaic_path(name), grid=(tr, w, h), src_crs="EPSG:32635")
    discs = Discs.from_json(deposit / f"training_discs/{code}.json")
    meta = dict(flight=name, code=code, site=site, crs="EPSG:32635", transform=list(tr)[:6])
    np.savez_compressed(
        out / f"{name}.npz", rgb=scene.rgb, valid=scene.valid, water=z["water"], land=z["land"], d=z["d"],
        cls=z["C"], discs=discs.data, meta=json.dumps(meta),
    )  # fmt: skip
    seen = float((scene.valid & z["water"]).sum() / z["water"].sum())
    print(name, (h, w), "discs", len(discs), f"water with photograph {seen:.4f}")


if __name__ == "__main__":
    out = Path("data/samos")
    out.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:] or FLIGHTS:
        prepare(n, Path(os.environ["POSIMAP_DEPOSIT"]), out)
