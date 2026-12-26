"""Shared settings of the satellite benchmark."""

import os
from pathlib import Path

from posimap.satellite.grid import Grid

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "satellite" / "cache"
WORK = ROOT / "data" / "satellite" / "work"
EXTERNAL = ROOT / "data" / "satellite" / "external"
WEIGHTS = ROOT / "src" / "posimap" / "satellite" / "weights"
WORK.mkdir(parents=True, exist_ok=True)

#: Folder with the six drone maps (``<code>_v6.npz``) of the deposit seagrass_samos_2026.
DRONE = Path(os.environ.get(
    "POSIMAP_DRONE_MAPS",
    ROOT / "data/deposit/drone_map/frozen_npz",
))  # fmt: skip

#: Code of the file, name in the paper, site.
FLIGHTS = {
    "M2a": ("West 1", "west"), "M2b": ("West 2", "west"), "BAY": ("West 3", "west"),
    "M5": ("East 1", "east"), "M6": ("East 2", "east"), "MOU": ("East 3", "east"),
}  # fmt: skip

#: Move (east, north) in metres that brings each mosaic onto the 2011 orthophoto. From the deposit
#: (analysis/A5.3/results.json, "offsets_m_east_north"); measured without Sentinel-2.
OFFSETS = {"M2a": (3.0, -3.5), "M2b": (1.0, -7.0), "BAY": (1.0, -2.0),
           "M5": (-1.0, -1.0), "M6": (-2.0, 0.0), "MOU": (-0.5, -1.0)}  # fmt: skip

#: Common move (east, north) from the 2011 orthophoto to the Sentinel-2 images, from the shoreline (s0_position.py).
S2_OFFSET = (5.0, -2.5)

SAMOS = Grid.from_bounds((497741, 4177856, 503678, 4183388), 32635, margin=2500)
BANDS = ("blue", "green", "red", "nir", "rededge1", "coastal")

#: Clear overpasses of tile 35SMB, chosen by date and cloud cover before any model was fitted.
SAMOS_DATES = (
    "2024-09-28", "2024-10-03", "2024-10-08", "2024-10-23", "2024-10-28", "2024-11-02", "2024-11-07",
    "2024-11-27", "2024-12-17", "2025-10-10", "2025-10-30", "2025-12-12", "2026-09-25", "2026-10-05",
    "2026-10-18", "2026-11-07", "2026-12-17",
)  # fmt: skip
