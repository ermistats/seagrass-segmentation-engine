"""Step 1. Read the Samos window of 17 clear autumn overpasses into the cache."""

import sys
import time

from config import BANDS, CACHE, SAMOS, SAMOS_DATES

from posimap.satellite.read import prefetch
from posimap.satellite.stac import group_acquisitions, search_scenes


def samos_acquisitions():
    out = []
    for year in sorted({d[:4] for d in SAMOS_DATES}):
        scenes = search_scenes(SAMOS.bbox, f"{year}-09-15", f"{year}-12-25", max_cloud=12)
        scenes = [s for s in scenes if "35SMB" in s.id and s.date in SAMOS_DATES]
        out += group_acquisitions(scenes, SAMOS)
    return out


if __name__ == "__main__":
    acq = samos_acquisitions()
    print(len(acq), "overpasses", [a[0].id for a in acq], flush=True)
    for band in ("scl", "nir", *[b for b in BANDS if b != "nir"]):
        t = time.time()
        prefetch([(a, band) for a in acq], SAMOS, CACHE, workers=8)
        print(band, f"{time.time() - t:.0f} s", flush=True)
    sys.exit(0)
