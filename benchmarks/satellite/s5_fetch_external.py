"""Step 5. Download the field points and the Sentinel-2 windows around them.

Only the positions are used here. The attributes are read in step 6, after the model is frozen.
The tables hold no survey date. The images are from the autumns 2023 to 2025, around the years of
publication of the three records (October 2024, March 2025, March 2026).
"""

import json
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
from config import CACHE, EXTERNAL, WORK

from posimap.satellite.composite import build_composite
from posimap.satellite.grid import Grid, lonlat_to_xy, utm_epsg
from posimap.satellite.stac import group_acquisitions, search_scenes
from posimap.satellite.validate import point_groups

RECORDS = {"xiromero": 13868872, "kythros": 14998786, "argolic": 18842147}
START, END, MONTHS = "2023-09-01", "2025-12-31", (9, 10, 11, 12)
LINK, MARGIN, N_SCENES, N_CANDIDATES = 5000.0, 1500.0, 8, 10
KEEP = (".shp", ".dbf", ".shx", ".prj", ".cpg", ".pdf")
HEAD = {"User-Agent": "posimap"}


def fetch(url):
    if not url.startswith("https://zenodo.org/"):
        raise ValueError(f"unexpected host: {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=120) as r:
        return r.read()


def download():
    for area, rec in RECORDS.items():
        folder = EXTERNAL / area
        folder.mkdir(parents=True, exist_ok=True)
        meta = json.loads(fetch(f"https://zenodo.org/api/records/{rec}"))
        for f in meta["files"]:
            ext = "." + f["key"].rsplit(".", 1)[-1].lower()
            path = folder / ("description.pdf" if ext == ".pdf" else f"points{ext}")
            if ext in KEEP and f["size"] < 5_000_000 and not path.exists():
                path.write_bytes(
                    fetch(f"https://zenodo.org/api/records/{rec}/files/{urllib.parse.quote(f['key'])}/content")
                )
                print(area, path.name, f["size"], flush=True)


def positions(area):
    import shapefile

    with shapefile.Reader(str(EXTERNAL / area / "points.shp")) as r:
        return np.array([s.points[0] if s.points else (np.nan, np.nan) for s in r.shapes()], float)


def windows(area):
    """Windows around groups of points: ``(grid, indices of the points)``."""
    p = positions(area)
    epsg = utm_epsg(float(np.nanmean(p[:, 0])), float(np.nanmean(p[:, 1])))
    x, y = lonlat_to_xy(p[:, 0], p[:, 1], epsg)
    g = point_groups(x, y, LINK)
    for k in np.unique(g):
        i = np.flatnonzero(g == k)
        box = (x[i].min(), y[i].min(), x[i].max() + 1, y[i].max() + 1)
        yield Grid.from_bounds(box, epsg, margin=MARGIN), i


def window_composite(grid, bands=("blue", "green", "red", "nir")):
    scenes = search_scenes(grid.bbox, START, END, max_cloud=20.0, months=MONTHS)
    acq = group_acquisitions([s for s in scenes if s.epsg == grid.epsg], grid)
    return build_composite(acq, grid, bands=bands, n_scenes=N_SCENES, max_candidates=N_CANDIDATES,
                           cache=CACHE, workers=8)  # fmt: skip


if __name__ == "__main__":
    t = time.time()
    download()
    used = {}
    for area in sys.argv[1:] or RECORDS:  # areas can be fetched side by side
        for k, (grid, i) in enumerate(windows(area)):
            comp = window_composite(grid)
            used[f"{area} {k}"] = {"points": len(i), "grid": grid.key, "scenes": [s.__dict__ for s in comp.scenes],
                                   "deep_water_noise": comp.noise}  # fmt: skip
            print(area, k, len(i), grid.shape, [s.date for s in comp.scenes], f"{time.time() - t:.0f} s", flush=True)
        (WORK / f"external_images_{area}.json").write_text(json.dumps(used, indent=1))
    sys.exit(0)
