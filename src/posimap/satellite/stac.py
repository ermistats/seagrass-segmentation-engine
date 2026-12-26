"""Search of Sentinel-2 L2A scenes in a STAC catalogue, without an account.

The reflectance offset
----------------------
Since processing baseline 04.00 (January 2022) Sentinel-2 L2A stores ``DN = 10000 * rho + 1000``.
The two collections of Earth Search treat this offset in different ways:

* ``sentinel-2-c1-l2a`` keeps the stored values. Scale 0.0001 and offset -0.1 must be applied.
* ``sentinel-2-l2a`` has the offset already removed when ``earthsearch:boa_offset_applied`` is true,
  but its ``raster:bands`` entry still lists -0.1. Applying it again shifts the reflectance by -0.1.
  Its values are also cut at DN 1, which removes most of the red and near-infrared signal over water.

:func:`resolve_scaling` holds this rule. The first collection is the default.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .grid import Grid

__all__ = ["Asset", "Scene", "resolve_scaling", "search_scenes", "group_acquisitions", "EARTH_SEARCH"]

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
DEFAULT_COLLECTION = "sentinel-2-c1-l2a"
USER_AGENT = "posimap"

#: Band names of the catalogue and their pixel size in metres.
BANDS = {
    "coastal": 60, "blue": 10, "green": 10, "red": 10, "rededge1": 20, "nir": 10, "swir16": 20, "scl": 20,
}  # fmt: skip


@dataclass(frozen=True)
class Asset:
    """One raster file: ``reflectance = DN * scale + offset``, DN 0 is no data."""

    href: str
    scale: float
    offset: float
    res: float
    bounds: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class Scene:
    """One Sentinel-2 tile of one overpass."""

    id: str
    datetime: str
    epsg: int
    cloud: float
    sun_elevation: float
    baseline: str
    collection: str
    group: str
    assets: dict[str, Asset] = field(repr=False, hash=False)

    @property
    def date(self) -> str:
        return self.datetime[:10]


def resolve_scaling(properties: dict, band: dict) -> tuple[float, float]:
    """Scale and offset that turn the stored numbers into surface reflectance (see the module text)."""
    scale = float(band.get("scale", 1e-4))
    applied = properties.get("earthsearch:boa_offset_applied")
    if applied is True:
        return scale, 0.0
    if "offset" in band and band["offset"] is not None:
        return scale, float(band["offset"])
    baseline = float(properties.get("s2:processing_baseline") or 0)
    return scale, -0.1 if baseline >= 4.0 else 0.0


def _bounds(asset: dict) -> tuple[float, float, float, float] | None:
    t, s = asset.get("proj:transform"), asset.get("proj:shape")
    if not t or not s:
        return None
    return t[2], t[5] + t[4] * s[0], t[2] + t[0] * s[1], t[5]


def _epsg(properties: dict) -> int:
    if properties.get("proj:epsg"):
        return int(properties["proj:epsg"])
    return int(str(properties["proj:code"]).split(":")[-1])


def parse_item(item: dict) -> Scene:
    """STAC item to :class:`Scene`."""
    p = item["properties"]
    assets = {}
    for name, res in BANDS.items():
        a = item["assets"].get(name)
        if a is None:
            continue
        band = (a.get("raster:bands") or [{}])[0]
        scale, offset = (1.0, 0.0) if name == "scl" else resolve_scaling(p, band)
        assets[name] = Asset(a["href"], scale, offset, float(band.get("spatial_resolution", res)), _bounds(a))
    # Tiles of one overpass share platform and data take. Their sensing times differ by seconds.
    group = p.get("s2:datatake_id") or f"{p.get('platform')}_{p['datetime'][:10]}"
    return Scene(
        id=item["id"], datetime=p["datetime"], epsg=_epsg(p), cloud=float(p.get("eo:cloud_cover", 0.0)),
        sun_elevation=float(p.get("view:sun_elevation", float("nan"))),
        baseline=str(p.get("s2:processing_baseline", "")), collection=item.get("collection", ""),
        group=group, assets=assets,
    )  # fmt: skip


def _request(url: str, body: dict | None, timeout: float, tries: int = 4) -> dict:
    data = None if body is None else json.dumps(body).encode()
    head = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, head), timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(2.0**k)
    raise RuntimeError("unreachable")


def search_scenes(
    bbox: Sequence[float],
    start: str,
    end: str,
    *,
    max_cloud: float = 20.0,
    months: Iterable[int] | None = None,
    collection: str = DEFAULT_COLLECTION,
    url: str = EARTH_SEARCH,
    timeout: float = 60.0,
) -> list[Scene]:
    """All scenes that touch ``bbox`` (west, south, east, north; degrees) from ``start`` to ``end``.

    ``start`` and ``end`` are dates (YYYY-MM-DD), both included. ``months`` keeps only these calendar
    months. ``max_cloud`` is the cloud cover of the whole tile in per cent; the cover inside the
    study window is measured later from the scene classification.
    """
    body = {
        "collections": [collection],
        "bbox": [float(v) for v in bbox],
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "limit": 100,
    }
    items, target = [], f"{url}/search"
    while True:
        page = _request(target, body, timeout)
        items += page.get("features", [])
        nxt = next((k for k in page.get("links", []) if k.get("rel") == "next"), None)
        if not nxt or not page.get("features"):
            break
        target, body = nxt["href"], nxt.get("body", body)
    keep = None if months is None else set(months)
    scenes = [parse_item(i) for i in items]
    scenes = [s for s in scenes if keep is None or int(s.datetime[5:7]) in keep]
    return sorted(scenes, key=lambda s: (s.datetime, s.id))


def _covered(scene: Scene, grid: Grid) -> float:
    """Share of the grid inside the tile; 0.5 when it cannot be told from the metadata."""
    b = next((a.bounds for a in scene.assets.values() if a.bounds), None)
    if b is None or scene.epsg != grid.epsg:
        return 0.5
    g = grid.bounds
    w = max(0.0, min(b[2], g[2]) - max(b[0], g[0]))
    h = max(0.0, min(b[3], g[3]) - max(b[1], g[1]))
    return w * h / ((g[2] - g[0]) * (g[3] - g[1]))


def group_acquisitions(scenes: Iterable[Scene], grid: Grid) -> list[tuple[Scene, ...]]:
    """Group tiles by overpass, best cover first; one tile is enough when it holds the whole grid."""
    groups: dict[str, list[Scene]] = {}
    for s in scenes:
        groups.setdefault(s.group, []).append(s)
    out = []
    for tiles in groups.values():
        tiles = sorted(tiles, key=lambda s: (-_covered(s, grid), s.id))
        if _covered(tiles[0], grid) > 0.999:
            tiles = tiles[:1]
        out.append(tuple(t for t in tiles if _covered(t, grid) > 0))
    return sorted((g for g in out if g), key=lambda g: g[0].datetime)
