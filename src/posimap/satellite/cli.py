"""Command line of the satellite part: ``posimap satellite map`` and ``posimap satellite scenes``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

__all__ = ["register"]


def _months(text: str) -> list[int]:
    """``9-12`` or ``9,10,11`` to a list; ``11-2`` runs over the new year."""
    out: list[int] = []
    try:
        for part in text.split(","):
            a, _, b = part.partition("-")
            lo, hi = int(a), int(b or a)
            out += list(range(lo, hi + 1)) if lo <= hi else [*range(lo, 13), *range(1, hi + 1)]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of months: {text!r}") from None
    if any(not 1 <= m <= 12 for m in out):
        raise argparse.ArgumentTypeError(f"months run from 1 to 12: {text!r}")
    return sorted(set(out))


def _area(args):
    return json.loads(Path(args.geojson).read_text()) if args.geojson else tuple(args.bbox)


def _first_geometry(area):
    if isinstance(area, dict) and area.get("type") == "FeatureCollection":
        if not area["features"]:
            raise ValueError("the GeoJSON file has no feature")
        return area["features"][0]
    return area


def _run_map(args) -> int:
    from .mapping import map_area
    from .model import load_model

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    model = load_model(Path(args.model)) if args.model else None
    res = map_area(
        _first_geometry(_area(args)), args.start, args.end, args.out, model=model, months=args.months,
        n_scenes=args.scenes, max_cloud=args.max_cloud, max_land_distance=args.max_land_distance,
        mask_hidden=not args.keep_hidden, margin=args.margin, cache=args.cache, workers=args.workers,
    )  # fmt: skip
    report = {"file": str(res.path), "hectares": res.area_ha(), "scenes": [s.id for s in res.scenes]}
    print(json.dumps(report, indent=1))
    return 0


def _run_scenes(args) -> int:
    from shapely.geometry import shape

    from .stac import search_scenes

    area = _first_geometry(_area(args))
    bbox = shape(area.get("geometry", area)).bounds if isinstance(area, dict) else area
    for s in search_scenes(bbox, args.start, args.end, max_cloud=args.max_cloud, months=args.months):
        print(f"{s.date}  {s.id}  cloud {s.cloud:5.1f} %  sun {s.sun_elevation:4.1f} deg")
    return 0


def register(subparsers) -> argparse.ArgumentParser:
    """Add ``satellite`` to the sub-commands of the main program.

    Each command stores its handler in ``args.run``; the handler takes the parsed arguments and
    returns the exit code.
    """
    p = subparsers.add_parser("satellite", help="map canopy and visibility from Sentinel-2 at 10 m")
    sub = p.add_subparsers(dest="satellite_command", required=True)

    def common(q):
        where = q.add_mutually_exclusive_group(required=True)
        where.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"), help="degrees, WGS 84")
        where.add_argument("--geojson", help="file with one polygon in WGS 84")
        q.add_argument("--start", required=True, help="first date, YYYY-MM-DD")
        q.add_argument("--end", required=True, help="last date, YYYY-MM-DD")
        q.add_argument("--months", type=_months, help="calendar months to use, for example 9-12")
        q.add_argument("--max-cloud", type=float, default=20.0, help="cloud cover of the tile in per cent")

    m = sub.add_parser("map", help="write a GeoTIFF: canopy share, visible share, number of overpasses")
    common(m)
    m.add_argument("--out", required=True, help="GeoTIFF to write")
    m.add_argument("--scenes", type=int, default=8, help="overpasses in the median")
    m.add_argument("--max-land-distance", type=float, help="leave out water farther from land, in metres")
    m.add_argument("--margin", type=float, default=1500.0, help="extra border read around the area, in metres")
    m.add_argument("--keep-hidden", action="store_true", help="keep the share where the seabed is not visible")
    m.add_argument("--model", help="folder with another model")
    m.add_argument("--cache", help="folder that keeps the downloaded windows")
    m.add_argument("--workers", type=int, default=5)
    m.set_defaults(run=_run_map)

    s = sub.add_parser("scenes", help="list the scenes of an area")
    common(s)
    s.set_defaults(run=_run_scenes)
    return p
