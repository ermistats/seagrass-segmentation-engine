"""From a folder of drone photographs to a georeferenced mosaic.

:func:`make_mosaic` runs the chain. Its steps can be called one by one, with other photographs or placements in between:

1. ``metadata.read_folder``  position, height, camera angles, lens and time of every photograph
2. :func:`locate`            map coordinates, flights, photographs that cannot be used
3. :func:`survey`            point features, the seabed band and the quality of every photograph
4. :func:`set_heights`       height above the water, given or worked out from the photographs
5. ``adjust.place``          one network of similarities for all photographs
6. ``blend.choose``          the best photograph of every place
7. :func:`even_out`          one light for all of them
8. ``blend.blend``           seams, output
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from pyproj import Transformer
from rasterio.crs import CRS

from .. import __version__
from ..raster import utm_crs
from . import match
from .adjust import Placement, place, water_level
from .blend import Grid, blend, choose
from .colour import apply_colours, fit_colours, remove_sky, thumbnail
from .metadata import Photo, number_flights, read_folder

#: ``clean(image, photo) -> (image, weight)``: gets an RGB photograph and its :class:`~posimap.photos.metadata.Photo`,
#: returns it cleaned, with the weight of every pixel (0 glare, 1 clear) or None.
Clean = Callable[[np.ndarray, Photo], "tuple[np.ndarray, np.ndarray | None]"]

MAX_TILT = 10.0  # degrees from straight down; beyond, one scale per photograph is too simple
HEIGHTS = (15.0, 500.0)  # metres above the water: leaves out photographs taken while climbing
#: Height at which photographs are paired while the height is not known yet; drones rarely fly higher above the sea.
ASSUMED_HEIGHT = 120.0
MEMORY = 1.0e9  # bytes of photographs that are kept while drawing


@dataclass
class MosaicResult:
    path: Path  # GeoTIFF: red, green, blue, alpha
    report_path: Path
    report: dict
    grid: Grid
    crs: CRS
    placements: list[Placement]  # of all photographs that could be placed
    drawn: list[int]  # numbers of the placements that are in the mosaic


# ---------------------------------------------------------------------------------------------- steps


def load(photo: Photo, width: int | None = None) -> np.ndarray:
    """RGB copy of a photograph, ``width`` pixels wide or as large as the file. Large JPEG files are decoded reduced."""
    width = min(width or photo.width, photo.width)
    reduced = {8: cv2.IMREAD_REDUCED_COLOR_8, 4: cv2.IMREAD_REDUCED_COLOR_4, 2: cv2.IMREAD_REDUCED_COLOR_2}
    flag = next((flag for k, flag in reduced.items() if photo.width // k >= width), cv2.IMREAD_COLOR)
    image = cv2.imread(str(photo.path), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise OSError(f"{photo.path}: cannot be read as an image")
    size = width, round(photo.height * width / photo.width)
    if image.shape[1::-1] != size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def locate(photos: list[Photo], crs=None, max_tilt: float = MAX_TILT) -> CRS:
    """Fill in map coordinates and flights, and mark photographs that cannot be used. Returns the CRS of the map."""
    lon, lat = np.array([(p.lon, p.lat) for p in photos]).T
    crs = CRS.from_user_input(crs) if crs else utm_crs(float(np.median(lon)), float(np.median(lat)))
    if not crs.is_projected or abs(crs.linear_units_factor[1] - 1) > 1e-9:
        raise ValueError(f"the mosaic needs a projected CRS in metres, not {crs.to_string()}")
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = t.transform(lon, lat)
    x2, y2 = t.transform(lon, lat + 1e-3)
    north = np.degrees(np.arctan2(np.subtract(x2, x), np.subtract(y2, y)))
    number_flights(photos)
    for p, *v in zip(photos, x, y, north):
        p.x, p.y, p.north = map(float, v)
        if abs(p.pitch + 90) > max_tilt:
            p.reject = "camera tilted"
        elif p.yaw is None:
            p.reject = "no heading"
    return crs


def survey(photos: list[Photo], seabed: bool = True, workers: int = 4) -> tuple[list, list | None]:
    """Point features and seabed bands of all photographs; sets their ``sharpness`` and ``glare``."""

    def look(p: Photo):
        image = load(p, match.FEATURE_WIDTH)
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        h, w = grey.shape
        middle = grey[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        p.sharpness, p.glare = float(cv2.Laplacian(middle, cv2.CV_32F).var()), float((grey > 245).mean())
        return match.find_features(image), match.seabed_band(image) if seabed else None

    with ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(look, photos))
    return [f for f, _ in found], [b for _, b in found] if seabed else None


def set_heights(photos: list[Photo], level: float | dict[int, float] | None, matches: dict, heights=HEIGHTS) -> dict:
    """Fill in ``above_water`` and return the altitude of the water for every flight, with its origin.

    ``level`` is one number, one per flight, or None: then it is worked out from the matches (see
    :func:`~posimap.photos.adjust.water_level`). A flight with too few matches is taken to have started at the water's
    edge, at altitude 0; the report says so.
    """
    out = {}
    for f in sorted({p.flight for p in photos}):
        given = level.get(f) if isinstance(level, dict) else level
        if given is not None:
            out[f] = dict(altitude_m=float(given), source="given")
            continue
        own = {(i, j): m for (i, j), m in matches.items() if photos[i].flight == photos[j].flight == f}
        found, pairs = water_level(photos, own)
        source = f"photographs, {pairs} pairs" if found is not None else "assumed: take-off at the water's edge"
        out[f] = dict(altitude_m=found or 0.0, source=source)
    for p in photos:
        p.above_water = p.altitude - out[p.flight]["altitude_m"]
        if not p.reject and not heights[0] <= p.above_water <= heights[1]:
            p.reject = "too low or too high above the water"
    return out


def prepared(
    p: Placement, width: int, clean: Clean | None = None, sky: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """A photograph as it enters the mosaic, before its light is evened out, and its weights."""
    image, weight = load(p.photo, width), None
    if clean is not None:
        image, weight = clean(image, p.photo)
        if weight is not None:  # a soft map a quarter as wide: the choice between photographs must not follow specks
            size = max(1, image.shape[1] // 4), max(1, image.shape[0] // 4)
            small = cv2.resize(weight.astype(np.float32), size, interpolation=cv2.INTER_AREA)
            weight = cv2.GaussianBlur(small, (0, 0), max(small.shape[1] / p.size[0], 0.5))  # sigma of 1 m
    return (remove_sky(image, p.size[0]) if sky else image), weight


def even_out(
    placements: list[Placement], widths: list[int], clean: Clean | None = None, sky: bool = True, workers: int = 4
) -> tuple[np.ndarray, dict]:
    """Colour offsets of all photographs (see ``colour.fit_colours``) and their report."""
    with ThreadPoolExecutor(workers) as pool:
        thumbs = list(pool.map(lambda p, w: thumbnail(*prepared(p, w, clean, sky)), placements, widths))
    return fit_colours(placements, thumbs)


class _Recent:
    """Results of ``make(k)``; the latest stay in memory up to a number of bytes. Safe to share between threads."""

    def __init__(self, make, limit: float = MEMORY):
        self.make, self.limit, self.kept, self.bytes = make, limit, OrderedDict(), 0
        self.lock, self.busy = threading.Lock(), {}

    def __call__(self, k: int):
        with self.lock:
            own = self.busy.setdefault(k, threading.Lock())
        with own:  # a second thread that asks for the same photograph waits instead of reading it again
            with self.lock:
                if k in self.kept:
                    self.kept.move_to_end(k)
                    return self.kept[k]
            made = self.make(k)
            with self.lock:
                self.kept[k] = made
                self.bytes += self._size(made)
                while self.bytes > self.limit and len(self.kept) > 1:
                    self.bytes -= self._size(self.kept.popitem(last=False)[1])
            return made

    @staticmethod
    def _size(made) -> int:
        return sum(a.nbytes for a in made if a is not None)


def draw(
    placements: list[Placement],
    out: str | Path,
    crs,
    res: float,
    *,
    colour: bool | np.ndarray = True,
    clean: Clean | None = None,
    sky: bool | None = None,
    workers: int = 4,
    log=lambda *_: None,
) -> tuple[Grid, dict]:
    """Even out the light of placed photographs and blend them. ``colour`` may hold offsets that are known already."""
    sky = clean is None if sky is None else sky
    widths = [min(p.photo.width, max(match.FEATURE_WIDTH, int(np.ceil(p.size[0] / res)))) for p in placements]
    offsets, light = None, None
    if colour is True:
        log("light")
        offsets, light = even_out(placements, widths, clean, sky, workers)
    elif colour is not False:
        offsets = np.asarray(colour, float)

    def source(k):
        image, weight = prepared(placements[k], widths[k], clean, sky)
        return (image if offsets is None else apply_colours(image, offsets[k])), weight

    grid, cover = blend(placements, _Recent(source), out, crs, res, workers=workers, log=log)
    return grid, dict(colour=light, cover=cover)


# ---------------------------------------------------------------------------------------------- the chain


@contextmanager
def _one_thread_each():
    """OpenCV runs single-threaded while the work is spread over our own threads; restored afterwards."""
    n = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(n)


def solve(
    photos: list[Photo],
    *,
    crs=None,
    water_level: float | dict[int, float] | None = None,
    max_tilt: float = MAX_TILT,
    seabed: bool = True,
    workers: int = 4,
    log=lambda *_: None,
) -> tuple[list[Placement], CRS, dict]:
    """Steps 2 to 5: the placements of all usable photographs, the CRS, and a report."""
    crs = locate(photos, crs, max_tilt)
    known = isinstance(water_level, (int, float)) or (
        isinstance(water_level, dict) and all(p.flight in water_level for p in photos)
    )
    if known:
        set_heights(photos, water_level, {})
    else:
        for p in photos:
            p.above_water = ASSUMED_HEIGHT
    use = [p for p in photos if not p.reject]
    if not use:
        raise ValueError(f"no usable photograph: {dict(Counter(p.reject for p in photos))}")
    log(f"features of {len(use)} photographs")
    features, bands = survey(use, seabed, workers)
    pairs = match.candidate_pairs(np.array([(p.x, p.y) for p in use]), np.array([p.ground_width for p in use]))
    log(f"matching {len(pairs)} pairs")
    matches = match.match_all(features, pairs, workers)
    water = set_heights(use, water_level, matches)
    kept = {k: n for n, k in enumerate(k for k, p in enumerate(use) if not p.reject)}
    if not kept:
        raise ValueError("no photograph lies in the range of heights; check water_level")
    matches = {(kept[i], kept[j]): m for (i, j), m in matches.items() if i in kept and j in kept}
    use, bands = [use[k] for k in kept], [bands[k] for k in kept] if seabed else None
    log(f"placing {len(use)} photographs, {len(matches)} pairs share points")
    placements, network = place(use, matches, bands, workers=workers, log=log)
    return placements, crs, dict(water=water, network=network)


def make_mosaic(
    photos: str | Path | list[Photo],
    out: str | Path,
    *,
    res: float = 0.08,
    crs=None,
    water_level: float | dict[int, float] | None = None,
    table: str | Path | None = None,
    focal: float | None = None,
    max_tilt: float = MAX_TILT,
    same_place: float = 8.0,
    seabed: bool = True,
    colour: bool = True,
    sky: bool | None = None,
    clean: Clean | None = None,
    workers: int | None = None,
    log=lambda *_: None,
) -> MosaicResult:
    """Make a georeferenced mosaic (GeoTIFF with alpha) and a report (JSON beside it) from drone photographs.

    :param photos: a folder, or the photographs from ``metadata.read_folder``.
    :param res: pixel of the mosaic in metres. The photographs are read at about this resolution, not finer.
    :param crs: a projected CRS in metres; by default the UTM zone of the survey.
    :param water_level: altitude of the water in the reference of the drone's altitudes, one number or one per flight
        ({1: -36, 2: -62}). For drones that record the height above take-off this is minus the height of the take-off
        point above the sea. None: worked out from the photographs.
    :param table: CSV file with the metadata, for copies without tags.
    :param focal: focal length / width of the image, replaces that of the tags.
    :param max_tilt: photographs tilted further from the vertical are left out, degrees.
    :param same_place: of several photographs within this distance only the best is drawn, metres. 0 draws all.
    :param seabed: place photographs by the shapes of the seabed too, not only by point features.
    :param colour: even out exposure and colour.
    :param sky: take the reflection of the sky off deep water; by default only if there is no ``clean``.
    :param clean: called as ``clean(image, photo)`` for every photograph, returns the image and its weights or None.
    """
    out = Path(out)
    workers = workers or min(4, os.cpu_count() or 1)
    if not isinstance(photos, (list, tuple)):
        photos = read_folder(photos, table, focal, log)
    with _one_thread_each():
        placements, crs, report = solve(
            photos, crs=crs, water_level=water_level, max_tilt=max_tilt, seabed=seabed, workers=workers, log=log
        )
        drawn = choose(placements, same_place)
        log(f"drawing {len(drawn)} photographs")
        out.parent.mkdir(parents=True, exist_ok=True)
        grid, drawing = draw(
            [placements[k] for k in drawn], out, crs, res, colour=colour, clean=clean, sky=sky, workers=workers, log=log
        )
    report = dict(
        software=f"posimap {__version__}",
        mosaic=dict(file=out.name, crs=crs.to_string(), resolution_m=res, width=grid.width, height=grid.height),
        photographs=dict(
            read=len(photos),
            placed=len(placements),
            drawn=len(drawn),
            not_used=dict(Counter(p.reject for p in photos if p.reject)),
        ),
        **report,
        **drawing,
        each=[_record(p, k in drawn) for k, p in enumerate(placements)],
    )
    report_path = out.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=1))
    return MosaicResult(out, report_path, report, grid, crs, placements, drawn)


def _record(p: Placement, drawn: bool) -> dict:
    q = p.photo
    return dict(
        file=q.name,
        flight=q.flight,
        drawn=drawn,
        placed_by=p.how,
        tied_by_points=p.points,
        tied_by_seabed=p.seabed,
        error_m=None if p.error is None else round(p.error, 3),
        heading=round(p.heading, 2),
        heading_recorded=q.yaw,
        scale=round(p.scale, 4),
        above_water_m=round(q.above_water, 1),
        sharpness=round(q.sharpness, 1),
        corners=np.round(p.corners, 2).tolist(),
    )


# ---------------------------------------------------------------------------------------------- command line


def _run(a) -> int:
    import sys
    import time

    t0 = time.time()
    level = None
    if a.water_level:
        level = a.water_level[0] if len(a.water_level) == 1 else dict(enumerate(a.water_level, 1))
    clean = None
    if a.clear_glare:
        from . import glare

        def clean(image, photo):
            c = glare.clean(image, photo.ground_width / image.shape[1])
            return c.image, c.weight

    r = make_mosaic(
        a.photos,
        a.out,
        res=a.res,
        crs=a.crs,
        water_level=level,
        table=a.table,
        focal=a.focal,
        max_tilt=a.max_tilt,
        seabed=not a.points_only,
        clean=clean,
        workers=a.workers,
        log=lambda s: print(f"[{time.time() - t0:6.1f} s] {s}", file=sys.stderr),
    )
    keep = ("mosaic", "photographs", "water", "colour", "cover")
    network = {k: v for k, v in r.report["network"].items() if k in ("placed_by", "error_points_m", "error_seabed_m")}
    print(json.dumps({**{k: r.report[k] for k in keep}, **network, "report": str(r.report_path)}, indent=1))
    return 0


def register(subparsers) -> None:
    """Add ``posimap mosaic`` to the command line."""
    q = subparsers.add_parser("mosaic", help="make a georeferenced mosaic from a folder of drone photographs")
    q.add_argument("photos", help="folder of photographs taken straight down, with the tags of the drone")
    q.add_argument("-o", "--out", default="mosaic.tif", help="GeoTIFF to write (default: %(default)s)")
    q.add_argument("--res", type=float, default=0.08, help="pixel in metres (default: %(default)s)")
    q.add_argument("--crs", help="projected CRS in metres (default: the UTM zone)")
    q.add_argument(
        "--water-level",
        type=float,
        nargs="+",
        metavar="M",
        help="altitude of the water relative to the take-off point, usually negative; one number, or one per flight in "
        "order of time (default: worked out from the photographs)",
    )
    q.add_argument("--table", help="CSV with file, lat, lon, altitude, yaw, focal, for copies without tags")
    q.add_argument("--focal", type=float, help="focal length / image width, replaces that of the tags")
    q.add_argument("--max-tilt", type=float, default=MAX_TILT, help="degrees from straight down (default: %(default)s)")
    q.add_argument("--points-only", action="store_true", help="do not compare the seabed: faster, for rocky coasts")
    q.add_argument("--clear-glare", action="store_true", help="clear sun glare and ripples, and avoid what is left")
    q.add_argument("--workers", type=int, help="threads (default: up to 4)")
    q.set_defaults(run=_run)
