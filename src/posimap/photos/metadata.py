"""Where a photograph was taken, how the camera pointed, and through which lens.

Everything is read from the tags of the file: EXIF, and the XMP block in which drones store the height above the
take-off point and the angles of the gimbal. Copies that lost their tags can be given a table instead
(:func:`read_table`).
"""

from __future__ import annotations

import csv
import re
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning, RasterioIOError

IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
#: Diagonal of the 36 x 24 mm frame to which "35 mm equivalent" focal lengths refer.
DIAGONAL_35MM = 43.2666
#: A pause longer than this between two photographs starts a new flight: the compass may have been set anew.
PAUSE_S = 180.0


@dataclass
class Photo:
    """One photograph. Angles in degrees, lengths in metres; the last block is filled in by the later steps."""

    path: Path
    width: int  # of the file, pixels
    height: int
    lat: float
    lon: float
    altitude: float  # of the drone; above the take-off point if the drone records it, else as in EXIF
    yaw: float | None  # recorded direction of the upper edge of the image, clockwise from north
    pitch: float = -90.0  # -90: straight down
    roll: float = 0.0
    focal: float = 0.8  # focal length / width of the image, so that it holds for copies of any size
    time: datetime | None = None  # in UTC if the file names its time zone, else the clock of the camera
    yaw_body: float | None = None  # direction of the drone itself, a second opinion on ``yaw``

    x: float = 0.0  # position on the map as recorded
    y: float = 0.0
    north: float = 0.0  # direction of true north on the map, clockwise from the grid; up to 3 degrees in UTM
    flight: int = 1
    above_water: float = 0.0
    heading: float | None = None  # true direction of the upper edge from true north, once the photographs are placed
    sharpness: float = 0.0
    glare: float = 0.0  # share of burnt-out pixels
    reject: str = ""  # why the photograph is not used

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def ground_width(self) -> float:
        """Width on the water of the strip that the image covers straight below the drone."""
        return self.above_water / self.focal

    def level_matrix(self) -> np.ndarray:
        r"""Matrix (3, 3) from image coordinates to metres on the water around the point below the drone.

        Image coordinates (u, v) run from 0 to 1 over the image, so they hold for every copy of it; v points down. With
        the tilt :math:`\delta` = 90 + pitch and the ray (x, y, 1) of a pixel, the water is met at

        .. math::  U = H x / (\cos\delta + y \sin\delta), \quad
                   V = H (\sin\delta - y\cos\delta) / (\cos\delta + y\sin\delta),

        U to the right of the image and V towards its upper edge.
        """
        d, f, r, h = np.radians(90 + self.pitch), self.focal, self.height / self.width, self.above_water
        ray = np.array([[1 / f, 0, -0.5 / f], [0, r / f, -0.5 * r / f], [0, 0, 1]])
        return np.array([[h, 0, 0], [0, -h * np.cos(d), h * np.sin(d)], [0, np.sin(d), np.cos(d)]]) @ ray


def _number(text) -> float | None:
    try:
        return float(str(text).strip("() "))
    except ValueError:
        return None


def _degrees(value: str | None, ref: str | None) -> float | None:
    """EXIF position '(37) (45) (28.4)' with its hemisphere."""
    parts = [float(q) for q in re.findall(r"-?[\d.]+", value or "")]
    if len(parts) != 3:
        return None
    return (parts[0] + parts[1] / 60 + parts[2] / 3600) * (-1 if (ref or "").strip() in ("S", "W") else 1)


def _moment(created: str | None, taken: str | None, offset: str | None) -> datetime | None:
    """Time of exposure, in UTC if a time zone is known."""
    t = None
    try:
        t = datetime.fromisoformat(created.replace("Z", "+00:00")) if created else None
    except ValueError:
        pass
    if (t is None or t.tzinfo is None) and taken:
        try:
            t = datetime.strptime(taken.strip(), "%Y:%m:%d %H:%M:%S")
            if offset and re.fullmatch(r"[+-]\d\d:\d\d", offset.strip()):
                t = datetime.fromisoformat(t.isoformat() + offset.strip())
        except ValueError:
            pass
    return t.astimezone(timezone.utc) if t is not None and t.tzinfo else t


def _focal(xmp, exif: dict, width: int, height: int) -> float | None:
    """Focal length in widths of the image.

    Best is the value the maker calibrated, in pixels. Otherwise the 35 mm equivalent: it compares diagonals of the full
    sensor, and a 16:9 image is a crop of a 4:3 sensor with the same width.
    """
    calibrated = _number(xmp("CalibratedFocalLength"))
    if calibrated and 0.3 < calibrated / width < 10:
        return calibrated / width
    f35 = _number(exif.get("EXIF_FocalLengthIn35mmFilm"))
    if f35:
        ratio = max(min(width, height) / max(width, height), 2 / 3)
        ratio = 0.75 if min(width, height) / max(width, height) < 0.64 else ratio
        return f35 / DIAGONAL_35MM * float(np.hypot(1, ratio))
    return None


def read_photo(path: str | Path, focal: float | None = None) -> Photo:
    """Read the tags of one photograph. Raises ``ValueError`` if it has no position or no height.

    ``focal`` (focal length / image width) replaces the value of the tags.
    """
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            exif, width, height = src.tags(), src.width, src.height
            packet = " ".join(src.tags(ns="xml:XMP").values()) if "xml:XMP" in src.tag_namespaces() else ""

    def xmp(*names):
        for n in names:
            m = re.search(rf'[\w-]+:{n}="([^"]+)"', packet) or re.search(rf"<[\w-]+:{n}>([^<]+)<", packet)
            if m:
                return m.group(1)
        return None

    lat = _number(xmp("GpsLatitude")) or _degrees(exif.get("EXIF_GPSLatitude"), exif.get("EXIF_GPSLatitudeRef"))
    # one maker writes "GpsLongtitude"
    lon = _number(xmp("GpsLongitude", "GpsLongtitude")) or _degrees(
        exif.get("EXIF_GPSLongitude"), exif.get("EXIF_GPSLongitudeRef")
    )
    if lat is None or lon is None or abs(lat) + abs(lon) < 1e-6:
        raise ValueError("no position in the tags")
    altitude = _number(xmp("RelativeAltitude"))
    if altitude is None:
        altitude = _number(exif.get("EXIF_GPSAltitude"))
    if altitude is None:
        raise ValueError("no height in the tags")
    body = _number(xmp("FlightYawDegree"))
    yaw = _number(xmp("GimbalYawDegree", "Yaw"))
    yaw = body if yaw is None else yaw
    pitch, roll = _number(xmp("GimbalPitchDegree")), _number(xmp("GimbalRollDegree"))
    f = focal or _focal(xmp, exif, width, height)
    if f is None:
        raise ValueError("no focal length in the tags; pass focal (focal length / image width)")
    return Photo(
        path,
        width,
        height,
        lat,
        lon,
        altitude,
        None if yaw is None else yaw % 360,
        -90.0 if pitch is None else pitch,
        roll or 0.0,
        f,
        _moment(xmp("CreateDate"), exif.get("EXIF_DateTimeOriginal"), exif.get("EXIF_OffsetTimeOriginal")),
        None if body is None else body % 360,
    )


def _size(path) -> tuple[int, int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return src.width, src.height


TABLE = ("file", "lat", "lon", "altitude", "yaw", "focal", "pitch", "roll", "time", "yaw_body")


def write_table(photos: list[Photo], path: str | Path) -> None:
    """Keep the tags of photographs in a CSV file, for copies that lose them."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(TABLE)
        for p in photos:
            row = [getattr(p, k) for k in TABLE[1:]]
            w.writerow([p.name, *("" if v is None else v.isoformat() if isinstance(v, datetime) else v for v in row)])


def read_table(path: str | Path, folder: str | Path) -> list[Photo]:
    """Photographs of ``folder`` with the tags of a CSV file (columns as in ``TABLE``; the last four may be missing).

    Rows without a file are left out. ``focal`` is in widths of the image, so a table made from the originals serves for
    copies of any size.
    """
    out = []
    with open(path, newline="") as fh:
        rows = csv.DictReader(fh)
        missing = [k for k in TABLE[:6] if k not in (rows.fieldnames or ())]
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        for row in rows:
            f = Path(folder) / row["file"]
            if not f.exists():
                continue
            v = {k: row[k] for k in TABLE[1:] if row.get(k) not in (None, "")}
            time = datetime.fromisoformat(v.pop("time")) if "time" in v else None
            v = {"yaw": None, **{k: float(q) for k, q in v.items()}}
            out.append(Photo(f, *_size(f), time=time, **v))
    return out


def read_folder(
    folder: str | Path, table: str | Path | None = None, focal: float | None = None, log=lambda *_: None
) -> list[Photo]:
    """All photographs of a folder and its subfolders, in the order in which they were taken.

    Files without usable tags are skipped and named in the log. ``table`` is a CSV file for copies without tags.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder}: no such folder")
    if table is not None:
        photos = read_table(table, folder)
        for p in photos:
            p.focal = focal or p.focal
    else:
        photos = []
        for f in sorted(q for q in folder.rglob("*") if q.suffix.lower() in IMAGES and not q.name.startswith(".")):
            try:
                photos.append(read_photo(f, focal))
            except (ValueError, RasterioIOError) as e:
                log(f"{f.name}: skipped, {e}")
    if not photos:
        raise ValueError(f"{folder}: no photograph with position and height; pass a table for copies without tags")
    photos.sort(key=lambda p: (_seconds(p), p.name))
    return photos


def _seconds(p: Photo) -> float:
    """Seconds on a common scale; a camera clock without a time zone is taken as UTC, which only shifts it."""
    if p.time is None:
        return 0.0
    return (p.time if p.time.tzinfo else p.time.replace(tzinfo=timezone.utc)).timestamp()


def number_flights(photos: list[Photo], pause: float = PAUSE_S) -> None:
    """Set ``flight`` to 1, 2, ... in order of time; a longer pause between two photographs starts the next one."""
    order = sorted(photos, key=_seconds)
    n = 1
    for a, b in zip(order, order[1:] + order[-1:]):
        a.flight = n
        n += _seconds(b) - _seconds(a) > pause
