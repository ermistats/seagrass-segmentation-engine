"""How close the mosaic module comes to the published mosaics of East 1 and East 2.

    python benchmarks/photos/mosaic.py CONFIG WORK {blend,chain,repeat,engine} [--run given|automatic]

CONFIG is a JSON file with the paths of the photographs, their metadata, the stored placement and the published mosaics.
They are private, so only numbers are kept here (``mosaic.json``). WORK takes the mosaics, about 40 MB each.

blend    stored placement and colours, blending of this package
chain    everything from photographs and metadata alone; "given" has the height of the take-off points above the sea and
         the lens with which the published placement was made, "automatic" has neither
repeat   the program that made the published placement, run again on the photographs used here: how far two runs of the
         same method are apart
engine   the recognition engine on all mosaics and on the published one, on one grid

Placements are also compared with a 3-D solution of the same photographs (cameras with tilt, lens and refraction over a
surface model). It is not independent: it started from the published placement and was held near it, so it favours that
one. It shows how far a flat placement is from one that knows tilt and relief.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rasterio

from posimap.photos import mosaic
from posimap.photos.adjust import Placement
from posimap.photos.blend import choose
from posimap.photos.camera import Camera, Lens
from posimap.photos.metadata import Photo

HERE = Path(__file__).parent


def key(name: str) -> str:
    """Files are the same photograph if the part before the suffix is."""
    return Path(name.replace("\\", "/")).stem.lower()


def stored(cfg) -> tuple[list[Photo], dict[str, Placement], set[str]]:
    """Photographs with their recorded metadata, their published placement, and those drawn in the published mosaics."""
    files = {key(f.name): f for f in Path(cfg["photos"]).glob("*.jpg")}
    photos = []
    for line in open(cfg["metadata"]):
        r = json.loads(line)
        if (f := files.get(key(r["file"]))) is None:
            continue
        h, w = cv2.imread(str(f)).shape[:2]
        focal = r["focal_mm"] / 17.82  # width of the sensor in mm
        t = datetime.fromisoformat(r["time"]).replace(tzinfo=timezone.utc)
        photos.append(Photo(f, w, h, r["lat"], r["lon"], r["rel_alt"], r["yaw"], r["pitch"], r["roll"], focal, t))
    by = {key(p.name): p for p in photos}
    placed = {}
    for line in open(cfg["placement"]):
        r = json.loads(line)
        how = {"matched": "points", "linked by the seabed": "seabed"}.get(r["how"], "position")
        placed[key(r["file"])] = Placement.from_corners(by[key(r["file"])], r["corners"], how=how)
    drawn = {
        key(f["properties"]["file"])
        for f in json.load(open(cfg["footprints"]))["features"]
        if f["properties"]["chosen"]
    }
    return photos, placed, drawn


def published(area) -> tuple[np.ndarray, tuple[float, float]]:
    """Pixels and north-west corner of a published mosaic."""
    with rasterio.open(area["mosaic"]) as src:
        return np.moveaxis(src.read((1, 2, 3)), 0, -1), (src.transform.c, src.transform.f)


def compare(a: np.ndarray, corner_a, b: np.ndarray, corner_b, res: float) -> dict:
    """Difference of two mosaics in grey levels, where both show a photograph. The grids differ by whole pixels."""
    dx, dy = round((corner_b[0] - corner_a[0]) / res), round((corner_a[1] - corner_b[1]) / res)
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(a.shape[1], dx + b.shape[1]), min(a.shape[0], dy + b.shape[0])
    p, q = a[y0:y1, x0:x1], b[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    seen = p.any(2) & (q.max(2) > 12)  # JPEG leaves a little noise in the empty part of the published files
    n = np.zeros(256, np.int64)
    for r in range(0, len(p), 1024):
        n += np.bincount(cv2.absdiff(p[r : r + 1024], q[r : r + 1024])[seen[r : r + 1024]].ravel(), minlength=256)
    share = np.cumsum(n) / n.sum()
    return dict(
        mean=round(float((n * np.arange(256)).sum() / n.sum()), 3),
        median=int(np.searchsorted(share, 0.5)),
        p99=int(np.searchsorted(share, 0.99)),
        above_10_percent=round(100 * float(1 - share[10]), 3),
        megapixels=round(float(seen.sum()) / 1e6, 1),
    )


def as_published(image: np.ndarray) -> np.ndarray:
    """The two JPEG compressions through which the published files went: tiles of 2,048 pixels, then the whole."""
    out = image.copy()
    for r in range(0, out.shape[0], 2048):
        for c in range(0, out.shape[1], 2048):
            ok, buffer = cv2.imencode(".jpg", out[r : r + 2048, c : c + 2048, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            out[r : r + 2048, c : c + 2048] = cv2.imdecode(buffer, cv2.IMREAD_COLOR)[..., ::-1]
    ok, buffer = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)[..., ::-1]


def read(path) -> tuple[np.ndarray, tuple[float, float]]:
    with rasterio.open(path) as src:
        return np.moveaxis(src.read((1, 2, 3)), 0, -1), (src.transform.c, src.transform.f)


def run_blend(cfg, work: Path) -> dict:
    _, placed, drawn = stored(cfg)
    out = {}
    for name, area in cfg["areas"].items():
        colours = {key(k): np.array(v[0])[::-1] for k, v in json.load(open(area["colours"]))["photos"].items()}
        names = [k for k in placed if k in drawn and k in colours]  # the colour files hold the drawn ones, by area
        these = [placed[k] for k in names]
        offsets = np.array([colours[k] for k in names])
        t0 = time.time()
        f = work / f"{name.replace(' ', '').lower()}_stored.tif"
        with mosaic._one_thread_each():
            grid, _ = mosaic.draw(these, f, cfg["crs"], 0.08, colour=offsets)
            seconds = time.time() - t0
            own, light = mosaic.even_out(these, [p.photo.width for p in these])
        image, corner = read(f)
        ref, ref_corner = published(area)
        out[name] = dict(
            photographs=len(these),
            size=[grid.width, grid.height],
            same_grid=bool(np.allclose(corner, ref_corner, atol=1e-6) and image.shape == ref.shape),
            seconds=round(seconds, 1),
            lossless=compare(image, corner, ref, ref_corner, 0.08),
            after_the_same_jpeg=compare(as_published(image), corner, ref, ref_corner, 0.08),
            own_colour_offsets=dict(
                largest_difference=float(np.abs(own - offsets).max().round(5)),
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in light.items()},
            ),
        )
        print(name, json.dumps(out[name]))
    return out


def distances(new: list[Placement], placed: dict[str, Placement]) -> dict:
    """How far placements are from the published ones: middle and corners in metres, turn in degrees, scale in %."""
    pairs = [(p, placed[key(p.photo.name)]) for p in new]
    shift = np.array([p.centre - q.centre for p, q in pairs])
    corner = np.array([np.hypot(*(p.corners - q.corners).T).mean() for p, q in pairs])
    turn = np.array([abs((p.heading - q.heading + 180) % 360 - 180) for p, q in pairs])
    scale = np.array([abs(p.size[0] / q.size[0] - 1) * 100 for p, q in pairs])

    def spread(v):
        return dict(median=round(float(np.median(v)), 3), p90=round(float(np.percentile(v, 90)), 3))

    middle = np.hypot(*shift.T)
    out = dict(photographs=len(new), middle_m=spread(middle), corners_m=spread(corner))
    out.update(turn_deg=spread(turn), scale_percent=spread(scale))
    out["common_shift_m"] = np.round(np.median(shift, 0), 2).tolist()
    out["middle_m_by_published_kind"] = {
        h: dict(photographs=int(k.sum()), **spread(middle[k]))
        for h in ("points", "seabed", "position")
        if (k := np.array([q.how == h for _, q in pairs])).any()
    }
    return out


def solid(cfg) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For every photograph 35 image points, their map positions in the 3-D solution, and which are seabed or beach."""
    with np.load(cfg["reference"]["surface"]) as q:
        z, west, north, res = q["z"], float(q["x0"]), float(q["y1"]), float(q["res"])

    def surface(P):
        c = np.clip((P[:, 0] - west) / res, 0, z.shape[1] - 1).astype(int)
        r = np.clip((north - P[:, 1]) / res, 0, z.shape[0] - 1).astype(int)
        return np.nan_to_num(z[r, c])

    uv = np.stack(np.meshgrid(np.linspace(0.05, 0.95, 7), np.linspace(0.08, 0.92, 5)), -1).reshape(-1, 2)
    out = {}
    for file in cfg["reference"]["cameras"]:
        q = json.load(open(file))
        w, h = int(q["frame_w"]), int(q["frame_h"])
        lens = Lens(q["focal"], w, h, q["k1"], q["k2"])
        for c in q["cameras"]:
            camera = Camera(lens, np.array([c["E"], c["N"], c["H"]]), np.array(c["R"]))
            level = np.zeros(len(uv))
            for _ in range(6):  # where the ray meets the surface
                P = camera.ground(uv * (w, h) - 0.5, level)
                level = (level + surface(P)) / 2
            out[key(c["file"])] = uv, P[:, :2], level < 2
    return out


def against_solid(placements: list[Placement], reference: dict) -> dict:
    """Distance of the flat placements from the 3-D solution: median over the water of each photograph, metres."""
    d = []
    for p in placements:
        uv, at, low = reference[key(p.photo.name)]
        if low.sum() >= 5:
            d.append(np.median(np.hypot(*(p.to_map(uv) - at).T)[low]))
    return dict(photographs=len(d), median=round(float(np.median(d)), 2), p90=round(float(np.percentile(d, 90)), 2))


def by_area(cfg, placements):
    return {name: [p for p in placements if p.photo.flight == a["flight"]] for name, a in cfg["areas"].items()}


def run_repeat(cfg, work: Path) -> dict:
    photos, placed, drawn = stored(cfg)
    mosaic.locate(photos, cfg["crs"])  # numbers the flights
    by, reference = {key(p.name): p for p in photos}, solid(cfg)
    again = [json.loads(line) for line in open(cfg["repeat"])]
    again = [Placement.from_corners(by[key(r["file"])], r["corners"]) for r in again]
    old, new = by_area(cfg, placed.values()), by_area(cfg, again)
    out = dict(
        all=distances(again, placed),
        published_to_solid=against_solid(list(placed.values()), reference),
        repeat_to_solid=against_solid(again, reference),
        areas={},
    )
    for name, area in cfg["areas"].items():
        f = work / "repeat.tif"
        with mosaic._one_thread_each():
            mosaic.draw([p for p in new[name] if key(p.photo.name) in drawn], f, cfg["crs"], 0.08)
        out["areas"][name] = dict(
            distance=distances(new[name], placed),
            published_to_solid=against_solid(old[name], reference),
            repeat_to_solid=against_solid(new[name], reference),
            published_choice=dict(difference=compare(*read(f), *published(area), 0.08)),
        )
        f.unlink()
    return out


def run_engine(cfg, work: Path) -> dict:
    """Share of the water with the same class on the published mosaic and on each of ours, 0.25 m grid."""
    from posimap import Engine
    from posimap.classes import CANOPY

    out = {}
    for name, area in cfg["areas"].items():
        a = Engine.open(area["mosaic"], src_crs=cfg["crs"])
        grid = a.scene.transform, *a.water.shape[::-1]
        ref = a.result()["cls"]
        out[name] = {}
        stem = name.replace(" ", "").lower()
        for what in ("stored", "given_own_choice", "automatic_own_choice"):
            f = work / f"{stem}_{what}.tif"
            if not f.exists():
                continue
            b = Engine.open(f, grid=grid)
            cls = b.result()["cls"]
            both = a.water & b.water
            canopy = (cls == CANOPY) & both, (ref == CANOPY) & both
            out[name][what] = dict(
                water_ha=round(float(both.sum()) / 16e4, 2),
                same_class_percent=round(100 * float((cls == ref)[both].mean()), 2),
                canopy_iou=round(float((canopy[0] & canopy[1]).sum() / (canopy[0] | canopy[1]).sum()), 3),
                canopy_ha=[round(float(c.sum()) / 16e4, 3) for c in canopy],
                water_in_one_only_percent=round(100 * float((a.water ^ b.water).sum() / (a.water | b.water).sum()), 2),
            )
            print(name, what, out[name][what], flush=True)
    return out


def run_chain(cfg, work: Path, run: str) -> dict:
    photos, placed, drawn = stored(cfg)
    level = None
    if run == "given":
        level = {a["flight"]: a["water_level"] for a in cfg["areas"].values()}
        for p in photos:
            p.focal = cfg["focal"]
    t0 = time.time()
    with mosaic._one_thread_each():
        placements, _, report = mosaic.solve(
            photos,
            crs=cfg["crs"],
            water_level=level,
            log=lambda s: print(f"[{time.time() - t0:6.1f} s] {s}", flush=True),
        )
    out = dict(seconds=round(time.time() - t0), report=report, all=distances(placements, placed), areas={})
    reference = solid(cfg)
    out["to_solid"] = against_solid(placements, reference)
    for name, these in by_area(cfg, placements).items():
        ref, ref_corner = published(cfg["areas"][name])
        out["areas"][name] = dict(distance=distances(these, placed), to_solid=against_solid(these, reference))
        own = [these[k] for k in choose(these)]
        same = [p for p in these if key(p.photo.name) in drawn]
        for what, chosen in (("own_choice", own), ("published_choice", same)):
            f = work / f"{name.replace(' ', '').lower()}_{run}_{what}.tif"
            with mosaic._one_thread_each():
                _, drawing = mosaic.draw(chosen, f, cfg["crs"], 0.08)
            image, corner = read(f)
            out["areas"][name][what] = dict(
                photographs=len(chosen),
                in_the_published_mosaic=sum(key(p.photo.name) in drawn for p in chosen),
                difference=compare(image, corner, ref, ref_corner, 0.08),
                **drawing,
            )
            if what == "published_choice":
                f.unlink()
        print(name, json.dumps(out["areas"][name]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("work", type=Path)
    ap.add_argument("part", choices=("blend", "chain", "repeat", "engine"))
    ap.add_argument("--run", choices=("given", "automatic"), default="given")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    results = HERE / "mosaic.json"
    r = json.loads(results.read_text()) if results.exists() else {}
    if a.part == "blend":
        r["blend"] = run_blend(cfg, a.work)
    elif a.part == "chain":
        r.setdefault("chain", {})[a.run] = run_chain(cfg, a.work, a.run)
    elif a.part == "repeat":
        r["repeat"] = run_repeat(cfg, a.work)
    else:
        r["engine"] = run_engine(cfg, a.work)
    results.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
