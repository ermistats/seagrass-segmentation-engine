"""Mosaics from synthetic photographs, cut from a made-up seabed at known places, in known directions and light."""

import argparse
import json
import struct
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest
import rasterio
from PIL import Image
from PIL.TiffImagePlugin import IFDRational
from pyproj import Transformer

from posimap import Engine
from posimap.photos import adjust, blend, colour, match, metadata, mosaic
from posimap.photos.adjust import Placement
from posimap.photos.camera import Camera, Lens
from posimap.photos.metadata import Photo
from posimap.raster import open_mosaic

WEST, NORTH, CELL = 500_000.0, 4_180_000.0, 0.1  # the made-up seabed lies in UTM zone 34N
W, H, FOCAL, HEIGHT = 768, 432, 0.8, 60.0  # photographs 75 m wide on the water
TAKE_OFF = 20.0  # metres above the sea


def noise(rng, shape, sigma):
    a = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), sigma)
    return a / a.std()


def seabed(width=110, height=152, rocks=1.0, shapes=1.0, seed=0):
    """RGB seabed: sharp dark rocks in the western share ``rocks``, soft patches up to the share ``shapes``."""
    rng = np.random.default_rng(seed)
    size = int(height / CELL), int(width / CELL)
    x = np.linspace(0, 1, size[1], dtype=np.float32)[None]
    rock = (noise(rng, size, 6) > 1.0) * (x < rocks)
    soft = noise(rng, size, 14) * (x < shapes)
    light = 1 + 0.10 * soft - 0.45 * rock + 0.03 * noise(rng, size, 1.5) * rock
    return np.clip(light[..., None] * np.array([40, 110, 130], np.float32), 0, 255)


def true_placement(x, y, heading, name="a.jpg", pitch=-90.0, width=W) -> Placement:
    p = Photo(name, width, round(H * width / W), 0, 0, HEIGHT - TAKE_OFF, heading, pitch, focal=FOCAL)
    p.above_water = HEIGHT
    a, b = adjust.direction(heading)
    return Placement(p, (x, y), adjust.similarity([a, b, 0, 0]) @ p.level_matrix())


def shoot(world, p: Placement, rng=None, gain=(1, 1, 1), slope=(0, 0), ripples=0.0):
    """What the camera sees: the seabed under the placement, in the light of this photograph, under its own waves."""
    w, h = p.photo.width, p.photo.height
    pixel = np.array([[1 / w, 0, 0.5 / w], [0, 1 / h, 0.5 / h], [0, 0, 1]])
    cell = np.array(
        [[1 / CELL, 0, (p.origin[0] - WEST) / CELL - 0.5], [0, -1 / CELL, (NORTH - p.origin[1]) / CELL - 0.5]]
    )
    M = np.vstack([cell, [0, 0, 1]]) @ p.matrix @ pixel
    a = cv2.warpPerspective(world, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    u, v = np.linspace(-1, 1, w)[None, :, None], np.linspace(-1, 1, h)[:, None, None]
    a = a * np.array(gain) * np.exp(slope[0] * u + slope[1] * v)
    if ripples:
        a = a + ripples * noise(rng, (h, w), 1.2)[..., None]
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def save_with_tags(path, image, lat, lon, altitude, yaw, when, pitch=-90.0):
    """JPEG with the EXIF and XMP tags of a drone."""

    def dms(q):
        q = abs(q)
        return IFDRational(int(q)), IFDRational(int(q % 1 * 60)), IFDRational(round(q * 60 % 1 * 60 * 1e6), 10**6)

    ex = Image.Exif()
    sub, gps = ex.get_ifd(0x8769), ex.get_ifd(0x8825)
    sub[0x9003], sub[0x9011] = when.strftime("%Y:%m:%d %H:%M:%S"), "+02:00"
    sub[0xA405] = 28  # 35 mm equivalent
    gps[1], gps[2], gps[3], gps[4] = "NS"[lat < 0], dms(lat), "EW"[lon < 0], dms(lon)
    Image.fromarray(image).save(path, quality=95, exif=ex)
    tags = f'drone-dji:RelativeAltitude="{altitude:+.2f}" drone-dji:GimbalYawDegree="{yaw:+.2f}" '
    tags += f'drone-dji:GimbalPitchDegree="{pitch:+.2f}" drone-dji:GimbalRollDegree="+0.00"'
    xmp = b"http://ns.adobe.com/xap/1.0/\0" + f"<x:xmpmeta><rdf:Description {tags}/></x:xmpmeta>".encode()
    raw = path.read_bytes()
    path.write_bytes(raw[:2] + b"\xff\xe1" + struct.pack(">H", len(xmp) + 2) + xmp + raw[2:])


def fly(folder, world, columns, rows, *, step=(20, 36), compass=40.0, gnss=1.0, ripples=0.0, seed=1):
    """Photographs with tags, taken in lines to the east and back west; returns their true placements by name."""
    rng = np.random.default_rng(seed)
    to_ll = Transformer.from_crs("EPSG:32634", "EPSG:4326", always_xy=True)
    truth, t = {}, datetime(2030, 1, 1, 10, 0, tzinfo=timezone.utc)
    for r in range(rows):
        for c in range(columns):
            heading = (90 if r % 2 == 0 else 270) + rng.normal(0, 2)
            x, y = WEST + 25 + step[0] * c + rng.normal(0, 1), NORTH - 40 - step[1] * r + rng.normal(0, 1)
            name = f"p{r}{c}.jpg"
            p = truth[name] = true_placement(x, y, heading, name)
            light = np.exp(rng.normal(0, 0.12) + rng.normal(0, 0.03, 3))
            image = shoot(world, p, rng, light, rng.normal(0, 0.05, 2), ripples)
            lon, lat = to_ll.transform(x + rng.normal(0, gnss), y + rng.normal(0, gnss))
            when = (t + timedelta(hours=2)).replace(tzinfo=None)
            yaw = heading - compass + rng.normal(0, 0.5)
            save_with_tags(folder / name, image, lat, lon, HEIGHT - TAKE_OFF, (yaw + 180) % 360 - 180, when)
            t += timedelta(seconds=8)
    return truth


def misplaced(placements, truth):
    """Distance of every photograph from its true place, after the shift that all have in common, and that shift."""
    d = np.array([p.centre - truth[p.photo.name].centre for p in placements])
    common = np.median(d, 0)
    return np.hypot(*(d - common).T), np.hypot(*common)


# ---------------------------------------------------------------------------------------------- the chain


@pytest.fixture(scope="module")
def survey(tmp_path_factory):
    folder = tmp_path_factory.mktemp("survey")
    world = seabed()
    truth = fly(folder, world, 4, 3)
    result = mosaic.make_mosaic(folder, folder / "out" / "mosaic.tif", res=0.1)
    return world, truth, result, folder


def test_photographs_find_their_place(survey):
    _, truth, r, _ = survey
    assert r.report["photographs"] == dict(read=12, placed=12, drawn=12, not_used={})
    off, common = misplaced(r.placements, truth)
    assert np.median(off) < 0.25 and off.max() < 0.5  # the recorded positions are off by 1.2 m in the median
    assert common < 1.0  # as good as the mean of twelve recorded positions
    turned = [abs((p.heading - truth[p.photo.name].heading + 180) % 360 - 180) for p in r.placements]
    assert max(turned) < 0.5
    flight = r.report["network"]["flights"][0]
    assert abs(flight["correction_deg"] - 40) < 1


def test_height_above_the_water_is_worked_out(survey):
    _, _, r, _ = survey
    w = r.report["water"][1]
    assert "pairs" in w["source"] and abs(w["altitude_m"] + TAKE_OFF) < 2.5


def test_mosaic_shows_the_seabed_where_it_is(survey):
    world, truth, r, _ = survey
    with rasterio.open(r.path) as src:
        assert src.count == 4 and src.crs.to_epsg() == 32634 and src.res == (0.1, 0.1)
        a, t = np.moveaxis(src.read(), 0, -1), src.transform
    dx, dy = round((t.c - WEST) / CELL), round((NORTH - t.f) / CELL)
    seen = np.zeros(world.shape[:2], bool)
    part = np.zeros(world.shape, np.float32)
    y0, x0 = max(0, dy), max(0, dx)
    b = a[y0 - dy : world.shape[0] - dy, x0 - dx : world.shape[1] - dx]
    part[y0 : y0 + b.shape[0], x0 : x0 + b.shape[1]] = b[..., :3]
    seen[y0 : y0 + b.shape[0], x0 : x0 + b.shape[1]] = b[..., 3] > 0
    assert seen.mean() > 0.5
    c = np.corrcoef(cv2.blur(part[..., 1], (15, 15))[seen], cv2.blur(world[..., 1], (15, 15))[seen])[0, 1]
    assert c > 0.9


def test_engine_opens_the_mosaic(survey):
    _, _, r, _ = survey
    e = Engine.open(r.path, model="trees")
    assert e.scene.res == 0.25 and e.water.sum() * 0.0625 > 5000


def test_report_is_complete(survey):
    _, _, r, folder = survey
    q = json.loads(r.report_path.read_text())
    assert r.report_path == folder / "out" / "mosaic.json"
    assert len(q["each"]) == 12 and {"placed_by", "error_m", "corners", "drawn"} <= set(q["each"][0])
    assert abs(sum(q["cover"]["seen_by"].values()) - 1) < 1e-9
    assert q["colour"]["mismatch_after"] < 0.5 * q["colour"]["mismatch_before"]


def test_area_without_features_is_tied_by_the_shapes_of_the_seabed(tmp_path):
    """Rocks in the west, then soft patches under waves that hold no point feature, then bare sand."""
    world = seabed(250, 116, rocks=0.3, shapes=0.7, seed=3)
    truth = fly(tmp_path, world, 11, 2, compass=-75, gnss=1.5, ripples=7.0, seed=4)
    photos = metadata.read_folder(tmp_path)
    placements, _, report = mosaic.solve(photos, water_level=-TAKE_OFF)
    off, _ = misplaced(placements, truth)
    how = np.array([p.how for p in placements])
    x = np.array([truth[p.photo.name].centre[0] - WEST for p in placements])
    assert (how[x < 50] == "points").all()
    soft = (x > 100) & (x < 150)
    assert (how[soft] == "seabed").all()
    assert np.median(off[soft]) < 0.6  # recorded positions are off by 1.8 m in the median
    assert (how[x > 215] == "position").all() and off.max() < 6
    assert report["network"]["placed_by"]["position"] >= 2


# ---------------------------------------------------------------------------------------------- parts


def test_level_matrix_is_the_geometry_of_the_camera():
    p = true_placement(0, 0, 0, pitch=-83.0).photo
    uv = np.array([[0, 0], [1, 0], [0.3, 0.9], [0.5, 0.5]])
    camera = Camera.from_angles(Lens(FOCAL * W, W, H), (0, 0, HEIGHT), 0, -83.0)
    assert np.allclose(match.project(p.level_matrix(), uv), camera.ground(uv * (W, H) - 0.5)[:, :2], atol=1e-6)


def test_network_recovers_similarities():
    rng = np.random.default_rng(0)
    X = np.c_[adjust.direction([10, 100, 185]) * np.array([[1.02], [0.97], [1.0]]), [[0, 0], [40, 5], [70, -8]]]
    ties = []
    for i, j in ((0, 1), (1, 2)):
        at = rng.uniform(-20, 80, (30, 2))
        p, q = (match.project(np.linalg.inv(adjust.similarity(X[k])), at) for k in (i, j))
        ties.append(adjust.Tie(i, j, p, q, np.full(30, 0.01)))
    net = adjust.Network(X[:, 2:], adjust.direction([10, 100, 185]))
    Y = net.solve(ties, sigma_scale=1.0, sigma_turn=1.0)
    assert np.allclose(X, Y, atol=0.03)
    assert max(adjust.errors(Y, t).max() for t in ties) < 0.01


def test_corners_round_trip():
    p = true_placement(WEST, NORTH, 33.0, pitch=-84.0)
    q = Placement.from_corners(p.photo, p.corners)
    uv = [(0.2, 0.7), (0.9, 0.1)]
    assert np.allclose(p.to_map(uv), q.to_map(uv), atol=1e-6)
    assert abs(q.heading - 33) < 1e-6 and abs(q.scale - 1) < 1e-6


def test_colours_are_evened_out():
    world, rng = seabed(140, 120, rocks=0, seed=5), np.random.default_rng(6)
    at = (50, 50), (80, 55), (65, 70)
    placements = [true_placement(WEST + x, NORTH - y, 90 * k) for k, (x, y) in enumerate(at)]
    light = rng.normal(0, 0.10, (3, 1)) + rng.normal(0, 0.04, (3, 3))
    slopes = rng.normal(0, 0.06, (3, 2))
    images = [shoot(world, p, gain=np.exp(g), slope=s) for p, g, s in zip(placements, light, slopes)]
    offsets, report = colour.fit_colours(placements, [colour.thumbnail(i) for i in images])
    assert report["mismatch_before"] > 0.3 and report["mismatch_after"] < 0.1 * report["mismatch_before"]
    found, true = offsets[:, :, 0] - offsets[:, :, 0].mean(0), light - light.mean(0)
    # the pull towards equal exposure leaves up to a third of a large difference to the slopes
    assert (np.sign(found) == np.sign(true)).all() and np.abs(found - true).max() < 0.1 < np.abs(true).max() / 3
    patch = [colour.apply_colours(i, o) for i, o in zip(images, offsets)]
    grid = Placement.to_map(placements[0], [(0.5, 0.5)])  # one place, seen by the first and by the third photograph
    third = match.project(np.linalg.inv(placements[2].matrix), grid - placements[2].origin)[0]

    def around(image, u, v):
        r, c = int(v * H), int(u * W)
        return image[r - 20 : r + 20, c - 20 : c + 20].mean((0, 1))

    before = np.abs(around(images[0], 0.5, 0.5) - around(images[2], *third)).max()
    after = np.abs(around(patch[0], 0.5, 0.5) - around(patch[2], *third)).max()
    assert after < 0.25 * before


def draw(tmp_path, placements, images, weights=None, res=0.25):
    f = tmp_path / "m.tif"
    weights = weights or [None] * len(images)
    grid, cover = blend.blend(placements, lambda k: (images[k], weights[k]), f, "EPSG:32634", res)
    with rasterio.open(f) as src:
        return np.moveaxis(src.read(), 0, -1), grid, cover


def test_seams_are_gradual_and_photographs_stay_whole(tmp_path):
    placements = [true_placement(WEST + x, NORTH, 0) for x in (0, 40)]
    images = [np.full((H, W, 3), v, np.uint8) for v in (100, 140)]
    a, grid, cover = draw(tmp_path, placements, images)
    line = a[a.shape[0] // 2, :, 0].astype(int)
    at = (np.arange(grid.width) + 0.5) * grid.res + grid.west - WEST
    assert (line[at < 10] == 100).all() and (line[at > 30] == 140).all()
    assert abs(np.interp(120, line[(at > 10) & (at < 30)], at[(at > 10) & (at < 30)]) - 20) < 0.3
    assert 0 <= np.diff(line).min() and np.diff(line).max() <= 3  # at 0.25 m
    assert cover["seen_by"]["two"] == pytest.approx(35 / 115, abs=0.01)


def test_glare_gives_way_to_another_photograph(tmp_path):
    placements = [true_placement(WEST + x, NORTH, 0) for x in (0, 30)]
    images = [np.full((H, W, 3), v, np.uint8) for v in (250, 90)]
    clear = np.ones((H // 4, W // 4), np.float32)
    clear[:, W // 8 :] = 0  # the eastern half of the first photograph
    a, grid, _ = draw(tmp_path, placements, images, [clear, None])
    line = a[a.shape[0] // 2, :, 0]
    at = (np.arange(grid.width) + 0.5) * grid.res + grid.west - WEST
    assert (line[(at > 6) & (at < 30)] <= 92).all()  # nearer to the first photograph, shown by the second
    assert (line[at < -10] == 250).all()  # seen by the first alone


def test_output_geometry(tmp_path):
    p = true_placement(WEST + 10.03, NORTH - 5.01, 0)
    image = np.full((H, W, 3), 60, np.uint8)
    image[:, : W // 2] = 180
    a, grid, cover = draw(tmp_path, [p], [image], res=0.25)
    assert grid.west % 0.25 == 0 and grid.north % 0.25 == 0
    assert (grid.width, grid.height) == (301, 170)
    edge = np.flatnonzero(np.diff(a[80, :, 0].astype(int)) < -40)[0] + 1  # border of the two halves
    assert abs(grid.west + edge * 0.25 - p.origin[0]) < 0.25
    s = open_mosaic(tmp_path / "m.tif")
    assert s.valid[20:-20, 20:-20].all() and cover["area_ha"] == pytest.approx(75 * 42.19 / 1e4, rel=0.02)


def test_best_shot_of_a_place_is_drawn():
    placements = [true_placement(WEST + x, NORTH, 0) for x in (0, 3, 30)]
    for p, s, g in zip(placements, (50, 90, 10), (0, 0.6, 0)):
        p.photo.sharpness, p.photo.glare = s, g
    assert blend.choose(placements) == [0, 2]  # the second is sharper, but half burnt out
    assert blend.choose(placements, same_place=0) == [0, 1, 2]


def test_sky_is_removed_over_deep_water_only():
    rng = np.random.default_rng(0)
    pattern = 6 * noise(rng, (H, W), 2)
    deep = np.clip(np.array([15, 60, 90]) + pattern[..., None] * np.array([1, 0.7, 0.5]), 0, 255).astype(np.uint8)
    out = colour.remove_sky(deep, 75.0)
    assert out[60:-60, 60:-60, 1].std() < 0.35 * deep[60:-60, 60:-60, 1].std()
    shallow = np.clip(seabed(80, 45), 0, 255).astype(np.uint8)
    assert np.abs(colour.remove_sky(shallow, 80.0).astype(int) - shallow).mean() < 0.5


def test_clean_hook_and_weights_reach_the_mosaic(tmp_path):
    p = true_placement(WEST, NORTH, 0, tmp_path / "a.png")
    Image.fromarray(np.full((H, W, 3), 80, np.uint8)).save(tmp_path / "a.png")
    asked = []

    def clean(image, photo):
        asked.append(photo)
        return image + 40, np.zeros(image.shape[:2], np.float32)

    mosaic.draw([p], tmp_path / "m.tif", "EPSG:32634", 0.25, colour=False, clean=clean)
    with rasterio.open(tmp_path / "m.tif") as src:
        assert src.read(1)[80, 150] == 120  # full glare, but nothing better: the place is not left empty
    assert asked == [p.photo]


# ---------------------------------------------------------------------------------------------- tags and command line


def test_tags_are_read(tmp_path):
    when = datetime(2030, 6, 1, 12, 30, 5)
    save_with_tags(tmp_path / "a.jpg", np.full((90, 160, 3), 99, np.uint8), -38.25, 21.5, 41.5, -100.0, when, -84.0)
    p = metadata.read_photo(tmp_path / "a.jpg")
    assert (p.width, p.height, p.altitude, p.yaw, p.pitch) == (160, 90, 41.5, 260.0, -84.0)
    assert abs(p.lat + 38.25) < 1e-7 and abs(p.lon - 21.5) < 1e-7
    assert p.time == datetime(2030, 6, 1, 10, 30, 5, tzinfo=timezone.utc)
    assert abs(p.focal - 28 / 43.2666 * 1.25) < 1e-6  # a 16:9 image is a crop of a 4:3 sensor


def test_large_photographs_are_read_at_the_size_that_is_needed(tmp_path):
    ramp = np.tile(np.linspace(0, 250, 1600).astype(np.uint8)[None, :, None], (900, 1, 3))
    Image.fromarray(ramp).save(tmp_path / "a.jpg", quality=95)
    p = Photo(tmp_path / "a.jpg", 1600, 900, 0, 0, 0, 0)
    for width in (190, 200, 700, 1600, 5000):
        a = mosaic.load(p, width)
        w = min(width, 1600)
        assert a.shape == (round(900 * w / 1600), w, 3)
        assert abs(a[:, a.shape[1] // 4].mean() - 62.5) < 2
    with pytest.raises(OSError, match="cannot be read"):
        mosaic.load(Photo(tmp_path / "none.jpg", 1600, 900, 0, 0, 0, 0))


def test_table_replaces_tags(tmp_path):
    save_with_tags(
        tmp_path / "a.jpg", np.full((90, 160, 3), 99, np.uint8), 38.0, 21.5, 41.5, 10.0, datetime(2030, 6, 1)
    )
    photos = metadata.read_folder(tmp_path)
    metadata.write_table(photos, tmp_path / "tags.csv")
    (tmp_path / "small").mkdir()
    Image.new("RGB", (80, 45)).save(tmp_path / "small" / "a.jpg")
    with pytest.raises(ValueError, match="pass a table"):
        metadata.read_folder(tmp_path / "small")
    p = metadata.read_folder(tmp_path / "small", tmp_path / "tags.csv")[0]
    q = photos[0]
    assert (p.width, p.height) == (80, 45)
    assert (p.lat, p.lon, p.altitude, p.yaw, p.focal, p.time) == (q.lat, q.lon, q.altitude, q.yaw, q.focal, q.time)


def test_unusable_photographs_are_left_out_with_a_reason():
    photos = [true_placement(0, 0, 0, pitch=q).photo for q in (-90.0, -60.0)]
    for p in photos:
        p.lat, p.lon = 38.0, 21.0
    crs = mosaic.locate(photos)
    assert crs.to_epsg() == 32634
    assert [p.reject for p in photos] == ["", "camera tilted"]
    with pytest.raises(ValueError, match="projected"):
        mosaic.locate(photos, "EPSG:4326")


def test_pause_starts_a_new_flight():
    photos = [true_placement(0, 0, 0).photo for _ in range(4)]
    for p, s in zip(photos, (0, 100, 400, 450)):
        p.time = datetime(2030, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=s)
    metadata.number_flights(photos)
    assert [p.flight for p in photos] == [1, 1, 2, 2]


def test_command_line(tmp_path, capsys):
    folder = tmp_path / "photos"
    folder.mkdir()
    fly(folder, seabed(70, 80, seed=7), 2, 1, seed=8)
    parser = argparse.ArgumentParser()
    mosaic.register(parser.add_subparsers())
    a = parser.parse_args(
        ["mosaic", str(folder), "-o", str(tmp_path / "m.tif"), "--res", "0.25", "--water-level", "-20"]
    )
    assert a.run(a) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["photographs"]["drawn"] == 2 and r["water"]["1"]["source"] == "given"
    assert open_mosaic(tmp_path / "m.tif").valid.any()
