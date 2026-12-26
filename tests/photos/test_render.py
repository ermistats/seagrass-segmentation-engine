"""A mosaic drawn from tilted photographs of a made-up coast."""

import cv2
import numpy as np

from posimap.photos import render
from posimap.photos.camera import Camera, Lens
from posimap.raster import open_mosaic


def coast():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.normal(size=(1400, 1800, 3)).astype(np.float32), (0, 0), 7)
    return cv2.normalize(img, None, 70, 190, cv2.NORM_MINMAX).astype(np.uint8)  # 0.1 m, origin (0, 140)


def height(east, north):
    """A shore: land rises to the north, the seabed falls to the south."""
    return np.clip((np.asarray(north, float) - 90) * 0.12, -8, 5)


def shoot(world, camera):
    """The photograph that a camera would take, by following each pixel down to the ground."""
    w, h = camera.lens.width, camera.lens.height
    uv = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 2).astype(float)
    z = np.zeros(len(uv))
    for _ in range(12):
        P = camera.ground(uv, z)
        z = height(P[:, 0], P[:, 1])
    x, y = (P[:, 0] / 0.1 - 0.5).reshape(h, w), ((140 - P[:, 1]) / 0.1 - 0.5).reshape(h, w)
    return cv2.remap(world, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def test_mosaic_of_tilted_photographs(tmp_path):
    world, lens = coast(), Lens(640, 768, 432, -0.01, 0.02)
    poses = [((50, 70, 80), 0, -90), ((95, 72, 82), 80, -75), ((130, 65, 78), 200, -90), ((90, 45, 80), 300, -80)]
    cams = [Camera.from_angles(lens, *p) for p in poses]
    gains = np.array([1.0, 0.7, 1.3, 0.9])
    from posimap.photos.glare import to_linear, to_srgb

    photos = [to_srgb(to_linear(shoot(world, c)) * g) for c, g in zip(cams, gains)]
    f = render.even_exposure(photos, cams, height)
    ratio = f.mean(1) * gains
    assert ratio.max() / ratio.min() < 1.06  # exposures 0.7 to 1.3 become equal

    info = render.draw(lambda k: (photos[k], None), cams, tmp_path / "m.tif", "EPSG:32635", 0.2, height, factors=f)
    s = open_mosaic(tmp_path / "m.tif", res=0.2)
    assert info["photographs"] == 4 and s.crs.to_epsg() == 32635
    col, row = round(s.transform.c / 0.2), round((140 - s.transform.f) / 0.2)
    small = cv2.resize(world, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(float)
    r0, c0 = max(row, 0), max(col, 0)
    truth = small[r0 : row + s.shape[0], c0 : col + s.shape[1]]
    mine = s.rgb[r0 - row :, c0 - col :][: truth.shape[0], : truth.shape[1]].astype(float)
    ok = cv2.erode(s.valid.astype(np.uint8), np.ones((15, 15)))[r0 - row :, c0 - col :]
    ok = ok[: truth.shape[0], : truth.shape[1]] > 0
    assert ok.mean() > 0.3
    scale = np.median(truth[ok] / np.maximum(mine[ok], 1))
    assert np.abs(mine * scale - truth)[ok].mean() < 5 < np.abs(np.roll(mine, 6, 1) * scale - truth)[ok].mean()


def test_surface_follows_the_points_and_falls_back_far_away():
    rng = np.random.default_rng(1)
    E, N = rng.uniform(0, 100, 3000), rng.uniform(0, 100, 3000)
    P = np.c_[E, N, height(E, N) + rng.normal(0, 0.2, 3000)]
    P[:30, 2] = 40  # wrong points
    s = render.Surface(P)
    x, y = np.meshgrid(np.arange(10, 90, 5.0), np.arange(10, 90, 5.0))
    assert np.abs(s(x, y) - height(x, y)).mean() < 0.35
    assert np.isfinite(s(np.array([-500.0]), np.array([900.0]))).all()
