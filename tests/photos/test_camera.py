from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from posimap.photos import glare, rectify, shots, sun
from posimap.photos.camera import Camera, Lens, air_angle, angles, fresnel, rotation

LENS = Lens(1285, 1536, 864, -0.01, 0.03)


@pytest.mark.parametrize("pose", [(0, -90, 0), (123, -60, 0), (310, -51, 3), (200, -88, -2)])
def test_ground_and_pixel_invert_through_water(pose):
    c = Camera.from_angles(LENS, (500000, 4180000, 100), *pose)
    uv = np.random.default_rng(0).uniform([50, 50], [1480, 810], (200, 2))
    for z in (-8.0, 0.0, 5.0):
        P = c.ground(uv, z)
        back, view, front = c.project(P)
        assert np.abs(back - uv).max() < 1e-3 and front.all()
        assert np.degrees(view).max() < 80


def test_angles_invert_rotation():
    for pose in ((20, -60, 0), (310, -51, 3), (5, -89, -2)):
        assert np.allclose(angles(rotation(*pose)), pose, atol=1e-6)


def test_up_edge_points_where_the_camera_heads():
    c = Camera.from_angles(LENS, (0, 0, 100), 90)  # heading east
    top = c.ground(np.array([[767.5, 0.0]]))[0]
    assert top[0] > 30 and abs(top[1]) < 1e-6


def test_snell():
    a = air_angle(np.array([60.0]), 100.0, np.array([10.0]))[0]
    w = np.arcsin(np.sin(a) / 1.34)
    assert abs(100 * np.tan(a) + 10 * np.tan(w) - 60) < 1e-9
    assert abs(float(fresnel(0.0)) - ((1.34 - 1) / (1.34 + 1)) ** 2) < 1e-6


def test_lens_of_a_smaller_copy():
    half = LENS.scaled(768)
    a, b = Camera.from_angles(LENS, (0, 0, 90), 30, -70), Camera.from_angles(half, (0, 0, 90), 30, -70)
    P = np.array([[10.0, 40.0, -3.0]])
    u, v = a.project(P)[0][0], b.project(P)[0][0]
    assert np.allclose((u + 0.5) / 2 - 0.5, v, atol=1e-6)


def test_sun_position():
    # solstice noon: elevation = 90 - latitude + 23.44; equinox: rises in the east
    noon = max(
        (
            sun.position(datetime(2026, 6, 21, 10, tzinfo=timezone.utc) + timedelta(minutes=m), 37.75, 27.0)
            for m in range(60)
        ),
        key=lambda p: p[1],
    )
    assert abs(noon[1] - 75.69) < 0.05 and abs(noon[0] - 180) < 1
    day = [
        sun.position(datetime(2026, 3, 20, 3, tzinfo=timezone.utc) + timedelta(minutes=m), 0.0, 45.0)
        for m in range(120)
    ]
    assert abs(min(day, key=lambda p: abs(p[1]))[0] - 90) < 0.5
    with pytest.raises(ValueError):
        sun.position(datetime(2026, 1, 1), 0, 0)


def test_glitter_sits_at_the_mirror_point():
    c = Camera.from_angles(Lens(900, 1536, 1024), (0, 0, 100), 0)  # heading north, wide lens
    g = sun.glitter(c, (180.0, 60.0), wind=1)  # sun in the south, 30 degrees from the zenith
    row, col = np.unravel_index(g.argmax(), g.shape)
    P = c.ground(np.array([[col, row]], float))[0]
    assert abs(P[0]) < 4 and P[1] < 0  # towards the sun
    assert abs(np.degrees(np.arctan2(-P[1], 100)) - 30) < 4
    assert sun.glitter(c, (180.0, 25.0), wind=1).max() < 0.05 * g.max()  # low sun: the mirror point is outside


def seabed(h=500, w=700, seed=0):
    """Sand with beds under 1 m/px-free light; returns linear light without a surface."""
    rng = np.random.default_rng(seed)
    beds = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 12)
    bright = np.where(beds > 0.01, 1.0, 0.45) * np.linspace(1, 0.35, w)[None]  # deeper to the right
    return np.dstack([0.004 + 0 * bright, 0.02 + 0.16 * bright, 0.05 + 0.15 * bright]).astype(np.float32)


def surface(shape, seed, strength=0.012):
    rng = np.random.default_rng(seed)
    s = cv2.GaussianBlur(rng.normal(size=shape).astype(np.float32), (0, 0), 2.5)
    return strength * (1 + s / s.std() * 0.5)


def test_surface_light_is_removed_and_the_seabed_stays():
    below = seabed()
    beta = np.array([1.0, 1.6, 2.1], np.float32)
    a, b = (glare.to_srgb(below + surface(below.shape[:2], k)[..., None] * beta) for k in (1, 2))
    water = np.ones(a.shape[:2], bool)
    p, q = (glare.clean(x, 0.05, water=water, ripple=1.0) for x in (a, b))
    assert abs(p.slope[0] - 1.6) < 0.4 and abs(p.slope[1] - 2.1) < 0.5
    noise, detail = shots.surface_noise(a, b, 0.05, water)
    after, kept = shots.surface_noise(p.image, q.image, 0.05, water)
    assert after < 0.6 * noise and kept > 0.9 * detail


def test_sparkles_are_found_and_filled():
    img = glare.to_srgb(seabed())
    truth = img.copy()
    rng = np.random.default_rng(3)
    spots = np.c_[rng.integers(20, 480, 25), rng.integers(300, 680, 25)]
    for r, c in spots:
        cv2.circle(img, (int(c), int(r)), 2, (255, 255, 250), -1)
    out = glare.clean(img, 0.05, water=np.ones(img.shape[:2], bool), veil=False)
    assert all(out.sparkles[r, c] for r, c in spots)
    error = np.abs(out.image.astype(int) - truth)[out.sparkles]
    assert np.median(error) < 12 and out.weight[out.sparkles].max() < 0.1


def test_land_is_left_alone():
    img = glare.to_srgb(seabed())
    img[:120] = np.random.default_rng(0).integers(90, 200, (120, 700, 3))
    water = np.ones(img.shape[:2], bool)
    water[:120] = False
    out = glare.clean(img, 0.05, water=water)
    assert (out.image[:120] == img[:120]).all() and (out.weight[:120] == 1).all()


def test_shots_align_and_stack():
    below = seabed(600, 800)
    beta = np.array([1.0, 1.6, 2.1], np.float32)
    H = np.array([[np.cos(0.015), -np.sin(0.015), 9.0], [np.sin(0.015), np.cos(0.015), -7.0], [0, 0, 1]])
    moved = cv2.warpPerspective(below, np.linalg.inv(H), (800, 600), borderMode=cv2.BORDER_REFLECT)
    shown = [i + surface((600, 800), 10 + k, 0.006)[..., None] * beta for k, i in enumerate((below, moved, moved))]
    imgs = [glare.to_srgb(i) for i in shown]
    G, n, _ = shots.align(imgs[0], imgs[1], 0.05)
    assert G is not None, n
    corners = np.float32([[[100, 100], [700, 100], [700, 500], [100, 500]]])
    assert np.abs(cv2.perspectiveTransform(corners, G) - cv2.perspectiveTransform(corners, H)).max() < 1.0 and n >= 8
    s = shots.stack(imgs, 0.05)
    clean = glare.to_srgb(below + 0.006 * beta)
    inner = np.zeros(clean.shape[:2], bool)
    inner[60:-60, 60:-60] = True

    def error(x):
        return np.std((x.astype(float) - clean)[inner])

    assert len(s.used) == 3 and error(s.image) < 0.75 * error(imgs[0])


def test_first_guess_finds_a_large_turn():
    img = glare.to_srgb(seabed(600, 800))
    img = cv2.add(img, np.random.default_rng(1).integers(0, 40, img.shape, np.uint8) // 2)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    H = cv2.getRotationMatrix2D((400, 300), 140, 1.0)
    turned = cv2.warpAffine(img, H, (800, 600), borderMode=cv2.BORDER_REFLECT)
    G = shots.first_guess(img, turned, width=800)
    p = np.float32([[[300, 250], [500, 250], [450, 350]]])
    there = cv2.transform(p, H)
    assert np.abs(cv2.perspectiveTransform(there, G) - p).max() < 3


def test_straightened_photograph_shows_the_true_ground():
    rng = np.random.default_rng(5)
    res = 0.1
    world = cv2.GaussianBlur(rng.integers(0, 255, (1600, 1600, 3)).astype(np.uint8), (0, 0), 6)
    world = cv2.normalize(world, None, 0, 255, cv2.NORM_MINMAX)
    c = Camera.from_angles(LENS, (80, 80, 70), 40, -62)
    uv = np.stack(np.meshgrid(np.arange(1536), np.arange(864)), -1).reshape(-1, 2).astype(float)
    P = c.ground(uv, -6.0)
    x, y = (P[:, 0] / res - 0.5).reshape(864, 1536), ((160 - P[:, 1]) / res - 0.5).reshape(864, 1536)
    photo = cv2.remap(world, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
    s = rectify.straighten(photo, c, res, -6.0, max_view=50)
    col, row = int(round(s.transform.c / res)), int(round((160 - s.transform.f) / res))
    h, w = s.valid.shape
    r0, c0 = max(row, 0), max(col, 0)
    part = world[r0 : row + h, c0 : col + w]
    mine = s.image[r0 - row :, c0 - col :][: part.shape[0], : part.shape[1]]
    ok = (
        cv2.erode(s.valid.astype(np.uint8), np.ones((9, 9)))[r0 - row :, c0 - col :][: part.shape[0], : part.shape[1]]
        > 0
    )
    assert ok.sum() > 100_000
    assert (
        np.abs(mine.astype(float) - part)[ok].mean() < 4 < np.abs(np.roll(mine, 8, 1).astype(float) - part)[ok].mean()
    )
    assert s.view[s.valid].max() <= 50.5 and 0 < s.weight.max() <= 1
