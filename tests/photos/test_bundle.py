"""The solver on a made-up flight with known answers."""

import numpy as np

from posimap.photos.bundle import Priors, heading_offset, solve, triangulate, turned
from posimap.photos.camera import Camera, Lens, angles


def flight(rng, noise=0.3, outliers=0.05):
    lens = Lens(1285, 1536, 864, -0.01, 0.03)
    truth = []
    for k in range(12):
        c = (500000 + 45 * (k % 4), 4180000 + 40 * (k // 4), 100 + rng.normal(0, 1))
        truth.append(
            Camera.from_angles(lens, c, rng.uniform(0, 360), -90 + (12 if k % 3 == 0 else 0), rng.normal(0, 1))
        )
    P = np.c_[rng.uniform(499960, 500180, 1500), rng.uniform(4179960, 4180120, 1500), rng.uniform(-9, 0, 1500)]
    P[:150, 2] = rng.uniform(0, 12, 150)  # some land
    cam, pt, uv = [], [], []
    for k, c in enumerate(truth):
        q, _, front = c.project(P)
        see = front & (q[:, 0] > 0) & (q[:, 0] < 1535) & (q[:, 1] > 0) & (q[:, 1] < 863)
        cam.append(np.full(see.sum(), k))
        pt.append(np.flatnonzero(see))
        uv.append(q[see] + rng.normal(0, noise, (see.sum(), 2)))
    cam, pt, uv = np.concatenate(cam), np.concatenate(pt), np.concatenate(uv)
    bad = rng.random(len(cam)) < outliers
    uv[bad] += rng.normal(0, 40, (bad.sum(), 2))
    return truth, P, cam, pt, uv, bad


def test_recovers_cameras_lens_and_depth():
    rng = np.random.default_rng(1)
    truth, P, cam, pt, uv, bad = flight(rng)
    start = []
    for c in truth:  # what GPS and gimbal would say
        y, p, r = angles(c.R)
        turn = rng.normal(0, 1, 3) * [2, 0.4, 0.4]
        lens = Lens(1285 * 1.008, 1536, 864)
        start.append(
            Camera.from_angles(
                lens, c.centre + rng.normal(0, 1, 3) * [1.5, 1.5, 0.4], y + turn[0], p + turn[1], r + turn[2]
            )
        )
    s = solve(start, triangulate(start, cam, pt, uv, len(P)), cam, pt, uv, priors=Priors(level=6))
    assert np.median(s.residual[~bad]) < 0.45
    good = np.bincount(pt[~bad], minlength=len(P))[pt] >= 3  # with two views a bad partner takes the good one along
    assert s.used[~bad & good].mean() > 0.97 and s.used[bad & good].mean() < 0.15
    move = np.array([a.centre - b.centre for a, b in zip(s.cameras, truth)])
    before = np.array([a.centre - b.centre for a, b in zip(start, truth)])
    move, before = move - move.mean(0), before - before.mean(0)  # a common shift cannot be seen
    assert np.hypot(*move[:, :2].T).max() < 0.35 < np.hypot(*before[:, :2].T).max()
    assert abs(s.lens.focal / 1285 - 1) < 0.006
    many = np.bincount(pt[s.used], minlength=len(P)) >= 4
    dz = s.points[many, 2] - P[many, 2]
    assert np.median(np.abs(dz - np.median(dz))) < 0.4


def test_common_heading_error_is_found():
    rng = np.random.default_rng(2)
    truth, P, cam, pt, uv, _ = flight(rng)
    wrong = [turned(c, -37.0) for c in truth]
    assert abs(angles(wrong[1].R)[0] - (angles(truth[1].R)[0] - 37) % 360) < 1e-6
    assert abs(heading_offset(wrong, cam, pt, uv) - 37) < 1.0
