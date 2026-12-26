"""What two photographs share: points on land and rock, patches of seabed under open water.

Point features need corners. Rocks, walls and trees have them, a meadow or a sand flat under moving water has none.
There the *shapes* of the seabed are compared instead: both photographs are drawn on the map where they are believed to
lie, and pieces of one are searched for in the other.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon

#: Photographs are compared at this width; more pixels show more waves, not more seabed.
FEATURE_WIDTH = 1536
MAX_FEATURES = 3000
#: A match must be this much closer than the second best (Lowe).
RATIO = 0.75
MIN_INLIERS = 20
#: The matched points of a pair must span this share of the image: a cluster in one spot says little about direction.
MIN_SPREAD = 0.02

#: Width of the copy from which the shapes of the seabed are taken, pixels.
BAND_WIDTH = 768
#: Pixel of the seabed comparison and size of the shapes that are compared, metres. Waves and glitter are smaller,
#: vignetting and the reflection of the sky are larger.
CELL = 0.25
SHAPES = (1.0, 4.0)
PIECE = 12.0
#: Share of a piece that must be water without glare.
MIN_USABLE = 0.7
#: The best position must correlate this much better than the best one outside its own peak.
MIN_GAP = 0.05
#: Pieces whose gradients all point the same way are wave crests, not seabed (coherence of the structure tensor).
MAX_COHERENCE = 0.6
MAX_PIECES = 80


def project(M: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points (N, 2) through a matrix (3, 3)."""
    q = np.c_[np.asarray(points, float), np.ones(len(points))] @ M.T
    return q[:, :2] / q[:, 2:]


def candidate_pairs(xy: np.ndarray, width: np.ndarray, reach: float = 0.9) -> list[tuple[int, int]]:
    """Photographs that may overlap: closer to each other than ``reach`` times the wider of the two."""
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    i, j = np.nonzero(np.triu(d < reach * np.maximum(width[:, None], width[None]), 1))
    return list(zip(i.tolist(), j.tolist()))


# ---------------------------------------------------------------------------------------------- point features


@dataclass
class Features:
    pixels: np.ndarray  # (N, 2), centre of the first pixel at 0
    descriptors: np.ndarray  # (N, 128); SIFT rounds to whole numbers up to 255, so bytes hold them exactly
    size: tuple[int, int]  # width and height of the image they were found in

    def uv(self, index) -> np.ndarray:
        """Image coordinates from 0 to 1."""
        return (self.pixels[index].astype(float) + 0.5) / self.size


def find_features(image: np.ndarray) -> Features:
    """SIFT points of an RGB image, after its local contrast is evened out."""
    h, w = image.shape[:2]
    if w > FEATURE_WIDTH:
        image = cv2.resize(image, (FEATURE_WIDTH, round(h * FEATURE_WIDTH / w)), interpolation=cv2.INTER_AREA)
    grey = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    points, d = cv2.SIFT_create(nfeatures=MAX_FEATURES).detectAndCompute(grey, None)
    d = np.zeros((0, 128), np.uint8) if d is None else d.astype(np.uint8)
    return Features(np.array([p.pt for p in points], np.float32).reshape(-1, 2), d, grey.shape[::-1])


def match_features(a: Features, b: Features) -> tuple[np.ndarray, np.ndarray] | None:
    """Image coordinates of the points that two photographs share, or None.

    Kept are matches that agree on one shift, turn and scale between the images (RANSAC, 3 pixels). The land and the
    seabed are not flat, so this is a test of plausibility, not the geometry that is used later.
    """
    if min(len(a.pixels), len(b.pixels)) < 30:
        return None
    da, db = a.descriptors.astype(np.float32), b.descriptors.astype(np.float32)
    found = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m[0] for m in found if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < MIN_INLIERS + 5:
        return None
    i, j = np.array([(m.queryIdx, m.trainIdx) for m in good]).T
    M, inlier = cv2.estimateAffinePartial2D(
        a.pixels[i], b.pixels[j], method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=4000, confidence=0.995
    )
    if M is None:
        return None
    i, j = i[inlier.ravel() > 0], j[inlier.ravel() > 0]
    if len(i) < MIN_INLIERS or not 0.75 < np.hypot(M[0, 0], M[1, 0]) < 1.33:
        return None
    if cv2.contourArea(cv2.convexHull(a.pixels[i])) < MIN_SPREAD * a.size[0] * a.size[1]:
        return None
    return a.uv(i), b.uv(j)


def match_all(features: list[Features], pairs: list[tuple[int, int]], workers: int = 4) -> dict:
    """Matches of all pairs that have any: {(i, j): (uv in i, uv in j)}."""
    with ThreadPoolExecutor(workers) as pool:
        found = pool.map(lambda p: match_features(features[p[0]], features[p[1]]), pairs)
        return {p: m for p, m in zip(pairs, found) if m is not None}


# ---------------------------------------------------------------------------------------------- shapes of the seabed


@dataclass
class Band:
    """One grey band in which the seabed shows best, and where it can be used."""

    grey: np.ndarray  # float16: half grey levels are exact and a survey of hundreds of photographs fits into memory
    usable: np.ndarray


def looks_like_water(image: np.ndarray) -> np.ndarray:
    """Blue to turquoise pixels (hue 150 to 270 degrees) that are clearly more blue than red."""
    hue = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 0]
    return (hue >= 75) & (hue <= 135) & (image[..., 2].astype(int) > image[..., 0].astype(int) + 10)


def seabed_band(image: np.ndarray) -> Band:
    """Mean of green and blue, which reach the seabed, with land left out and sun glitter painted over."""
    h, w = image.shape[:2]
    image = cv2.resize(image, (BAND_WIDTH, round(h * BAND_WIDTH / w)), interpolation=cv2.INTER_AREA)
    g = 0.5 * image[..., 1].astype(np.float32) + 0.5 * image[..., 2].astype(np.float32)
    water = cv2.morphologyEx(looks_like_water(image).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    if water.sum() > 1000:  # the brightest 1 % of the water and its surroundings
        glitter = cv2.dilate((g > np.percentile(g[water], 99)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        g = np.where(glitter, cv2.medianBlur(g.astype(np.uint8), 15).astype(np.float32), g)
    return Band(g.astype(np.float16), water)


def _shapes(band: Band, to_map: np.ndarray, west: float, north: float, size: tuple[int, int]):
    """The seabed of a photograph on the map grid, band-passed to the sizes in ``SHAPES``, and its mask."""
    h, w = band.usable.shape
    pixel = np.array([[1 / w, 0, 0.5 / w], [0, 1 / h, 0.5 / h], [0, 0, 1]])
    grid = np.array([[1 / CELL, 0, -west / CELL], [0, -1 / CELL, north / CELL], [0, 0, 1]])
    M = grid @ to_map @ pixel
    own = np.hypot(*(project(to_map, [(1, 0)]) - project(to_map, [(0, 0)]))[0]) / w
    grey = band.grey.astype(np.float32)
    if CELL / own > 1.3:  # shrinking: remove first what the grid cannot hold
        grey = cv2.GaussianBlur(grey, (0, 0), 0.45 * CELL / own)
    grey = cv2.warpPerspective(grey, M, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(band.usable.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(np.float32)

    def blur(sigma):
        s = sigma / CELL
        return cv2.GaussianBlur(grey * mask, (0, 0), s) / np.maximum(cv2.GaussianBlur(mask, (0, 0), s), 1e-3)

    return (blur(SHAPES[0]) - blur(SHAPES[1])) * mask, mask


def _peak(score: np.ndarray) -> tuple[float, float, float, float]:
    """Best position (sub-pixel, by a parabola), its score, and its lead over the best one outside its own peak."""
    _, best, _, (x, y) = cv2.minMaxLoc(score)

    def vertex(before, here, after):
        bend = before - 2 * here + after
        return 0.5 * (before - after) / bend if bend < 0 else 0.0

    dx = vertex(*score[y, x - 1 : x + 2]) if 0 < x < score.shape[1] - 1 else 0.0
    dy = vertex(*score[y - 1 : y + 2, x]) if 0 < y < score.shape[0] - 1 else 0.0
    rest = score.copy()
    cv2.circle(rest, (x, y), max(4, int(2.5 * SHAPES[0] / CELL)), -1.0, -1)
    return x + dx, y + dy, best, best - float(rest.max())


def match_seabed(
    a: Band,
    to_map_a: np.ndarray,
    b: Band,
    to_map_b: np.ndarray,
    *,
    search: float = 6.0,
    min_score: float = 0.6,
    tolerance: float = 1.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Seabed that two photographs share, as map positions in each: (P in a, Q in b), both (N, 2), or None.

    The matrices place the image coordinates (0 to 1) of each photograph on the map. Pieces of ``PIECE`` metres of a are
    searched for within ``search`` metres in b by normalised cross-correlation. A piece counts if it scores at least
    ``min_score``, clearly better than elsewhere, and is led back to where it started when searched for the other way
    round. The pieces of a pair must agree with each other within ``tolerance`` metres: seabed moves as one, waves do
    not.
    """
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    A, B = Polygon(project(to_map_a, square)), Polygon(project(to_map_b, square))
    shared = A.intersection(B)
    if shared.is_empty or shared.area < 0.04 * min(A.area, B.area):
        return None
    m = int(np.ceil(search / CELL))
    west, south, east, north = shared.bounds
    west, south, east, north = west - m * CELL, south - m * CELL, east + m * CELL, north + m * CELL
    size = int((east - west) / CELL), int((north - south) / CELL)
    (fa, ma), (fb, mb) = (_shapes(q, M, west, north, size) for q, M in ((a, to_map_a), (b, to_map_b)))
    half = int(PIECE / CELL) // 2
    step = max(half, int(np.sqrt(((ma > 0) & (mb > 0)).sum() / MAX_PIECES)))

    def window(row, col, margin=0):
        k = half + margin
        return slice(row - k, row + k), slice(col - k, col + k)

    P, Q = [], []
    for row in range(half + m, size[1] - half - m, step):
        for col in range(half + m, size[0] - half - m, step):
            here, there = window(row, col), window(row, col, m)
            if ma[here].mean() < MIN_USABLE or mb[there].mean() < MIN_USABLE:
                continue
            piece = fa[here]
            if piece.std() < 0.5 or _coherence(piece) > MAX_COHERENCE:
                continue
            x, y, score, gap = _peak(cv2.matchTemplate(fb[there], piece, cv2.TM_CCOEFF_NORMED))
            if score < min_score or gap < MIN_GAP:
                continue
            dx, dy = x - m, y - m
            r, c = round(row + dy), round(col + dx)
            if not (half + m <= r < size[1] - half - m and half + m <= c < size[0] - half - m):
                continue
            if mb[window(r, c)].mean() < MIN_USABLE:
                continue
            x, y, score, _ = _peak(cv2.matchTemplate(fa[window(r, c, m)], fb[window(r, c)], cv2.TM_CCOEFF_NORMED))
            if score < min_score or np.hypot(x - m + c - col, y - m + r - row) > 0.7:
                continue
            P.append((west + (col + 0.5) * CELL, north - (row + 0.5) * CELL))
            Q.append((P[-1][0] + dx * CELL, P[-1][1] - dy * CELL))
    return _agreeing(np.array(P), np.array(Q), tolerance) if len(P) >= 2 else None


def _coherence(piece: np.ndarray) -> float:
    """0 where gradients point in all directions, 1 where they share one (structure tensor)."""
    gx, gy = cv2.Sobel(piece, cv2.CV_32F, 1, 0), cv2.Sobel(piece, cv2.CV_32F, 0, 1)
    xx, yy, xy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    return float(np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (xx + yy + 1e-9))


def _agreeing(P: np.ndarray, Q: np.ndarray, tolerance: float):
    """The largest group of pieces with one common shift, if it is the majority and no more than slightly turned."""
    d = Q - P
    near = np.hypot(*(d[:, None] - d[None]).transpose(2, 0, 1)) < tolerance
    keep = near[near.sum(1).argmax()]
    if keep.sum() < 3 or keep.sum() < 0.5 * len(P):
        return None
    P, Q = P[keep], Q[keep]
    if len(P) >= 4 and np.hypot(*np.ptp(P, axis=0)) > 15:
        p, q = (P - P.mean(0)) @ (1, 1j), (Q - Q.mean(0)) @ (1, 1j)
        s = (np.conj(p) * q).sum() / (np.abs(p) ** 2).sum()  # shift, turn and scale between the two, by least squares
        if abs(abs(s) - 1) > 0.05 or abs(np.degrees(np.angle(s))) > 2.5:
            return None
    return P, Q
