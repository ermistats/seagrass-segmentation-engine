"""Several photographs of one place become one clean photograph.

The seabed is the same in all of them; ripples and sparkles are not. The shots are aligned on the seabed and combined:
two by their mean without sparkles, three or more by the median.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .glare import find_sparkles, water_mask


def band(gray: np.ndarray, short: float, long: float) -> np.ndarray:
    """Detail between two lengths, given as the sigma of two Gaussians in pixels."""
    return cv2.GaussianBlur(gray, (0, 0), max(short, 0.3)) - cv2.GaussianBlur(gray, (0, 0), long)


def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def first_guess(reference: np.ndarray, other: np.ndarray, width: int = 1000) -> np.ndarray:
    """Rough homography from ``other`` to ``reference`` for any rotation and shift, from SIFT features on small copies.

    The identity where too few features agree, as over open water.
    """
    f = min(1.0, width / reference.shape[1])
    a, b = (cv2.resize(q, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for q in (reference, other))
    sift = cv2.SIFT_create(3000, contrastThreshold=0.01)
    even = cv2.createCLAHE(3.0, (8, 8))
    (ka, da), (kb, db) = (sift.detectAndCompute(even.apply(cv2.cvtColor(q, cv2.COLOR_RGB2GRAY)), None) for q in (a, b))
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return np.eye(3)
    good = [m for m, n in cv2.BFMatcher().knnMatch(db, da, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return np.eye(3)
    src, dst = np.float32([kb[m.queryIdx].pt for m in good]), np.float32([ka[m.trainIdx].pt for m in good])
    H, inside = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or inside.sum() < 12:
        return np.eye(3)
    S = np.diag([1 / f, 1 / f, 1.0])
    return S @ H @ np.linalg.inv(S)


def align(
    reference: np.ndarray, other: np.ndarray, pixel: float, start: np.ndarray | None = None, window: int = 128
) -> tuple:
    """Homography that lays ``other`` on ``reference``, the number of windows that agree, and the residual in pixels.

    Windows of detail between 0.3 and 1.5 m are matched by phase correlation: ripples are shorter, light changes are
    longer. A homography through all windows is fitted with RANSAC. ``start`` is a first guess (3 x 3); without it
    :func:`first_guess` makes one.
    """
    h, w = reference.shape[:2]
    H = first_guess(reference, other) if start is None else np.asarray(start, float)
    a = band(_gray(reference), 0.15 / pixel, 0.75 / pixel)
    hann = cv2.createHanningWindow((window, window), cv2.CV_32F)
    n, residual = 0, None
    for _ in range(2):  # the second pass starts from the first
        moved = cv2.warpPerspective(other, H, (w, h), flags=cv2.INTER_LINEAR)
        seen = cv2.warpPerspective(np.ones(other.shape[:2], np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        b = band(_gray(moved), 0.15 / pixel, 0.75 / pixel)
        src, dst = [], []
        for y in range(0, h - window + 1, 3 * window // 4):
            for x in range(0, w - window + 1, 3 * window // 4):
                s = slice(y, y + window), slice(x, x + window)
                if not seen[s].all() or a[s].std() < 0.4 or b[s].std() < 0.4:
                    continue
                (dx, dy), strength = cv2.phaseCorrelate(b[s], a[s], hann)
                if strength > 0.15 and np.hypot(dx, dy) < window / 4:
                    c = (x + window / 2, y + window / 2)
                    src.append((c[0] - dx, c[1] - dy))
                    dst.append(c)
        if len(src) < 8:
            return None, len(src), None
        G, inside = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 1.5)
        if G is None or inside.sum() < 8:
            return None, 0 if inside is None else int(inside.sum()), None
        moved = cv2.perspectiveTransform(np.float32(src)[None], G)[0]
        good = inside.ravel() > 0
        n, residual = int(good.sum()), float(np.median(np.hypot(*(moved - np.float32(dst))[good].T)))
        H = G @ H
    return H, n, residual


@dataclass
class Stack:
    image: np.ndarray
    used: list[int]  # numbers of the shots that aligned
    layers: list[np.ndarray]  # the aligned shots
    valid: np.ndarray  # places seen by all used shots


def stack(shots: list[np.ndarray], pixel: float, reference: int = 0) -> Stack:
    """Align 8-bit RGB shots on one of them and combine them. Shots that do not align are left out."""
    ref = shots[reference]
    h, w = ref.shape[:2]
    layers, holes, used = [ref], [find_sparkles(ref, water_mask(ref))], [reference]
    valid = np.ones((h, w), bool)
    for k, s in enumerate(shots):
        if k == reference:
            continue
        H, _, _ = align(ref, s, pixel)
        if H is None:
            continue
        moved = cv2.warpPerspective(s, H, (w, h), flags=cv2.INTER_LINEAR)
        seen = cv2.warpPerspective(np.ones(s.shape[:2], np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
        layers.append(moved)
        holes.append(find_sparkles(moved, water_mask(moved)) | ~seen)
        used.append(k)
        valid &= seen
    if len(layers) == 1:
        return Stack(ref.copy(), used, layers, valid)
    a = np.stack(layers).astype(np.float32)
    m = np.stack(holes)
    if len(layers) == 2:
        keep = (~m).astype(np.float32)[..., None]
        out = (a * keep).sum(0) / np.maximum(keep.sum(0), 1e-6)
    else:
        out = np.ma.median(np.ma.array(a, mask=np.broadcast_to(m[..., None], a.shape)), axis=0).filled(0)
    out = np.where(m.all(0)[..., None], a[0], out)
    return Stack(np.clip(np.round(out), 0, 255).astype(np.uint8), used, layers, valid)


def surface_noise(
    a: np.ndarray, b: np.ndarray, pixel: float, where: np.ndarray, long: float = 1.0
) -> tuple[float, float]:
    """Surface pattern and seabed detail of one shot, from two aligned shots of the same place (grey levels).

    In the difference the seabed cancels and two independent surfaces remain: noise = std(a - b) / sqrt(2). What the
    shots have in common is the seabed: detail^2 = cov(a, b).
    """
    x, y = (band(_gray(q), 0.015 / pixel, long / 2 / pixel)[where] for q in (a, b))
    return float(np.std(x - y) / np.sqrt(2)), float(np.sqrt(max(np.cov(x, y)[0, 1], 0)))
