r"""One light for all photographs.

Exposure, white balance and the reflection of the sky change from photograph to photograph, the seabed does not. In the
logarithm all of them add up, so each photograph k gets a smooth offset per colour c over its image coordinates
u, v = -1 to 1,

.. math::  o_{kc}(u, v) = g_k + h_{kc} + s_k u + t_k v,

and the offsets are those with which overlapping photographs show the same seabed equally bright:

.. math::  \log I_{ic}(x) - o_{ic}(x) = \log I_{jc}(x) - o_{jc}(x) .

The slopes are shared by the colours. Red is nearly black over deep water; a slope of its own would follow noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .adjust import Placement
from .match import looks_like_water, project

#: Size of the small copies on which the light is compared. A cell is 1 to 2 m wide: waves and glitter average out.
THUMB = (96, 54)
#: Standard deviations of the unknowns (logarithm): exposure, one colour against the others, slope.
SIGMA_EXPOSURE, SIGMA_COLOUR, SIGMA_SLOPE = 0.5, 0.10, 0.15
#: Differences beyond this count less and less: glare, a boat, a cloud shadow.
ROBUST = 0.05
#: Pull of neighbours towards the same exposure, as a share of the samples they have in common. Keeps chains of narrow
#: overlaps from drifting.
NEIGHBOUR = 0.3
SAMPLE_M = 3.0  # distance of the samples in an overlap


@dataclass
class Thumb:
    log: np.ndarray  # logarithm of the smoothed colours, (54, 96, 3)
    usable: np.ndarray  # neither burnt out nor black


def thumbnail(image: np.ndarray, weight: np.ndarray | None = None) -> Thumb:
    """Small smooth copy of a photograph. ``weight`` (0 to 1) marks what is spoilt by glare."""
    w, h = THUMB
    t = cv2.resize(image, (4 * w, 4 * h), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = cv2.resize(cv2.GaussianBlur(t, (0, 0), 3), THUMB, interpolation=cv2.INTER_AREA)
    usable = (t.max(2) < 245) & (t[..., 1:].min(2) > 4)  # red may be near 0 over deep water
    if weight is not None:
        usable &= cv2.resize(weight.astype(np.float32), THUMB, interpolation=cv2.INTER_AREA) > 0.5
    return Thumb(np.log(np.maximum(t, 1)), usable)


def _samples(a: Placement, b: Placement, ta: Thumb, tb: Thumb):
    """Image coordinates (0 to 1) of places that two photographs share, away from their edges and usable in both."""
    ca, cb = a.corners, b.corners
    low, high = np.maximum(ca.min(0), cb.min(0)), np.minimum(ca.max(0), cb.max(0))
    if (high - low < 2 * SAMPLE_M).any():
        return None
    P = np.stack(np.meshgrid(*(np.arange(lo + SAMPLE_M / 2, hi, SAMPLE_M) for lo, hi in zip(low, high))), -1)
    P = P.reshape(-1, 2)
    ua, ub = (project(np.linalg.inv(p.matrix), P - p.origin) for p in (a, b))
    inside = ((ua > 0.03) & (ua < 0.97) & (ub > 0.03) & (ub < 0.97)).all(1)
    if inside.sum() < 8:
        return None
    ua, ub = ua[inside], ub[inside]
    ok = ta.usable[_cell(ua)] & tb.usable[_cell(ub)]
    return ua[ok], ub[ok]


def _cell(uv: np.ndarray):
    """Row and column of the thumbnail."""
    c = np.minimum((uv * THUMB).astype(int), np.array(THUMB) - 1)
    return c[:, 1], c[:, 0]


def fit_colours(placements: list[Placement], thumbs: list[Thumb], rounds: int = 6) -> tuple[np.ndarray, dict]:
    """Offsets (n, 3 colours, 3: constant, along u, along v) in logarithms, and the mismatch before and after.

    Weighted least squares with a robust loss, solved by reweighting. Offsets are held at zero gently, which keeps the
    mean light of the survey.
    """
    n = len(placements)
    I, J, UA, UB, LA, LB, neighbours = [], [], [], [], [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            s = _samples(placements[i], placements[j], thumbs[i], thumbs[j])
            if s is None or not len(s[0]):
                continue
            a, b = s
            I.append(np.full(len(a), i))
            J.append(np.full(len(a), j))
            UA.append(2 * a - 1)
            UB.append(2 * b - 1)
            LA.append(thumbs[i].log[_cell(a)])
            LB.append(thumbs[j].log[_cell(b)])
            neighbours.append((i, j, min(len(a), 200)))
    samples = sum(map(len, I))
    if samples < 20:
        return np.zeros((n, 3, 3)), dict(samples=samples, mismatch_before=None, mismatch_after=None)
    I, J, UA, UB, LA, LB = (np.concatenate(q) for q in (I, J, UA, UB, LA, LB))
    # unknowns per photograph: exposure, red, green, blue, slope along u, slope along v
    one, row, k = np.ones(samples), np.arange(samples), 6 * n
    values = np.stack([one, one, UA[:, 0], UA[:, 1], -one, -one, -UB[:, 0], -UB[:, 1]], 1)
    A = []
    for c in range(3):
        column = np.stack([6 * I, 6 * I + 1 + c, 6 * I + 4, 6 * I + 5, 6 * J, 6 * J + 1 + c, 6 * J + 4, 6 * J + 5], 1)
        A.append(sparse.csr_matrix((values.ravel(), (np.repeat(row, 8), column.ravel())), (samples, k)))
    A, d = sparse.vstack(A).tocsr(), (LA - LB).T.ravel()
    # dark samples are mostly noise; at 38 grey levels and more a sample counts fully
    base = np.clip((np.exp(np.minimum(LA, LB)) - 8) / 30, 0.03, 1).T.ravel()
    prior = np.tile([SIGMA_EXPOSURE] + [SIGMA_COLOUR] * 3 + [SIGMA_SLOPE] * 2, n) ** -2.0
    i, j, m = np.array(neighbours).T
    m = NEIGHBOUR * m
    D = sparse.csr_matrix(
        (np.r_[np.ones(len(i)), -np.ones(len(i))], (np.tile(np.arange(len(i)), 2), np.r_[6 * i, 6 * j])), (len(i), k)
    )
    fixed = sparse.diags(prior) + D.T @ sparse.diags(m) @ D
    w = base
    for _ in range(rounds):
        x = spsolve((A.T @ sparse.diags(w) @ A + fixed).tocsc(), A.T @ (w * d))
        off = np.abs(A @ x - d)
        w = base * np.minimum(1, ROBUST / np.maximum(off, 1e-6))
    x = x.reshape(n, 6)
    out = np.zeros((n, 3, 3))
    out[:, :, 0] = x[:, :1] + x[:, 1:4]
    out[:, :, 1:] = x[:, None, 4:]
    before, after = np.average(np.abs(d), weights=base), np.average(off, weights=base)
    return out, dict(samples=samples, mismatch_before=float(before), mismatch_after=float(after))


def apply_colours(image: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Photograph (H, W, 3) with its offsets (3, 3) taken out."""
    h, w = image.shape[:2]
    u, v = np.linspace(-1, 1, w, dtype=np.float32)[None, :], np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    out = np.empty(image.shape, np.uint8)
    for c, (g, s, t) in enumerate(offsets):
        # the exponential of a sum is a product: two vectors instead of a whole image of exponentials
        gain = np.exp(-(g + s * u), dtype=np.float32) * np.exp(-t * v, dtype=np.float32)
        out[..., c] = np.clip(image[..., c] * gain, 0, 255)
    return out


def remove_sky(image: np.ndarray, width_m: float) -> np.ndarray:
    """Take the reflection of the sky off deep water, using red as the band that sees only the surface.

    Hedley et al. (2005) regress each band on the near infrared, which water absorbs. An RGB camera has none, but over
    deep water hardly any red comes back from below either. How strongly the ripples of the red band show in green and
    blue is fitted on the deep water of this photograph; that share of red is subtracted. Where the seabed shows detail
    of 1 to 4 m the red band also carries the seabed, so nothing is changed there, nor on land. ``width_m`` is the width
    of the photograph on the water.
    """
    h, w = image.shape[:2]
    small = cv2.resize(image, (768, max(1, round(h * 768 / w))), interpolation=cv2.INTER_AREA)
    metre = 768 / width_m
    water = looks_like_water(small) & (small.max(2) < 250)
    water = cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    if water.mean() < 0.05:
        return image
    small = small.astype(np.float32)

    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    detail = blur(small[..., 1], metre) - blur(small[..., 1], 4 * metre)
    detail = np.sqrt(blur(detail * detail, 3 * metre))  # 0.2 to 1 grey levels over deep water, 6 to 18 in the shallows
    deep = np.clip((4 - detail) / 3, 0, 1)
    fit = water & (deep > 0.9)
    if fit.sum() < 2000:
        return image
    ripples = small - blur(small, 6)
    red = ripples[..., 0][fit]
    power = float((red * red).sum())
    if power < 1e-3:
        return image
    share = [0.85, *(np.clip((ripples[..., c][fit] * red).sum() / power, 0, 1.2) for c in (1, 2))]
    level = float(np.median(small[..., 0][fit]))
    where = blur(cv2.erode(water.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), 2.5)
    where = cv2.resize(blur(where * deep, 1.5 * metre), (w, h), interpolation=cv2.INTER_LINEAR)
    sky = (image[..., 0].astype(np.float32) - level) * where
    return np.clip(image - sky[..., None] * np.array(share, np.float32), 0, 255).astype(np.uint8)
