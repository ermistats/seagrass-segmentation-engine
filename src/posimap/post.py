"""From class probabilities to a clean class map, and areas with their bounds."""

from __future__ import annotations

import cv2
import numpy as np

from .classes import CANOPY, HIDDEN, LAND, ROCK, SAND, THIN, WATER_CLASSES


def smooth(prob: np.ndarray, water: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Water-only Gaussian mean of (H, W, K) probabilities."""
    wf = water.astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(wf, (0, 0), sigma), 1e-3)
    out = np.empty_like(prob, dtype=np.float32)
    for k in range(prob.shape[2]):
        out[..., k] = cv2.GaussianBlur(prob[..., k].astype(np.float32) * wf, (0, 0), sigma) / den
    out[~water] = 0
    return out


def sieve(cls: np.ndarray, water: np.ndarray, min_pixels: int = 64) -> np.ndarray:
    """Merge patches smaller than ``min_pixels`` (4 m2 at 0.25 m) into the most common class around them."""
    c = cls.copy()
    for _ in range(2):
        small = np.zeros(c.shape, bool)
        for k in WATER_CLASSES:
            _, lab, stats, _ = cv2.connectedComponentsWithStats((c == k).astype(np.uint8), connectivity=4)
            a = stats[:, 4] < min_pixels
            a[0] = False
            small |= a[lab]
        votes = np.stack([cv2.blur(((c == k) & ~small).astype(np.float32), (33, 33)) for k in WATER_CLASSES])
        c[small] = (votes.argmax(0) + 1)[small]
    c[~water] = 0
    return c


def classify(prob: np.ndarray, water: np.ndarray, land: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Class map (uint8) and confidence (probability of the chosen class) from water-class probabilities."""
    p = smooth(prob, water)
    c = sieve(np.where(water, p.argmax(2) + 1, 0).astype(np.uint8), water)
    conf = np.where(water, np.take_along_axis(p, np.maximum(c, 1)[..., None].astype(int) - 1, 2)[..., 0], 0)
    if land is not None:
        c[land & ~water] = LAND
    return c, conf.astype(np.float32)


def withdraw_offshore(
    cls: np.ndarray,
    water: np.ndarray,
    distance: np.ndarray,
    res: float,
    keep: np.ndarray | None = None,
    min_distance: float = 50.0,
    max_area: float = 5000.0,
) -> np.ndarray:
    """Turns doubtful islands of visible seabed into hidden water.

    Sun and sky reflected at the edge of a photograph look like pale seabed in deep water. Such a patch is cut off
    from the coastal zone by hidden water. A patch farther than ``min_distance`` metres from land and smaller than
    ``max_area`` m2 is withdrawn: the map then says "not seen" and claims nothing. A patch that holds a labelled
    pixel (``keep``) stays. A real shoal may be withdrawn too; one label on it brings it back.
    """
    seen = np.isin(cls, (CANOPY, SAND, ROCK, THIN)).astype(np.uint8)
    seen = cv2.morphologyEx(seen, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))  # cuts threads up to 2 m wide
    n, lab, stats, _ = cv2.connectedComponentsWithStats(seen, connectivity=4)
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, lab.ravel(), distance.ravel())
    out = np.isfinite(nearest) & (nearest > min_distance) & (stats[:, 4] * res * res < max_area)
    out[0] = False
    if keep is not None:
        out[np.unique(lab[keep])] = False
    if not out.any():
        return cls
    gone = out[lab]
    edge = cv2.dilate(gone.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    c = cls.copy()
    c[edge & water & ~((lab > 0) & ~gone)] = HIDDEN
    return c


def areas(cls: np.ndarray, res: float, zone: np.ndarray | None = None) -> dict[str, float]:
    """Hectares by class, and bounds of the canopy area.

    The lower bound is the canopy seen; the upper bound adds all hidden water and thin cover, where canopy
    can neither be confirmed nor excluded.
    """
    z = np.ones(cls.shape, bool) if zone is None else zone
    ha = res * res / 1e4
    n = {k: float(((cls == k) & z).sum() * ha) for k in WATER_CLASSES}
    seen = n[CANOPY] + n[SAND] + n[ROCK] + n[THIN]
    return {
        "canopy_ha": n[CANOPY],
        "sand_ha": n[SAND],
        "rock_ha": n[ROCK],
        "hidden_ha": n[HIDDEN],
        "thin_ha": n[THIN],
        "canopy_lower_ha": n[CANOPY],
        "canopy_upper_ha": n[CANOPY] + n[HIDDEN] + n[THIN],
        "canopy_share_of_visible": n[CANOPY] / seen if seen else float("nan"),
        "visible_share": seen / max(seen + n[HIDDEN], 1e-12),
    }
