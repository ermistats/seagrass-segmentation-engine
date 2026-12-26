r"""Clearing the water surface: sun sparkles, ripples and the veil of reflected sky.

What the surface reflects is added to the light from below, and its colour is that of sun and sky. In linear light

.. math::  I_b = S_b + \beta_b\, s, \qquad b \in \{R, G, B\},

with the seabed signal :math:`S_b` and one surface pattern :math:`s` for all bands. Red light is absorbed within a few
metres of water, so over deeper water the red band holds the surface alone: :math:`I_R - \min I_R = s`. The slopes
:math:`\beta_G, \beta_B` against red are measured on the deep water of the same photograph, and :math:`\beta_b s` is
subtracted. This is the correction that Hedley et al. (2005) made with near infrared, done with red.

In shallow water red also shows the seabed, and subtracting it would paint dark beds blue. Ripples are therefore removed
only where the local level of red is that of deep water, or where the colour is that of deep water plus surface light.
The veil, which is broader than a ripple, is removed over open deep water only.

Sparkles are mirror images of the sun. They are saturated and carry nothing, so they are filled from around them.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Cleaned:
    image: np.ndarray  # uint8, bands in the order of the input
    weight: np.ndarray  # 0 to 1: how much of the seabed signal is left
    sparkles: np.ndarray  # bool
    slope: tuple[float, float]  # green and blue surface light per unit of red
    faded: float  # share of the water where red shows the seabed and nothing was subtracted


def to_linear(image: np.ndarray) -> np.ndarray:
    """sRGB values 0 to 255 to linear light 0 to 1."""
    table = np.arange(256, dtype=np.float32) / 255
    table = np.where(table <= 0.04045, table / 12.92, ((table + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return table[image]


def to_srgb(light: np.ndarray) -> np.ndarray:
    x = np.clip(light, 0, 1)
    return np.round(np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055) * 255).astype(np.uint8)


def water_mask(rgb: np.ndarray) -> np.ndarray:
    """Blue to green pixels, bluer than red, without specks. Good enough to keep land out of the statistics."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 0] >= 80) & (hsv[..., 0] <= 135) & (rgb[..., 2].astype(int) > rgb[..., 0].astype(int) + 10)
    k = max(3, rgb.shape[1] // 400) | 1
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0


def find_sparkles(
    rgb: np.ndarray, water: np.ndarray, *, contrast: float = 60, dark: float = 70, largest: int = 150
) -> np.ndarray:
    """Mirror images of the sun: small, near white, on water that is dark in red.

    Pale stones and foam near the shore are bright too, but the water around them is not dark in red. A spot is at least
    ``contrast`` grey levels brighter in red than the median around it, that median is below ``dark``, and the spot has
    at most ``largest`` pixels.
    """
    r = rgb[..., 0]
    around = cv2.medianBlur(r, 21)
    spot = (r.astype(np.int16) - around > contrast) & (around < dark) & water
    n, lab, stats, _ = cv2.connectedComponentsWithStats(spot.astype(np.uint8), connectivity=8)
    small = stats[:, 4] <= largest
    small[0] = False
    return cv2.dilate(small[lab].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def fill(image: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """Smooth filling of holes from their surroundings, by a pyramid of weighted means."""
    a, m = image.astype(np.float32), (~holes).astype(np.float32)
    levels = [(a * m[..., None], m)]
    while min(levels[-1][1].shape) > 8 and levels[-1][1].min() < 0.05:
        levels.append(tuple(cv2.pyrDown(q) for q in levels[-1]))
    out = levels[-1][0] / np.maximum(levels[-1][1], 1e-3)[..., None]
    for a, m in reversed(levels[:-1]):
        up = cv2.resize(out, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = a + up * (1 - m)[..., None]
    return out


def _mean(x: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian mean over a mask, computed on a reduced copy when the window is large."""
    f = max(1, int(sigma / 4))
    size = (max(1, x.shape[1] // f), max(1, x.shape[0] // f))
    a = cv2.resize(x * mask, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    a, b = cv2.GaussianBlur(a, (0, 0), sigma / f), cv2.GaussianBlur(b, (0, 0), sigma / f)
    return cv2.resize(a / np.maximum(b, 1e-3), (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)


def surface_slope(light: np.ndarray, water: np.ndarray, ripple: float) -> tuple[tuple[float, float], np.ndarray]:
    """Green and blue surface light per unit of red, and the mask of deep water on which they were measured.

    Only the ripple pattern enters (light minus its local mean), and only the third of the water with the least
    green light, where the seabed adds little pattern of its own. Ordinary regression on red: seabed detail in green and
    blue does not bias it, and noise in red can only make the slope smaller, so the correction errs on the safe side.
    """
    m = water.astype(np.float32)
    green = _mean(light[..., 1], m, 4 * ripple)
    deep = water & (green <= np.percentile(green[water], 33))
    high = [light[..., k] - _mean(light[..., k], m, ripple) for k in range(3)]
    r = high[0][deep]
    keep = np.abs(r) <= np.percentile(np.abs(r), 99)
    spread = float(np.var(r[keep]))
    out = [float(np.cov(r[keep], high[k][deep][keep])[0, 1]) / max(spread, 1e-12) for k in (1, 2)]
    return tuple(float(np.clip(q, 0, 6)) for q in out), deep


def clean(
    rgb: np.ndarray, pixel: float, *, water: np.ndarray | None = None, ripple: float = 1.0, veil: bool = True
) -> Cleaned:
    """Remove sparkles, ripples and veil from an 8-bit RGB photograph.

    ``pixel`` is the ground size of a pixel in metres. ``ripple`` is the length in metres above which the pattern counts
    as veil; with ``veil=False`` only shorter patterns are removed and the broad brightness stays as it was.
    """
    water = water_mask(rgb) if water is None else water
    sparkles = find_sparkles(rgb, water)
    keep = np.ones(water.shape, np.float32)
    if water.sum() < 5000:  # no water to speak of
        return Cleaned(rgb.copy(), keep, sparkles, (0.0, 0.0), 1.0)
    light = to_linear(rgb)
    if sparkles.any():
        light = fill(light, sparkles)
    clear = water & ~sparkles
    sigma = max(ripple / pixel / 2, 2.0)
    slope, deep = surface_slope(light, clear, sigma)
    m = clear.astype(np.float32)
    broad = np.dstack([_mean(light[..., k], m, 4 * sigma) for k in range(3)])
    red, level = light[..., 0], broad[..., 0]
    floor, high = (float(q) for q in np.percentile(level[deep], [5, 95]))
    spread = high - floor + 0.002
    beta = np.array([1.0, *slope], np.float32)
    # Deep water under a veil has the colour of deep water plus surface light; anything else is seabed.
    calm = deep & (level <= np.percentile(level[deep], 25))
    colour = np.median(broad[calm], 0)
    surface = np.clip(level - floor, 0, None)
    rest = broad - surface[..., None] * beta - colour
    open_water = np.exp(-((rest[..., 1:] / (0.25 * colour[1:] + 0.005)) ** 2).sum(-1) / 2)
    dark_red = np.clip((floor + 1.2 * spread - level) / (0.6 * spread), 0, 1)
    fade = np.maximum(dark_red, open_water) * np.clip(4 * _mean(m, np.ones_like(m), 2 * sigma) - 3, 0, 1)
    short = red - _mean(red, m, sigma)
    out = light - (fade * short)[..., None] * beta
    if veil:
        out -= (fade * open_water * surface)[..., None] * beta
    low = np.minimum(light, 0.25 * light + 1e-4)  # never below a quarter of what was there
    out = np.where(water[..., None], np.maximum(out, low), light)
    share = np.clip(red - floor, 0, None) * slope[0] / np.maximum(light[..., 1], 1e-4)
    left = 1 - np.clip(share, 0, 1) * fade
    keep = np.where(water, np.where(sparkles, 0.05, left), 1).astype(np.float32)
    return Cleaned(to_srgb(out), keep, sparkles, slope, float((fade < 0.5)[water].mean()))
