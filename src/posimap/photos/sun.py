r"""Sun glitter: where it must be, before looking at a single pixel.

A facet of the water surface sends sunlight into the camera when its normal halves the angle between the direction to
the sun and the direction to the camera. The facet's tilt :math:`\beta` against the horizontal therefore depends only on
the geometry. Cox and Munk (1954) measured how often facets of a tilt occur: slopes are close to normal with a mean
square that grows with the wind,

.. math::  \sigma^2 = 0.003 + 0.00512\, W, \qquad p(\beta) = \frac{1}{\pi\sigma^2}\, e^{-\tan^2\beta/\sigma^2}.

The glitter radiance is proportional to :math:`p(\beta)\,F(\omega)\,/\,(\cos\theta_v \cos^4\beta)` with the Fresnel
reflectance :math:`F` at the facet.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from .camera import Camera, fresnel


def position(time: datetime, lat: float, lon: float) -> tuple[float, float]:
    """Azimuth (from north, clockwise) and elevation of the sun in degrees (NOAA equations, about 0.02 degrees).

    ``time`` must carry its time zone. Refraction of the atmosphere is left out; it matters below 5 degrees only.
    """
    if time.tzinfo is None:
        raise ValueError("the time of the photograph needs a time zone")
    t = time.astimezone(timezone.utc)
    day = (t - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400
    c = day / 36525
    L = np.radians((280.46646 + c * (36000.76983 + 0.0003032 * c)) % 360)
    M = np.radians(357.52911 + c * (35999.05029 - 0.0001537 * c))
    e = 0.016708634 - c * (0.000042037 + 0.0000001267 * c)
    centre = (1.914602 - c * (0.004817 + 0.000014 * c)) * np.sin(M)
    centre += (0.019993 - 0.000101 * c) * np.sin(2 * M) + 0.000289 * np.sin(3 * M)
    node = np.radians(125.04 - 1934.136 * c)
    lam = L + np.radians(centre - 0.00569 - 0.00478 * np.sin(node))
    tilt = np.radians(
        23 + (26 + (21.448 - c * (46.815 + c * (0.00059 - 0.001813 * c))) / 60) / 60 + 0.00256 * np.cos(node)
    )
    declination = np.arcsin(np.sin(tilt) * np.sin(lam))
    y = np.tan(tilt / 2) ** 2
    equation = y * np.sin(2 * L) - 2 * e * np.sin(M) + 4 * e * y * np.sin(M) * np.cos(2 * L)
    equation -= 0.5 * y * y * np.sin(4 * L) + 1.25 * e * e * np.sin(2 * M)
    minutes = t.hour * 60 + t.minute + t.second / 60 + 4 * np.degrees(equation) + 4 * lon
    hour = np.radians(minutes / 4 - 180)
    p = np.radians(lat)
    up = np.sin(p) * np.sin(declination) + np.cos(p) * np.cos(declination) * np.cos(hour)
    east = -np.cos(declination) * np.sin(hour)
    north = np.cos(p) * np.sin(declination) - np.sin(p) * np.cos(declination) * np.cos(hour)
    return float(np.degrees(np.arctan2(east, north)) % 360), float(np.degrees(np.arcsin(np.clip(up, -1, 1))))


def direction(azimuth: float, elevation: float) -> np.ndarray:
    """Unit vector towards the sun."""
    a, h = np.radians([azimuth, elevation])
    return np.array([np.cos(h) * np.sin(a), np.cos(h) * np.cos(a), np.sin(h)])


def facet_tilt(rays: np.ndarray, sun: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Tilt a facet needs to mirror the sun into the camera, and the angle of incidence on it (radians).

    ``rays`` point from the camera to the water; ``sun`` is (azimuth, elevation) in degrees.
    """
    s = direction(*sun)
    normal = s - rays
    length = np.linalg.norm(normal, axis=-1)
    tilt = np.arccos(np.clip(normal[..., 2] / np.maximum(length, 1e-9), -1, 1))
    return tilt, np.arccos(np.clip(length / 2, 0, 1))


def glitter(camera: Camera, sun: tuple[float, float], wind: float = 3.0, step: int = 16) -> np.ndarray:
    """Expected glitter in every pixel of a photograph, relative to a flat mirror-like maximum of 1 (height, width).

    Computed on every ``step``-th pixel and interpolated; the field is smooth. ``wind`` in metres per second.
    """
    import cv2

    w, h = camera.lens.width, camera.lens.height
    cols, rows = np.arange(0, w + step, step), np.arange(0, h + step, step)
    uv = np.stack(np.meshgrid(cols, rows), -1).reshape(-1, 2).astype(float)
    r = camera.rays(uv)
    tilt, incidence = facet_tilt(r, sun)
    s2 = 0.003 + 0.00512 * wind
    cos_view = np.maximum(-r[:, 2], 0.05)
    g = np.exp(-(np.tan(np.minimum(tilt, 1.5)) ** 2) / s2) * fresnel(incidence) / (cos_view * np.cos(tilt) ** 4)
    g = np.where(r[:, 2] < 0, g, 0) / fresnel(0.0)
    g = np.minimum(g, 1).reshape(len(rows), len(cols)).astype(np.float32)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) / step, np.arange(h, dtype=np.float32) / step)
    return cv2.remap(g, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
