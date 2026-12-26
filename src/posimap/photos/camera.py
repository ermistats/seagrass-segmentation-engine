r"""Geometry of one photograph over water: lens, tilt and refraction.

World: x east, y north, z up, metres; the sea surface is z = 0, seabed has z < 0, land z > 0.
Camera: ``R`` has the rows right, down, forward. Yaw is the azimuth of the upper edge of a photograph taken straight
down, clockwise from north; pitch is -90 degrees straight down and -60 when the camera looks 30 degrees forward.

A ray from height :math:`H` that leaves the vertical by :math:`\theta_a` in air continues in water at
:math:`\sin\theta_w = \sin\theta_a / n` (Snell). It meets seabed of depth :math:`d` at the horizontal distance

.. math::  \rho = H \tan\theta_a + d \tan\theta_w .

Without this, seabed 10 m deep and 45 degrees off the vertical is placed 3.8 m too far out.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

N_WATER = 1.34


@dataclass(frozen=True)
class Lens:
    """Pinhole with two radial terms: distorted = ideal * (1 + k1 r^2 + k2 r^4). Lengths in pixels."""

    focal: float
    width: int
    height: int
    k1: float = 0.0
    k2: float = 0.0

    @classmethod
    def from_mm(cls, focal_mm: float, sensor_width_mm: float, width: int, height: int, k1=0.0, k2=0.0) -> Lens:
        return cls(focal_mm / sensor_width_mm * width, width, height, k1, k2)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.width - 1) / 2, (self.height - 1) / 2

    def scaled(self, width: int) -> Lens:
        """The same lens for a copy of the photograph that is ``width`` pixels wide."""
        s = width / self.width
        return replace(self, focal=self.focal * s, width=width, height=round(self.height * s))

    def distort(self, x, y):
        """Ideal image coordinates (tangents) to pixels."""
        r2 = x * x + y * y
        g = self.focal * (1 + self.k1 * r2 + self.k2 * r2 * r2)
        return self.centre[0] + g * x, self.centre[1] + g * y

    def undistort(self, u, v):
        """Pixels to ideal image coordinates, by fixed-point iteration."""
        xd, yd = (
            (np.asarray(u, float) - self.centre[0]) / self.focal,
            (np.asarray(v, float) - self.centre[1]) / self.focal,
        )
        x, y = xd, yd
        for _ in range(8):
            r2 = x * x + y * y
            g = 1 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / g, yd / g
        return x, y


def rotation(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Rows right, down, forward for angles in degrees."""
    y, p, r = np.radians([yaw, pitch, roll])
    forward = np.array([np.cos(p) * np.sin(y), np.cos(p) * np.cos(y), np.sin(p)])
    right = np.array([np.cos(y), -np.sin(y), 0.0])
    down = np.cross(forward, right)
    return np.stack([np.cos(r) * right + np.sin(r) * down, -np.sin(r) * right + np.cos(r) * down, forward])


def angles(R: np.ndarray) -> tuple[float, float, float]:
    """Yaw, pitch and roll in degrees; the inverse of :func:`rotation`. Yaw is that of the right-hand edge."""
    right, _, forward = R
    pitch = np.arcsin(np.clip(forward[2], -1, 1))
    roll = np.arcsin(np.clip(-right[2] / max(np.cos(pitch), 1e-9), -1, 1)) if np.cos(pitch) > 1e-3 else 0.0
    if np.cos(pitch) > 1e-3:
        yaw = np.arctan2(forward[0], forward[1])
    else:
        yaw = np.arctan2(-right[1], right[0])
    return float(np.degrees(yaw) % 360), float(np.degrees(pitch)), float(np.degrees(roll))


def air_angle(rho, height, depth, n: float = N_WATER):
    """Angle from the vertical in air of the ray that reaches seabed at horizontal distance ``rho`` (Newton)."""
    rho, height, depth = (np.asarray(q, float) for q in (rho, height, depth))
    t = np.arctan(rho / (height + depth / n))  # small-angle solution
    for _ in range(7):
        w = np.arcsin(np.sin(t) / n)
        f = height * np.tan(t) + depth * np.tan(w) - rho
        slope = height / np.cos(t) ** 2 + depth / np.cos(w) ** 2 * np.cos(t) / (n * np.cos(w))
        t = np.clip(t - f / slope, 0, np.radians(89))
    return t


def fresnel(theta, n: float = N_WATER):
    """Share of unpolarised light that a flat water surface reflects at the angle ``theta`` (radians) in air."""
    a = np.clip(np.asarray(theta, float), 1e-6, np.pi / 2 - 1e-6)
    b = np.arcsin(np.sin(a) / n)
    return 0.5 * ((np.sin(a - b) / np.sin(a + b)) ** 2 + (np.tan(a - b) / np.tan(a + b)) ** 2)


@dataclass
class Camera:
    """A photograph in space."""

    lens: Lens
    centre: np.ndarray  # east, north, height above the sea
    R: np.ndarray

    @classmethod
    def from_angles(cls, lens: Lens, centre, yaw: float, pitch: float = -90.0, roll: float = 0.0) -> Camera:
        return cls(lens, np.asarray(centre, float), rotation(yaw, pitch, roll))

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World points (N, 3) to pixels (N, 2), angle from the vertical in air, and whether they lie in front."""
        P = np.asarray(P, float)
        d = P - self.centre
        rho = np.hypot(d[:, 0], d[:, 1])
        depth = np.maximum(-P[:, 2], 0)
        sea = depth > 0
        target = P.copy()
        view = np.arctan2(rho, np.maximum(-d[:, 2], 1e-9))
        if sea.any():  # aim at the place where the bent ray crosses the surface
            H = self.centre[2]
            t = air_angle(rho[sea], H, depth[sea])
            near = rho[sea] < 1e-9
            s = np.where(near, 0, H * np.tan(t) / np.where(near, 1, rho[sea]))
            target[sea] = np.c_[self.centre[:2] + d[sea, :2] * s[:, None], np.zeros(sea.sum())]
            view[sea] = t
        q = (target - self.centre) @ self.R.T
        front = q[:, 2] > 1e-6
        z = np.where(front, q[:, 2], 1)
        u, v = self.lens.distort(q[:, 0] / z, q[:, 1] / z)
        return np.c_[u, v], view, front

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit vectors in air of the light that reached the pixels (N, 2), pointing away from the camera."""
        x, y = self.lens.undistort(uv[:, 0], uv[:, 1])
        r = np.c_[x, y, np.ones(len(x))] @ self.R
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def ground(self, uv: np.ndarray, z=0.0) -> np.ndarray:
        """Pixels to world points on the level ``z`` (a number or one per pixel); NaN where the ray does not go down."""
        r = self.rays(np.asarray(uv, float))
        z = np.broadcast_to(np.asarray(z, float), len(r))
        down = r[:, 2] < -1e-6
        s = np.where(down, (np.maximum(z, 0) - self.centre[2]) / np.where(down, r[:, 2], -1), np.nan)
        P = self.centre + s[:, None] * r
        t = np.arccos(np.clip(-r[:, 2], -1, 1))
        out = np.maximum(-z, 0) * np.tan(np.arcsin(np.sin(t) / N_WATER))
        h = np.maximum(np.hypot(r[:, 0], r[:, 1]), 1e-12)
        return np.c_[P[:, 0] + out * r[:, 0] / h, P[:, 1] + out * r[:, 1] / h, np.where(down, z, np.nan)]

    def pixel_size(self, z: float = 0.0) -> float:
        """Ground size in metres of a pixel straight below the drone, on the level ``z``."""
        return (self.centre[2] - max(z, 0) + max(-z, 0) / N_WATER) / self.lens.focal
