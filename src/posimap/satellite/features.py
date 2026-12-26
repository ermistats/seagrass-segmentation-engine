"""Predictors for each 10 m cell, computed from a :class:`~posimap.satellite.composite.Composite`.

All inputs are differences from the deep water of the same image, ``D_k`` (blue, green, red, near
infrared). ``L_k = asinh(D_k / s_k)`` behaves like a logarithm for bright seabed and stays defined for
values near or below zero. Light that crosses water of depth ``z`` twice gives, for bright seabed,

    L_k = ln(2 (rho_bottom - rho_deep) / s_k) - 2 K_k z

so ``L_i - (K_i / K_j) L_j`` does not depend on depth (Lyzenga 1978). The ratios of the diffuse
attenuation ``K`` are fixed to clear coastal water and are not fitted to a study area.

The brightness of the same bottom differs between coasts (slope, sand colour, shade, haze). The ratio
features therefore put every cell between a dark and a bright reference of its own surroundings:

    R_k(h) = (D_k - dark_k) / (max over a window of h cells of (mean3x3(D_k) - dark_k) + c)

``dark_k`` is the 10th percentile of water 100 to 400 m from land within 500 m, that is water of the
same coast in which the seabed is hardly visible, and ``c`` = 0.002 keeps the ratio stable.

Feature sets
    ``spectral``  the cell alone
    ``context``   spectral, and the cell compared with water cells around it
    ``shore``     context, and the distance to land
    ``extra``     shore, and the 20 m red-edge and 60 m coastal bands, where they were read
    ``ratio``     local ratios, colour after the dark reference, distance to land; no absolute brightness
    ``all``       shore and ratio
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .composite import Composite

__all__ = ["FEATURE_SETS", "feature_names", "feature_stack", "SCALE", "K_RATIO"]

#: Scale s_k of the asinh transform, in reflectance: near the noise of a composite of 8 overpasses.
SCALE = {"blue": 0.002, "green": 0.002, "red": 0.0015, "nir": 0.002, "rededge1": 0.0015, "coastal": 0.002}

#: Ratios of diffuse attenuation, K(490) = 0.045, K(560) = 0.075, K(665) = 0.42 per metre.
K_RATIO = {("blue", "green"): 0.60, ("green", "red"): 0.18}

#: Window half-widths in cells: 50 m and 210 m windows.
WINDOWS = (2, 10)

_SPECTRAL = ("d_blue", "d_green", "d_red", "l_blue", "l_green", "l_red", "l_nir",
             "bg", "gr", "dii_bg", "dii_gr", "ndbg")  # fmt: skip
_CONTEXT = ("mean3_green", "mean3_bg", "sd3_green") + tuple(
    f"{n}_{2 * w + 1}" for w in WINDOWS
    for n in ("dmax_green", "dmax_blue", "dmean_green", "dmean_bg", "sd_green", "mean_green", "mean_bg")
)  # fmt: skip
_SHORE = ("log_land",)
_EXTRA = ("l_rededge1", "l_coastal", "cb")

#: Window half-widths of the ratio features: 50, 110, 210 and 410 m windows.
RATIO_WINDOWS = (2, 5, 10, 20)
RATIO_FLOOR = 0.002
_VIS = ("blue", "green", "red")
_RATIO = tuple(
    n for b in _VIS
    for n in (*(f"r_{b}_{2 * h + 1}" for h in RATIO_WINDOWS), f"rs_{b}_11", f"rs_{b}_41", f"rm_{b}_11",
              f"rm_{b}_41", f"rsd_{b}")
) + ("c_blue", "c_red", "log_land")  # fmt: skip

FEATURE_SETS = {
    "spectral": _SPECTRAL,
    "context": _SPECTRAL + _CONTEXT,
    "shore": _SPECTRAL + _CONTEXT + _SHORE,
    "extra": _SPECTRAL + _CONTEXT + _SHORE + _EXTRA,
    "ratio": _RATIO,
    "all": _SPECTRAL + _CONTEXT + _RATIO,
}


def feature_names(name: str) -> tuple[str, ...]:
    if name not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {name!r}, use one of {sorted(FEATURE_SETS)}")
    return FEATURE_SETS[name]


def _local_mean(x: np.ndarray, ok: np.ndarray, w: int) -> np.ndarray:
    size = 2 * w + 1
    n = ndimage.uniform_filter(ok.astype(np.float64), size, mode="constant")
    s = ndimage.uniform_filter(np.where(ok, x, 0.0).astype(np.float64), size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-9, s / n, np.nan)


def _local_sd(x: np.ndarray, ok: np.ndarray, w: int) -> np.ndarray:
    m, m2 = _local_mean(x, ok, w), _local_mean(np.where(ok, x, 0.0) ** 2, ok, w)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def local_dark(
    a: np.ndarray, zone: np.ndarray, q: float = 10.0, half: int = 50, step: int = 10, min_cells: int = 60
) -> np.ndarray:
    """Percentile ``q`` of ``a`` over cells of ``zone`` in a window of ``2 * half + 1`` cells.

    It is computed every ``step`` cells and interpolated. Nodes with fewer than ``min_cells`` cells take
    the value of the nearest valid node.
    """
    h, w = a.shape
    rows, cols = np.arange(0, h, step), np.arange(0, w, step)
    node = np.full((len(rows), len(cols)), np.nan)
    use = zone & np.isfinite(a)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            s = np.s_[max(r - half, 0) : r + half + 1, max(c - half, 0) : c + half + 1]
            m = use[s]
            if np.count_nonzero(m) >= min_cells:
                node[i, j] = np.percentile(a[s][m], q)
    ok = np.isfinite(node)
    if not ok.any():
        return np.zeros(a.shape)
    near = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    at = np.meshgrid(np.arange(h) / step, np.arange(w) / step, indexing="ij")
    return ndimage.map_coordinates(node[tuple(near)], at, order=1, mode="nearest")


def _ratios(comp: Composite, ok: np.ndarray) -> dict[str, np.ndarray]:
    zone = ok & (comp.land_distance >= 100) & (comp.land_distance <= 400)
    f, total = {}, 0.003
    E = {b: np.where(ok, comp.bands[b] - local_dark(comp.bands[b], zone), 0.0) for b in _VIS}
    for b, e in E.items():
        s = _local_mean(e, ok, 1)
        low = np.where(ok, s, -np.inf)

        def bright(h, low=low):
            top = ndimage.maximum_filter(low, 2 * h + 1, mode="constant", cval=-np.inf)
            return np.maximum(top, 0.0) + RATIO_FLOOR

        for h in RATIO_WINDOWS:
            f[f"r_{b}_{2 * h + 1}"] = e / bright(h)
        for h in (5, 20):
            f[f"rs_{b}_{2 * h + 1}"] = s / bright(h)
            f[f"rm_{b}_{2 * h + 1}"] = _local_mean(e, ok, h) / bright(h)
        f[f"rsd_{b}"] = _local_sd(e, ok, 1) / bright(10)
        total = total + np.abs(e)
    f["c_blue"], f["c_red"] = E["blue"] / total, E["red"] / total
    return f


def feature_stack(comp: Composite, names=None) -> dict[str, np.ndarray]:
    """Feature rasters (float32), NaN outside water. ``names`` limits the work to these features."""
    names = tuple(names or FEATURE_SETS["extra" if "coastal" in comp.bands else "shore"])
    D = comp.bands
    ok = comp.water & np.isfinite(D["blue"]) & np.isfinite(D["green"]) & np.isfinite(D["red"])
    L = {k: np.arcsinh(np.where(np.isfinite(v), v, 0.0) / SCALE[k]) for k, v in D.items()}
    B, G, R = L["blue"], L["green"], L["red"]
    bg = B - G
    f: dict[str, np.ndarray] = {
        "d_blue": D["blue"], "d_green": D["green"], "d_red": D["red"],
        "l_blue": B, "l_green": G, "l_red": R, "l_nir": L["nir"], "bg": bg, "gr": G - R,
        "dii_bg": B - K_RATIO["blue", "green"] * G, "dii_gr": G - K_RATIO["green", "red"] * R,
        "ndbg": (D["blue"] - D["green"]) / (np.abs(D["blue"]) + np.abs(D["green"]) + 0.002),
        "log_land": np.log1p(comp.land_distance / 10.0),
    }  # fmt: skip
    if any(n in names for n in _CONTEXT):
        g3, b3 = _local_mean(G, ok, 1), _local_mean(B, ok, 1)
        f["mean3_green"], f["mean3_bg"], f["sd3_green"] = g3, _local_mean(bg, ok, 1), _local_sd(G, ok, 1)
        for w in WINDOWS:
            size = 2 * w + 1
            gm, bgm = _local_mean(G, ok, w), _local_mean(bg, ok, w)
            top_g = ndimage.maximum_filter(np.where(ok, g3, -np.inf), size, mode="constant", cval=-np.inf)
            top_b = ndimage.maximum_filter(np.where(ok, b3, -np.inf), size, mode="constant", cval=-np.inf)
            f[f"dmax_green_{size}"], f[f"dmax_blue_{size}"] = G - top_g, B - top_b
            f[f"dmean_green_{size}"], f[f"dmean_bg_{size}"] = G - gm, bg - bgm
            f[f"sd_green_{size}"] = _local_sd(G, ok, w)
            f[f"mean_green_{size}"], f[f"mean_bg_{size}"] = gm, bgm
    if any(n in names for n in _RATIO[:-1]):
        f |= _ratios(comp, ok)
    if "l_rededge1" in names:
        f["l_rededge1"] = L["rededge1"]
    if "l_coastal" in names:
        f["l_coastal"], f["cb"] = L["coastal"], L["coastal"] - B
    missing = [n for n in names if n not in f]
    if missing:
        raise KeyError(f"bands for these features were not read: {missing}")
    return {n: np.where(ok, f[n], np.nan).astype(np.float32) for n in names}
