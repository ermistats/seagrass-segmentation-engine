"""Scene screening, correction of land adjacency and sun glint, and median composite over water.

For band ``k`` and overpass ``s`` the module computes

    a_k = rho_k - q_k * (A_k - A_k,deep)                       land adjacency, A_k = mean within 1 km
    r_k = a_k - b_k * clip(a_nir - m_nir, lo, hi)              sun glint (Hedley et al. 2005)
    d_k = r_k - median over optically deep water of r_k        difference from deep water
    D_k = median over overpasses of d_k                        composite

``b_k`` is the slope of band ``k`` on the near infrared over deep water of the same overpass and
``m_nir`` the deep-water median of the near infrared. The correction is limited to the range of the
near infrared seen over deep water (1st to 99th percentile). Near the shore the near infrared also
holds light from land and from very shallow seabed, and an unlimited correction would darken it.

The atmospheric correction of the L2A product (Sen2Cor) removes light scattered from the surroundings
within 1 km. Over dark water next to bright land it removes too much: on Samos the near infrared is
0.005 lower at 100 to 300 m from land than offshore, and the visible bands are lower by an amount that
changes from coast to coast. ``q_k`` (zero or negative) is estimated for each overpass and band without
labels, from the lower envelope of water at least 150 m from land, see :func:`adjacency`.

The subtraction of deep water removes the path signal of each overpass, so scenes of different haze
can be combined and models can move to another coast. What stays is close to
``(rho_bottom - rho_deep) * exp(-2 K z)``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from .grid import Grid
from .read import prefetch, read_reflectance, read_scl
from .stac import Scene

__all__ = ["SceneStats", "Composite", "screen", "select", "adjacency", "deglint", "land_water", "build_composite"]

log = logging.getLogger(__name__)

#: Scene classes that are not used: no data, defective, cloud shadow, clouds, cirrus.
SCL_BAD = (0, 1, 3, 8, 9, 10)
SCL_WATER = 6
VISIBLE = ("blue", "green", "red")
#: Mean sun elevation of the images of the shipped model, in degrees.
TRAINING_SUN = 37.0


@dataclass(frozen=True)
class SceneStats:
    """Quality of one overpass inside the window."""

    id: str
    date: str
    sun_elevation: float
    clear: float  #: share of the window that is usable
    water: float  #: share of the window classed as water
    glint: float  #: 90th percentile of the near-infrared reflectance over water


@dataclass
class Composite:
    """Median composite. ``bands`` holds the difference from deep water in reflectance units."""

    grid: Grid
    bands: dict[str, np.ndarray]
    spread: dict[str, np.ndarray]
    count: np.ndarray
    water: np.ndarray
    land_distance: np.ndarray
    scenes: list[SceneStats] = field(default_factory=list)
    noise: dict[str, float] = field(default_factory=dict)


def usable(scl: np.ndarray, grow: int = 3) -> np.ndarray:
    """Cells not touched by cloud, shadow or missing data; clouds are grown by ``grow`` cells."""
    bad = np.isin(scl, SCL_BAD)
    cloud = np.isin(scl, (3, 8, 9, 10))
    if grow and cloud.any():
        # Single 20 m cells of "cloud" over surf and boats are not grown.
        core = ndimage.binary_opening(cloud, np.ones((3, 3)))
        bad |= ndimage.binary_dilation(core, iterations=grow)
    return ~bad


def screen(tiles: Sequence[Scene], grid: Grid, cache: Path | None = None) -> SceneStats:
    """Read the scene classification and the near infrared and measure cloud and glint."""
    scl = read_scl(tiles, grid, cache)
    ok = usable(scl)
    wat = ok & (scl == SCL_WATER)
    nir = read_reflectance(tiles, "nir", grid, cache)
    inner = ndimage.binary_erosion(wat, iterations=3)
    v = nir[inner if inner.sum() >= 50 else wat]
    v = v[np.isfinite(v)]
    glint = float(np.percentile(v, 90)) if v.size else float("inf")
    s = tiles[0]
    return SceneStats(s.id, s.date, s.sun_elevation, float(ok.mean()), float(wat.mean()), glint)


def select(
    stats: Sequence[SceneStats], n: int = 8, max_glint: float = 0.015, min_clear: float = 0.8, min_scenes: int = 3
) -> list[int]:
    """Indices of the ``n`` calmest clear overpasses, in order of time.

    If fewer than ``min_scenes`` pass ``max_glint``, the calmest ones are taken and a warning is logged.
    """
    clear = [i for i, s in enumerate(stats) if s.clear >= min_clear and s.water > 0]
    order = sorted(clear, key=lambda i: stats[i].glint)
    good = [i for i in order if stats[i].glint <= max_glint][:n]
    if len(good) < min_scenes:
        good = order[: max(min_scenes, len(good))]
        log.warning("only %d calm clear overpasses, glint limit %.3f not kept", len(good), max_glint)
    return sorted(good, key=lambda i: stats[i].date)


def deep_water(water: np.ndarray, land_distance: np.ndarray, green: np.ndarray, far: float = 500.0) -> np.ndarray:
    """Mask of optically deep water: far from land, darker half in the green band.

    Without 500 cells beyond ``far`` metres the farthest tenth of the water is used.
    """
    cand = water & (land_distance >= far) & np.isfinite(green)
    if cand.sum() < 500:
        v = land_distance[water & np.isfinite(green)]
        if v.size == 0:
            raise ValueError("no water in the window")
        cand = water & np.isfinite(green) & (land_distance >= np.percentile(v, 90))
    return cand & (green <= np.median(green[cand]))


def local_mean(a: np.ndarray, half_width: int) -> np.ndarray:
    """Mean over a square window, missing values left out, borders repeated."""
    ok = np.isfinite(a)
    size = 2 * half_width + 1
    s = ndimage.uniform_filter(np.where(ok, a, 0.0).astype(np.float64), size, mode="nearest")
    n = ndimage.uniform_filter(ok.astype(np.float64), size, mode="nearest")
    return s / np.maximum(n, 1e-6)


def adjacency(
    band: np.ndarray,
    water: np.ndarray,
    land_distance: np.ndarray,
    deep: np.ndarray,
    *,
    half_width: int = 100,
    off: float = 150.0,
    q: float = 0.2,
    bins: int = 15,
    limit: float = -0.6,
) -> tuple[np.ndarray, float]:
    """Undo the excess of the adjacency correction over water; returns the band and the slope ``q_k``.

    ``A`` is the mean of the band within ``half_width`` cells (1 km). Water at least ``off`` metres from
    land is split into ``bins`` classes of ``A``. In each class the ``q`` quantile of the band stands for
    water without a signal from the seabed, because the seabed only adds light. The slope of these
    quantiles on ``A`` is limited to ``limit``..0 and its effect is subtracted.
    """
    A = local_mean(band, half_width)
    k = water & (land_distance >= off) & np.isfinite(band)
    if k.sum() < 40 * bins or not deep.any():
        return band, 0.0
    a, v = A[k], band[k].astype(np.float64)
    if np.ptp(np.percentile(a, [2, 98])) < 1e-3:
        return band, 0.0
    which = np.clip(np.searchsorted(np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]), a), 0, bins - 1)
    ids = np.unique(which)
    x = np.array([np.median(a[which == i]) for i in ids])
    y = np.array([np.quantile(v[which == i], q) for i in ids])
    if ids.size < 3 or np.ptp(x) == 0:
        return band, 0.0
    slope = float(np.clip(np.polyfit(x, y, 1)[0], limit, 0.0))
    return (band - slope * (A - np.median(A[deep]))).astype(np.float32), slope


def deglint(band: np.ndarray, nir: np.ndarray, deep: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove sun glint; returns the corrected band and the slope on the near infrared.

    The slope is limited to 0..1.5 and set to 0 when the near infrared explains less than 5 % of the
    variance of the band over deep water, that is when there is no glint to correct.
    """
    x, y = nir[deep], band[deep]
    k = np.isfinite(x) & np.isfinite(y)
    x, y = x[k].astype(np.float64), y[k].astype(np.float64)
    if x.size < 50:
        return band.copy(), 0.0
    lo, mid, hi = np.percentile(x, [1, 50, 99])
    xc, yc = np.clip(x, lo, hi), np.clip(y, *np.percentile(y, [1, 99]))
    vx, vy = xc.var(), yc.var()
    cov = ((xc - xc.mean()) * (yc - yc.mean())).mean()
    if vx <= 0 or vy <= 0 or cov <= 0 or cov * cov / (vx * vy) < 0.05:
        return band.copy(), 0.0
    b = float(min(cov / vx, 1.5))
    return (band - b * (np.clip(nir, lo, hi) - mid)).astype(np.float32), b


def land_water(scl_water: np.ndarray, count: np.ndarray, min_land: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Water mask and distance to land in cells.

    ``scl_water`` is the number of overpasses that call a cell water, ``count`` the number of usable
    ones. Land specks below ``min_land`` cells (boats, surf) count as water.
    """
    water = (count > 0) & (2 * scl_water >= count)
    land = (count > 0) & ~water
    lab, n = ndimage.label(land, np.ones((3, 3)))
    if n:
        size = np.bincount(lab.ravel())
        small = size < min_land
        small[0] = False
        water |= small[lab]
        land &= ~small[lab]
    if land.any():
        return water, ndimage.distance_transform_edt(~land).astype(np.float32)
    return water, np.full(water.shape, float(max(water.shape)), np.float32)


def _median(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and robust spread (1.4826 MAD) along the first axis, NaN-safe and without warnings."""
    n = np.isfinite(stack).sum(0)
    s = np.sort(stack, axis=0)  # NaN goes to the end
    i, j = np.maximum((n - 1) // 2, 0)[None], (n // 2).clip(0, len(stack) - 1)[None]
    med = 0.5 * (np.take_along_axis(s, i, 0) + np.take_along_axis(s, j, 0))[0]
    s = np.sort(np.abs(stack - med), axis=0)
    mad = 0.5 * (np.take_along_axis(s, i, 0) + np.take_along_axis(s, j, 0))[0]
    med[n == 0] = np.nan
    mad[n == 0] = np.nan
    return med.astype(np.float32), (1.4826 * mad).astype(np.float32)


def difference_from_deep(refl: dict[str, np.ndarray], ok: np.ndarray, water: np.ndarray, dist: np.ndarray):
    """Corrected difference from deep water of one overpass; also the slopes ``(q_k, b_k)`` used."""
    deep = deep_water(water & ok, dist, refl["green"])
    clean, q = {}, {}
    for k, v in refl.items():
        clean[k], q[k] = adjacency(np.where(ok, v, np.nan).astype(np.float32), water & ok, dist, deep)
    out, slopes = {}, {}
    for k, v in clean.items():
        r, b = deglint(v, clean["nir"], deep) if k in (*VISIBLE, "coastal") else (v, 0.0)
        out[k] = (r - np.nanmedian(r[deep])).astype(np.float32)
        slopes[k] = (q[k], b)
    return out, slopes


def load_overpasses(acquisitions, grid: Grid, bands: Sequence[str], cache: Path | None = None):
    """Per-overpass differences from deep water with a common water mask.

    Returns ``(stack, ok, water, land_distance)`` where ``stack[band]`` has the overpasses on axis 0.
    """
    scl = np.stack([read_scl(a, grid, cache) for a in acquisitions])
    ok = np.stack([usable(s) for s in scl])
    water, dist = land_water(((scl == SCL_WATER) & ok).sum(0), ok.sum(0))
    dist = dist * grid.res
    bands = tuple(dict.fromkeys(("blue", "green", "red", "nir", *bands)))
    stack = {b: np.empty(ok.shape, np.float32) for b in bands}
    for i, a in enumerate(acquisitions):
        refl = {b: read_reflectance(a, b, grid, cache) for b in bands}
        ok[i] &= np.isfinite(refl["green"]) & np.isfinite(refl["nir"])
        diff, slopes = difference_from_deep(refl, ok[i], water, dist)
        log.debug("%s adjacency and glint slopes %s", a[0].id, slopes)
        for b in bands:
            stack[b][i] = diff[b]
    return stack, ok, water, dist


def combine(stack, ok, water, dist, grid: Grid, index=None, scenes=()) -> Composite:
    """Median composite of the overpasses in ``index`` (all by default)."""
    index = np.arange(len(ok)) if index is None else np.asarray(index)
    bands, spread, noise = {}, {}, {}
    far = water & (dist >= min(500.0, np.percentile(dist[water], 90)))
    for b, v in stack.items():
        bands[b], spread[b] = _median(v[index])
        bands[b][~water] = np.nan
        x = bands[b][far]
        x = x[np.isfinite(x)]
        noise[b] = float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")
    return Composite(grid, bands, spread, ok[index].sum(0).astype(np.uint8), water, dist, list(scenes), noise)


def shortlist(acquisitions, n: int, sun: float = TRAINING_SUN) -> list[int]:
    """Indices of ``n`` overpasses to look at first, from the metadata alone.

    Overpasses with at most 5 % cloud in the tile come first, then those with a sun elevation near that of
    the training images. A high sun brings glint, a very low sun brings shade and noise.
    """
    key = [(max(t.cloud for t in a) > 5.0, abs(a[0].sun_elevation - sun), a[0].datetime) for a in acquisitions]
    return sorted(range(len(key)), key=key.__getitem__)[:n]


def clearest(acquisitions, grid: Grid, n: int, cache: Path | None = None) -> list[int]:
    """Indices of the ``n`` overpasses with the largest usable share of the window; ties keep their order.

    Only the scene classification is read, which is a small file.
    """
    share = [round(float(usable(read_scl(a, grid, cache)).mean()), 2) for a in acquisitions]
    return sorted(range(len(share)), key=lambda i: -share[i])[:n]


def build_composite(
    acquisitions,
    grid: Grid,
    *,
    bands: Sequence[str] = ("blue", "green", "red", "nir"),
    n_scenes: int = 8,
    max_glint: float = 0.015,
    max_candidates: int | None = None,
    cache: Path | None = None,
    workers: int = 5,
) -> Composite:
    """Screen the overpasses, take the calmest clear ones and build the composite.

    To keep the download small the bands are read in steps: the scene classification for a shortlist of
    ``2 * max_candidates`` overpasses, the near infrared for the ``max_candidates`` clearest of them (1.5
    times ``n_scenes`` by default), and the visible bands for the ``n_scenes`` that are used.
    """
    if not acquisitions:
        raise ValueError("no Sentinel-2 overpass found for this area and period")
    n_try = max_candidates or math.ceil(1.5 * n_scenes)
    acquisitions = [acquisitions[i] for i in shortlist(acquisitions, 2 * n_try)]
    if cache is not None:
        prefetch([(a, "scl") for a in acquisitions], grid, cache, workers)
    acquisitions = [acquisitions[i] for i in clearest(acquisitions, grid, n_try, cache)]
    if cache is not None:
        prefetch([(a, "nir") for a in acquisitions], grid, cache, workers)
    stats = [screen(a, grid, cache) for a in acquisitions]
    pick = select(stats, n_scenes, max_glint)
    if not pick:
        raise ValueError("no overpass is clear enough over this area; widen the period or raise max_cloud")
    chosen = [acquisitions[i] for i in pick]
    for i in pick:
        log.info("use %s glint %.4f clear %.2f", stats[i].id, stats[i].glint, stats[i].clear)
    if cache is not None:
        prefetch([(a, b) for a in chosen for b in bands if b != "nir"], grid, cache, workers)
    stack, ok, water, dist = load_overpasses(chosen, grid, bands, cache)
    return combine(stack, ok, water, dist, grid, scenes=[stats[i] for i in pick])
