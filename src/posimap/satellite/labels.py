"""Labels per satellite cell from drone class maps.

For each cell ``c`` of the 10 m grid let ``n_k`` be the number of drone pixels of class ``k``:

    visible share  v = (n_1 + n_2 + n_3 + n_5) / (n_1 + ... + n_5)
    canopy share   m = n_1 / (n_1 + n_2 + n_3 + n_5)

with 1 canopy, 2 sand, 3 rock with algae, 4 hidden water (seabed not visible) and 5 thin or
indistinct cover. Thin cover counts as visible seabed without canopy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .grid import Grid

__all__ = ["CellLabels", "count_classes", "cell_labels", "load_drone_map"]

VISIBLE_CLASSES = (1, 2, 3, 5)
HIDDEN_CLASS = 4
N_CLASSES = 6


@dataclass
class CellLabels:
    """Labelled cells as a table; one row per cell."""

    row: np.ndarray
    col: np.ndarray
    flight: np.ndarray  #: index of the flight that gives the label
    covered_by: np.ndarray  #: bit mask of all flights that photographed the cell
    n_classified: np.ndarray
    n_visible: np.ndarray
    visible: np.ndarray  #: visible share v
    canopy: np.ndarray  #: canopy share m, NaN where too little seabed is visible

    def __len__(self) -> int:
        return len(self.row)

    def take(self, index) -> CellLabels:
        return CellLabels(**{k: v[index] for k, v in self.__dict__.items()})


def load_drone_map(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Class array, land mask and (pixel size, left edge, top edge) of a drone map stored as ``.npz``."""
    with np.load(path, allow_pickle=False) as z:
        g = z["g"]
        return z["C"], z["land"].astype(bool), (float(g[0]), float(g[4]), float(g[5]))


def count_classes(classes: np.ndarray, land: np.ndarray, origin, grid: Grid, shift=(0.0, 0.0)) -> np.ndarray:
    """Drone pixels per cell: array ``(height, width, 7)`` with classes 0 to 5 and land last.

    A pixel belongs to the cell that holds its centre. ``shift`` moves the drone map (east, north) in
    metres before counting.
    """
    px, left, top = origin
    h, w = classes.shape
    col = np.floor((left + shift[0] + (np.arange(w) + 0.5) * px - grid.x0) / grid.res).astype(np.int64)
    row = np.floor((grid.y0 - (top + shift[1] - (np.arange(h) + 0.5) * px)) / grid.res).astype(np.int64)
    kr, kc = (row >= 0) & (row < grid.height), (col >= 0) & (col < grid.width)
    code = np.where(land, N_CLASSES, classes)[np.ix_(kr, kc)].astype(np.int64)
    if code.size and code.max() > N_CLASSES:
        raise ValueError("class codes must be 0 to 5")
    out = np.zeros((*grid.shape, N_CLASSES + 1), np.int64)
    if code.size:
        r0, r1, c0, c1 = row[kr].min(), row[kr].max() + 1, col[kc].min(), col[kc].max() + 1
        idx = ((row[kr] - r0)[:, None] * (c1 - c0) + (col[kc] - c0)[None]) * (N_CLASSES + 1) + code
        n = np.bincount(idx.ravel(), minlength=(r1 - r0) * (c1 - c0) * (N_CLASSES + 1))
        out[r0:r1, c0:c1] = n.reshape(r1 - r0, c1 - c0, N_CLASSES + 1)
    return out


def cell_labels(
    counts: Mapping[str, np.ndarray],
    pixels_per_cell: float,
    *,
    min_classified: float = 0.5,
    min_visible: float = 0.5,
    max_land: float = 0.05,
) -> CellLabels:
    """Labels from the counts of several flights (order of ``counts`` = flight index).

    A cell is used when one flight classified at least ``min_classified`` of its area and at most
    ``max_land`` of it is land. It gets a canopy share when at least ``min_visible`` of its area is
    visible seabed. A cell seen by several flights is used once, with the flight that classified the
    larger part of it.
    """
    n = np.stack(list(counts.values()))  # flight, row, col, class
    classified = n[..., 1:N_CLASSES].sum(-1)
    land = n[..., N_CLASSES]
    ok = (classified >= min_classified * pixels_per_cell) & (land <= max_land * pixels_per_cell)
    score = np.where(ok, classified, -1)
    best = score.argmax(0)
    row, col = np.nonzero(score.max(0) >= 0)
    f = best[row, col]
    pick = n[f, row, col]
    vis = pick[:, VISIBLE_CLASSES].sum(1)
    tot = pick[:, 1:N_CLASSES].sum(1)
    seen = (classified[:, row, col] > 0).astype(np.int64)
    bits = (seen << np.arange(len(n))[:, None]).sum(0)
    canopy = np.where(vis >= min_visible * pixels_per_cell, pick[:, 1] / np.maximum(vis, 1), np.nan)
    return CellLabels(row, col, f.astype(np.int64), bits, tot, vis, vis / tot, canopy)
