"""Labelled discs: small circles that a reader placed inside one class."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Discs:
    """Discs in pixel coordinates of one image: columns x, y, radius (pixels), class code."""

    data: np.ndarray  # (N, 4)

    def __post_init__(self):
        self.data = np.asarray(self.data, float).reshape(-1, 4)

    def __len__(self) -> int:
        return len(self.data)

    def subset(self, index) -> Discs:
        return Discs(self.data[index])

    def rasterise(self, water: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Class raster and disc-number raster (from 1; 0 = no label). Later discs overwrite earlier ones."""
        y = np.zeros(water.shape, np.uint8)
        group = np.zeros(water.shape, np.int32)
        for k, (cx, cy, r, c) in enumerate(self.data, 1):
            cv2.circle(y, (int(cx), int(cy)), int(r), int(c), -1)
            cv2.circle(group, (int(cx), int(cy)), int(r), k, -1)
        y[~water] = 0
        group[~water] = 0
        return y, group

    @classmethod
    def from_json(cls, path: str | Path) -> Discs:
        """File of the Samos deposit: ``{"seeds": [[column, row, radius, class], ...]}``."""
        return cls(json.loads(Path(path).read_text())["seeds"])

    @classmethod
    def from_csv(cls, path: str | Path, scene) -> Discs:
        """Table with map coordinates: columns easting, northing, radius_m, class."""
        with open(path, newline="", encoding="utf-8") as f:
            rows = [
                (
                    *scene.colrow(float(r["easting"]), float(r["northing"])),
                    float(r["radius_m"]) / scene.res,
                    int(r["class"]),
                )
                for r in csv.DictReader(f)
            ]
        return cls(rows)

    def to_csv(self, path: str | Path, scene) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["easting", "northing", "radius_m", "class"])
            for cx, cy, r, c in self.data:
                x, y = scene.xy(cx, cy)
                w.writerow([round(x, 2), round(y, 2), round(r * scene.res, 2), int(c)])


def sample(y: np.ndarray, group: np.ndarray, cap: int = 500, seed: int = 0) -> np.ndarray:
    """Flat numbers of labelled pixels, at most ``cap`` per disc, so that large discs do not dominate."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(y)
    idx = idx[np.argsort(group.ravel()[idx], kind="stable")]
    g = group.ravel()[idx]
    starts = np.unique(g, return_index=True)[1]
    parts = [q if len(q) <= cap else rng.choice(q, cap, replace=False) for q in np.split(idx, starts[1:])]
    return np.concatenate(parts) if len(idx) else idx


def spatial_folds(group: np.ndarray, index: np.ndarray, block: int, folds: int = 5, seed: int = 1) -> np.ndarray:
    """Fold of every sampled pixel. Whole discs go with the square block (pixels) that holds their centre."""
    w = group.shape[1]
    g = group.ravel()[index]
    u, inv = np.unique(g, return_inverse=True)
    n = np.bincount(inv)
    row, col = np.bincount(inv, index // w) / n, np.bincount(inv, index % w) / n
    b = (row // block).astype(int) * 100_000 + (col // block).astype(int)
    ub, binv = np.unique(b, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(ub)) % folds)[binv][inv]
