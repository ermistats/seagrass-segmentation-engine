"""Spatial splits, metrics and block bootstrap."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

__all__ = [
    "binary_metrics", "share_metrics", "bootstrap", "blocks", "holdout_splits", "block_splits",
    "point_groups", "best_threshold",
]  # fmt: skip


def binary_metrics(truth, pred) -> dict[str, float]:
    """Accuracy, balanced accuracy, precision, recall, specificity, F1 and Cohen's kappa."""
    t, p = np.asarray(truth, bool), np.asarray(pred, bool)
    tp, fp, fn, tn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum(), (~t & ~p).sum()
    n = max(tp + fp + fn + tn, 1)

    def ratio(a, b):
        return float(a / b) if b else float("nan")

    acc = (tp + tn) / n
    chance = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2
    rec, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {
        "n": int(n), "positive": int(tp + fn), "accuracy": float(acc),
        "balanced_accuracy": 0.5 * (rec + spec), "precision": ratio(tp, tp + fp), "recall": rec,
        "specificity": spec, "f1": ratio(2 * tp, 2 * tp + fp + fn), "kappa": ratio(acc - chance, 1 - chance),
    }  # fmt: skip


def share_metrics(truth, pred) -> dict[str, float]:
    """R2, Spearman correlation, mean absolute error, root mean square error and bias of a share."""
    t, p = np.asarray(truth, float), np.asarray(pred, float)
    e = p - t
    ss = ((t - t.mean()) ** 2).sum()
    a, b = rankdata(t), rankdata(p)
    sd = a.std() * b.std()
    return {
        "r2": float(1 - (e**2).sum() / ss) if ss > 0 else float("nan"),
        "spearman": float(((a - a.mean()) * (b - b.mean())).mean() / sd) if sd > 0 else float("nan"),
        "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())), "bias": float(e.mean()),
    }  # fmt: skip


def bootstrap(
    fn: Callable[[np.ndarray], dict[str, float]], groups, n_boot: int = 1000, level: float = 0.95, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """Percentile intervals of ``fn(index)`` when whole groups are drawn with replacement."""
    g = np.unique(np.asarray(groups), return_inverse=True)[1]
    order = np.argsort(g, kind="stable")
    parts = np.split(order, np.cumsum(np.bincount(g))[:-1])
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])
        for k, v in fn(idx).items():
            out.setdefault(k, []).append(v)
    q = [50 * (1 - level), 50 * (1 + level)]
    res = {}
    for k, v in out.items():
        v = np.array(v, float)
        v = v[np.isfinite(v)]
        res[k] = tuple(float(x) for x in np.percentile(v, q)) if v.size else (float("nan"), float("nan"))
    return res


def blocks(x, y, size: float) -> np.ndarray:
    """Integer id of the square block of ``size`` metres that holds each position."""
    bx, by = np.floor(np.asarray(x) / size).astype(np.int64), np.floor(np.asarray(y) / size).astype(np.int64)
    return np.unique(np.stack([bx, by], 1), axis=0, return_inverse=True)[1].ravel()


def _far(xy, train, test, gap: float) -> np.ndarray:
    """Training cells more than ``gap`` metres from every test cell."""
    if gap <= 0 or not test.any() or not train.any():
        return train
    d, _ = cKDTree(xy[test]).query(xy, distance_upper_bound=gap + 1e-6)
    return train & ~(d <= gap)


def holdout_splits(xy, group, covered_by=None, gap: float = 0.0) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Leave one group out: yields ``(group, train mask, test mask)``.

    ``covered_by`` is a bit mask of all flights that photographed a cell. When it is given, ``group``
    must be the flight index, and cells that the held-out flight photographed never enter the training
    set, even when another flight gives their label. ``gap`` drops training cells near test cells.
    """
    xy, group = np.asarray(xy, float), np.asarray(group)
    for g in np.unique(group):
        test = group == g
        train = ~test
        if covered_by is not None:
            train &= ((np.asarray(covered_by) >> int(g)) & 1) == 0
        yield int(g), _far(xy, train, test, gap), test


def block_splits(xy, size: float = 150.0, folds: int = 5, gap: float = 0.0, seed: int = 0):
    """Cross-validation with whole blocks: yields ``(fold, train mask, test mask)``."""
    xy = np.asarray(xy, float)
    b = blocks(xy[:, 0], xy[:, 1], size)
    fold = np.random.default_rng(seed).permutation(b.max() + 1)[b] % folds
    for k in range(folds):
        test = fold == k
        yield k, _far(xy, ~test, test, gap), test


def point_groups(x, y, distance: float) -> np.ndarray:
    """Groups of points linked by steps of at most ``distance`` metres (single linkage)."""
    xy = np.stack([np.asarray(x, float), np.asarray(y, float)], 1)
    parent = np.arange(len(xy))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(xy).query_pairs(distance):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)
    return np.unique([root(i) for i in range(len(xy))], return_inverse=True)[1]


def best_threshold(truth, score, weight=None, grid=None) -> float:
    """Threshold on ``score`` with the highest balanced accuracy; the middle of the best plateau."""
    t, s = np.asarray(truth, bool), np.asarray(score, float)
    w = np.ones(len(s)) if weight is None else np.asarray(weight, float)
    grid = np.linspace(0.05, 0.95, 91) if grid is None else np.asarray(grid)
    pos, neg = w[t].sum(), w[~t].sum()
    if pos == 0 or neg == 0:
        raise ValueError("both classes are needed to choose a threshold")
    ba = np.array([0.5 * (w[t & (s >= c)].sum() / pos + w[~t & (s < c)].sum() / neg) for c in grid])
    return float(np.median(grid[ba >= ba.max() - 1e-9]))
