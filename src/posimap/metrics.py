"""Scores and their intervals. The unit of resampling is the disc or the block, never the pixel."""

from __future__ import annotations

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, k: int = 5) -> np.ndarray:
    """Counts with labels in rows and predictions in columns; class codes from 1."""
    return np.bincount((y.astype(int) - 1) * k + p.astype(int) - 1, minlength=k * k).reshape(k, k)


def scores(cm: np.ndarray) -> dict[str, float]:
    """Agreement over all classes, mean recall, and precision, recall and F1 of canopy (class 1)."""
    cm = np.asarray(cm, float)
    tp, fp, fn = cm[0, 0], cm[1:, 0].sum(), cm[0, 1:].sum()
    row = cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diag(cm) / row
        return {
            "n": int(cm.sum()),
            "agreement": float(np.trace(cm) / cm.sum()),
            "balanced": float(np.nanmean(recall)),
            "canopy_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "canopy_recall": float(tp / (tp + fn)) if tp + fn else float("nan"),
            "canopy_f1": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else float("nan"),
        }


def grouped_interval(y, p, group, stat: str, draws: int = 1000, seed: int = 0, k: int = 5) -> tuple[float, float]:
    """Central 95 % bootstrap interval of one score, drawing whole groups with replacement."""
    u, inv = np.unique(group, return_inverse=True)
    cms = np.zeros((len(u), k * k))
    np.add.at(cms, (inv, (y.astype(int) - 1) * k + p.astype(int) - 1), 1)
    rng = np.random.default_rng(seed)
    v = [scores(cms[rng.integers(0, len(u), len(u))].sum(0).reshape(k, k))[stat] for _ in range(draws)]
    return tuple(float(q) for q in np.nanpercentile(v, [2.5, 97.5]))


def calibration_error(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the chosen class: mean gap between confidence and agreement."""
    conf, hit = prob.max(1), prob.argmax(1) + 1 == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, conf, bins) - np.bincount(b, hit, bins))
    return float(gap.sum() / n.sum())


def risk_coverage(conf: np.ndarray, hit: np.ndarray, at=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)) -> dict[float, float]:
    """Agreement among the most confident share of the pixels."""
    order = np.argsort(-conf, kind="stable")
    c = np.cumsum(hit[order]) / np.arange(1, len(hit) + 1)
    return {a: float(c[max(int(round(a * len(hit))) - 1, 0)]) for a in at}


def fit_temperature(prob: np.ndarray, y: np.ndarray) -> float:
    """Temperature T that minimises the log loss of ``softmax(log(p) / T)``, by golden-section search."""
    lp = np.log(np.clip(prob, 1e-6, 1))
    r = np.arange(len(y))

    def loss(t):
        z = lp / t
        z = z - z.max(1, keepdims=True)
        return float((np.log(np.exp(z).sum(1)) - z[r, y.astype(int) - 1]).mean())

    a, b, g = np.log(0.3), np.log(6.0), (5**0.5 - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(40):
        if loss(np.exp(c)) < loss(np.exp(d)):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return float(np.exp((a + b) / 2))


def temper(prob: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(prob, 1e-6, 1)) / t
    z = np.exp(z - z.max(-1, keepdims=True))
    return (z / z.sum(-1, keepdims=True)).astype(np.float32)
