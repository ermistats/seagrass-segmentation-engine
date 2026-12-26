"""Gradient-boosted trees on the 35 image predictors."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np

from .features import feature_names

PARAMS = dict(
    objective="multiclass", num_class=5, learning_rate=0.08, num_leaves=31, min_data_in_leaf=60,
    feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, verbose=-1, seed=7,
    deterministic=True, force_col_wise=True,
)  # fmt: skip
ROUNDS = 220

_N = feature_names()
#: Predictors that carry absolute colour. They shift when light, camera or water colour change.
LEVEL = np.array([n[0] in "RGB" and "hi" not in n and "lo" not in n and "rng" not in n for n in _N])


def class_weights(y: np.ndarray) -> np.ndarray:
    """Weight 1/sqrt(n) per class: between equal pixels and equal classes. Mean 1."""
    n = np.bincount(y.astype(int), minlength=6)
    w = 1 / np.sqrt(np.maximum(n, 1))[y.astype(int)]
    return w / w.mean()


def colour_jitter(X: np.ndarray, rng: np.random.Generator, common=0.25, band=0.10, contrast=0.2) -> np.ndarray:
    """Copy of a predictor matrix as if each row's scene had other light and water.

    The predictors are built from logarithms, so a gain of a band is a shift of its colour predictors and a
    change of contrast (gamma, haze) is a factor on the contrast and texture predictors. One draw per row.
    """
    n = len(X)
    c = rng.normal(0, common, n)
    d = {b: c + rng.normal(0, band, n) for b in "RGB"}
    k = np.exp(rng.normal(0, contrast, n))
    Z = X.copy()
    for j, name in enumerate(_N):
        if name.startswith("GB"):
            Z[:, j] += d["G"] - d["B"]
        elif name.startswith("RG"):
            Z[:, j] += d["R"] - d["G"]
        elif LEVEL[j]:
            Z[:, j] += d[name[0]]
        else:
            Z[:, j] *= k
    return Z


def centre_levels(X: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Colour predictors relative to the median of the scene (of ``reference`` rows, default all rows)."""
    Z = X.copy()
    Z[:, LEVEL] -= np.median((X if reference is None else reference)[:, LEVEL], 0)
    return Z


class TreeModel:
    """Five-class tree model. Probabilities have the column order of ``classes.WATER_CLASSES``."""

    def __init__(self, booster: lgb.Booster):
        self.booster = booster

    @classmethod
    def fit(cls, X, y, *, weight=None, augment: int = 0, seed: int = 7, rounds: int = ROUNDS, threads: int = 4):
        """Train on predictor rows ``X`` and class codes ``y``; ``augment`` adds that many jittered copies."""
        w = class_weights(y) if weight is None else np.asarray(weight, float)
        if augment:
            rng = np.random.default_rng(seed)
            X = np.concatenate([X] + [colour_jitter(X, rng) for _ in range(augment)])
            y, w = np.tile(y, augment + 1), np.tile(w, augment + 1)
        ds = lgb.Dataset(X, y.astype(int) - 1, weight=w / w.mean(), feature_name=_N, free_raw_data=True)
        return cls(lgb.train({**PARAMS, "seed": seed, "num_threads": threads}, ds, rounds))

    def predict(self, X: np.ndarray, threads: int = 0) -> np.ndarray:
        return self.booster.predict(X, num_threads=threads).astype(np.float32)

    def save(self, path: str | Path) -> None:
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: str | Path) -> TreeModel:
        return cls(lgb.Booster(model_file=str(path)))
