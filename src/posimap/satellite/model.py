"""Models of canopy share and visible share, and their storage without pickle."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import lightgbm as lgb
import numpy as np

__all__ = ["LinearShare", "BoostedShare", "MeanShare", "Blend", "SatelliteModel", "load_model", "WEIGHTS"]

WEIGHTS = Path(__file__).parent / "weights"


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass
class MeanShare:
    """Baseline without predictors: the mean share of the training cells."""

    mean: float = 0.5

    def fit(self, X, y, w=None):
        self.mean = float(np.average(y, weights=w))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean)


@dataclass
class LinearShare:
    """Logistic regression for a share in 0..1 (cross-entropy, ridge penalty), fitted by Newton steps.

    ``logit(m) = a + sum_j c_j (x_j - mu_j) / sd_j`` with penalty ``l2 / 2 * sum c_j^2`` on the mean loss.
    """

    l2: float = 0.01
    centre: np.ndarray | None = None
    scale: np.ndarray | None = None
    coef: np.ndarray | None = None
    intercept: float = 0.0

    def _z(self, X):
        Z = (np.asarray(X, np.float64) - self.centre) / self.scale
        return np.clip(np.where(np.isfinite(Z), Z, 0.0), -5.0, 5.0)

    def fit(self, X, y, w=None, steps: int = 30):
        X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
        w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
        w = w / w.sum()
        self.centre = np.nanmedian(X, 0)
        self.scale = np.maximum(np.nanstd(X, 0), 1e-9)
        A = np.c_[np.ones(len(X)), self._z(X)]
        pen = np.r_[0.0, np.full(A.shape[1] - 1, self.l2)]
        beta = np.zeros(A.shape[1])
        for _ in range(steps):
            p = _sigmoid(A @ beta)
            grad = A.T @ (w * (p - y)) + pen * beta
            hess = (A * (w * np.maximum(p * (1 - p), 1e-6))[:, None]).T @ A + np.diag(pen + 1e-10)
            step = np.linalg.solve(hess, grad)
            beta -= step
            if np.abs(step).max() < 1e-7:
                break
        self.intercept, self.coef = float(beta[0]), beta[1:]
        return self

    def predict(self, X):
        return _sigmoid(self.intercept + self._z(X) @ self.coef)

    def to_dict(self) -> dict:
        return {"kind": "linear", "l2": self.l2, "intercept": self.intercept, "centre": self.centre.tolist(),
                "scale": self.scale.tolist(), "coef": self.coef.tolist()}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict):
        return cls(d["l2"], np.array(d["centre"]), np.array(d["scale"]), np.array(d["coef"]), d["intercept"])


#: Fixed before the evaluation; small trees and strong shrinkage because the labels come from few places.
GBM_PARAMS = {
    "objective": "cross_entropy", "learning_rate": 0.03, "num_leaves": 12, "min_data_in_leaf": 60,
    "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0,
    "verbosity": -1, "deterministic": True, "force_row_wise": True, "num_threads": 4,
}  # fmt: skip
GBM_ROUNDS = 300


@dataclass
class BoostedShare:
    """Gradient-boosted trees on the cross-entropy of a share; mean of ``n_seeds`` fits."""

    rounds: int = GBM_ROUNDS
    n_seeds: int = 3
    params: dict = field(default_factory=dict)
    boosters: list = field(default_factory=list)

    def fit(self, X, y, w=None):
        p = {**GBM_PARAMS, **self.params}
        self.boosters = [
            lgb.train({**p, "seed": s}, lgb.Dataset(np.asarray(X, np.float32), y, weight=w), self.rounds)
            for s in range(self.n_seeds)
        ]
        return self

    def predict(self, X):
        X = np.asarray(X, np.float32)
        return np.mean([b.predict(X, num_threads=4) for b in self.boosters], 0)


@dataclass
class Blend:
    """Mean of several models on the logit scale."""

    parts: list

    def fit(self, X, y, w=None):
        for m in self.parts:
            m.fit(X, y, w)
        return self

    def predict(self, X):
        return _sigmoid(np.mean([_logit(m.predict(X)) for m in self.parts], 0))


def _parts(model) -> list:
    return list(model.parts) if isinstance(model, Blend) else [model]


@dataclass
class SatelliteModel:
    """Trained pair of models with their feature names and thresholds.

    ``threshold`` turns the canopy share of a cell into "canopy present at a point of the cell";
    ``visible_threshold`` is the visible share above which the seabed counts as visible.
    """

    canopy: object
    visible: object
    canopy_features: tuple[str, ...]
    visible_features: tuple[str, ...]
    threshold: float = 0.5
    visible_threshold: float = 0.5
    info: dict = field(default_factory=dict)
    calibration: tuple[float, float] = (0.0, 1.0)  #: intercept and slope on the logit of the canopy share

    @property
    def features(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.canopy_features, *self.visible_features)))

    @property
    def bands(self) -> tuple[str, ...]:
        extra = [b for b, f in (("rededge1", "l_rededge1"), ("coastal", "l_coastal")) if f in self.features]
        return ("blue", "green", "red", "nir", *extra)

    def predict(self, table: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Canopy share and visible share for a table of features (one 1-D array per name)."""
        a = np.stack([table[n] for n in self.canopy_features], 1)
        b = np.stack([table[n] for n in self.visible_features], 1)
        canopy = self.canopy.predict(a)
        if self.calibration != (0.0, 1.0):
            canopy = _sigmoid(self.calibration[0] + self.calibration[1] * _logit(canopy))
        return canopy, self.visible.predict(b)

    def recalibrate(self, predicted, observed, prior_cells: float = 5.0) -> SatelliteModel:
        """Copy of the model with its canopy share adjusted to a few known cells of a new place.

        ``predicted`` are shares given by this model and ``observed`` the known shares of the same cells.
        Intercept and slope on the logit scale are fitted by maximum likelihood with a ridge penalty
        toward "no change" that is worth about ``prior_cells`` cells. The trees are not touched.
        """
        L, y = _logit(np.asarray(predicted, float)), np.asarray(observed, float)
        if L.shape != y.shape or L.ndim != 1 or L.size == 0:
            raise ValueError("predicted and observed must be 1-D and of the same length")
        X = np.c_[np.ones(L.size), L]
        pen, start = np.array([0.05, 0.4]) * prior_cells, np.array([0.0, 1.0])
        beta = start.copy()
        for _ in range(50):
            p = _sigmoid(X @ beta)
            grad = X.T @ (p - y) + pen * (beta - start)
            hess = (X * np.maximum(p * (1 - p), 1e-4)[:, None]).T @ X + np.diag(pen)
            step = np.linalg.solve(hess, grad)
            beta -= step
            if np.abs(step).max() < 1e-8:
                break
        a0, b0 = self.calibration
        return replace(self, calibration=(float(beta[0] + beta[1] * a0), float(beta[1] * b0)))

    def save(self, folder: Path) -> str:
        """Write LightGBM text files and ``model.json``. Returns the SHA-256 of the whole model."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": 1, "threshold": self.threshold, "visible_threshold": self.visible_threshold,
            "canopy_features": list(self.canopy_features), "visible_features": list(self.visible_features),
            "calibration": list(self.calibration), "info": self.info,
        }  # fmt: skip
        digest = hashlib.sha256()
        for role in ("canopy", "visible"):
            entry = []
            for part in _parts(getattr(self, role)):
                if isinstance(part, LinearShare):
                    entry.append(part.to_dict())
                    continue
                files = []
                for i, b in enumerate(part.boosters):
                    name = f"{role}_share_{i}.txt"
                    text = b.model_to_string()
                    (folder / name).write_text(text, encoding="utf-8")
                    digest.update(text.encode())
                    files.append(name)
                entry.append({"kind": "boosted", "files": files})
            meta[role] = entry
        digest.update(json.dumps(meta, sort_keys=True).encode())
        meta["sha256"] = digest.hexdigest()
        (folder / "model.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        return meta["sha256"]

    @classmethod
    def load(cls, folder: Path = WEIGHTS) -> SatelliteModel:
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        roles = {}
        for role in ("canopy", "visible"):
            parts = []
            for e in meta[role]:
                if e["kind"] == "linear":
                    parts.append(LinearShare.from_dict(e))
                else:
                    boosters = [lgb.Booster(model_str=(folder / f).read_text(encoding="utf-8")) for f in e["files"]]
                    parts.append(BoostedShare(n_seeds=len(boosters), boosters=boosters))
            roles[role] = parts[0] if len(parts) == 1 else Blend(parts)
        return cls(
            roles["canopy"], roles["visible"], tuple(meta["canopy_features"]), tuple(meta["visible_features"]),
            meta["threshold"], meta["visible_threshold"], {**meta["info"], "sha256": meta["sha256"]},
            tuple(meta["calibration"]),
        )  # fmt: skip


def load_model(folder: Path | None = None) -> SatelliteModel:
    """The model shipped with the package, or the one in ``folder``."""
    return SatelliteModel.load(folder or WEIGHTS)


def table_matrix(table: dict[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    return np.stack([table[n] for n in names], 1).astype(np.float32)
