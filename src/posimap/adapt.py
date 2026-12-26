r"""Correcting a model for a new scene with a few labelled spots.

The base model gives probabilities :math:`p_0(x)`. A linear correction is fitted on the new discs only:

.. math::  p(x) \propto \exp( A \log p_0(x) + B z(x) + c )

with :math:`z` the standardised predictors of the scene. The prior is "the base model is right":
:math:`A \sim N(I, 1/\lambda_A)`, :math:`B, c \sim N(0, 1/\lambda_B)`. With no labels the result equals the
base model; every disc moves it only as far as its evidence goes. The loss is convex, so the answer does not
depend on a starting point, and it is found in well under a second.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class Correction:
    A: np.ndarray  # (K, K)
    B: np.ndarray  # (K, F)
    c: np.ndarray  # (K,)
    mean: np.ndarray  # (F,)
    scale: np.ndarray  # (F,)

    def apply(self, prob: np.ndarray, X: np.ndarray, chunk: int = 500_000) -> np.ndarray:
        out = np.empty(prob.shape, np.float32)
        for a in range(0, len(prob), chunk):
            q = slice(a, a + chunk)
            z = _logits(self.A, self.B, self.c, _logp(prob[q]), _standardise(X[q], self.mean, self.scale))
            out[q] = _softmax(z)
        return out


def _logp(p):
    return np.log(np.clip(p, 1e-4, 1)).astype(np.float64)


def _standardise(X, mean, scale):
    return np.clip((X - mean) / scale, -4, 4)


def _logits(A, B, c, lp, Z):
    return lp @ A.T + Z @ B.T + c


def _softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit(
    prob: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    disc: np.ndarray,
    background: np.ndarray,
    *,
    lam_a: float = 60.0,
    lam_b: float = 15.0,
) -> Correction:
    """Fit on labelled pixels: base probabilities, predictors, class codes 1..K and disc numbers.

    ``background`` holds predictors of random water pixels of the scene and sets the standardisation. Every
    disc has the same total weight whatever its size, because its pixels are not independent.
    """
    q25, mean, q75 = np.percentile(background, [16, 50, 84], axis=0)
    scale = np.maximum((q75 - q25) / 2, 1e-3)
    lp, Z = _logp(prob), _standardise(X, mean, scale)
    n, k, f = len(y), prob.shape[1], X.shape[1]
    _, inv = np.unique(disc, return_inverse=True)
    w = 1 / np.bincount(inv)[inv]
    Y = np.zeros((n, k))
    Y[np.arange(n), y.astype(int) - 1] = 1
    eye = np.eye(k)

    def split(v):
        return v[: k * k].reshape(k, k), v[k * k : k * (k + f)].reshape(k, f), v[k * (k + f) :]

    def loss(v):
        A, B, c = split(v)
        z = _logits(A, B, c, lp, Z)
        m = z.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(z - m).sum(1))
        r = (np.exp(z - lse[:, None]) - Y) * w[:, None]
        value = (w * (lse - (z * Y).sum(1))).sum()
        value += lam_a / 2 * ((A - eye) ** 2).sum() + lam_b / 2 * ((B**2).sum() + (c**2).sum())
        grad = (r.T @ lp + lam_a * (A - eye), r.T @ Z + lam_b * B, r.sum(0) + lam_b * c)
        return value, np.concatenate([q.ravel() for q in grad])

    start = np.concatenate([eye.ravel(), np.zeros(k * f + k)])
    A, B, c = split(minimize(loss, start, jac=True, method="L-BFGS-B", options=dict(maxiter=200)).x)
    return Correction(A, B, c, mean, scale)


def suggest(
    prob: np.ndarray,
    water: np.ndarray,
    n: int = 10,
    *,
    cell: int = 40,
    taken: np.ndarray | None = None,
    reach: int = 240,
) -> np.ndarray:
    """Places (column, row) worth checking: uncertain, and spread out.

    The image is cut into cells of ``cell`` pixels (10 m). A cell scores by its mean entropy. Cells are taken
    greedily; each choice lowers the score of cells near it and near ``taken`` places, over ``reach`` pixels.
    """
    h, w = water.shape
    H, W = h // cell, w // cell
    e = -(np.clip(prob, 1e-6, 1) * np.log(np.clip(prob, 1e-6, 1))).sum(2) * water

    def pool(a):
        return a[: H * cell, : W * cell].reshape(H, cell, W, cell).mean((1, 3))

    seen = pool(water.astype(np.float32))
    score = np.where(seen > 0.8, pool(e.astype(np.float32)) / np.maximum(seen, 1e-3), 0)
    yy, xx = np.mgrid[0:H, 0:W] * cell + cell / 2

    def fade(cx, cy):
        return 1 - np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (reach / 2) ** 2))

    for cx, cy in np.asarray(taken if taken is not None else [], float).reshape(-1, 2):
        score = score * fade(cx, cy)
    out = []
    for _ in range(n):
        r, c = np.unravel_index(score.argmax(), score.shape)
        if score[r, c] <= 0:
            break
        out.append((xx[r, c], yy[r, c]))
        score = score * fade(*out[-1])
    return np.array(out).reshape(-1, 2)
