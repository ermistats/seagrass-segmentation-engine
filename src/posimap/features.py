"""The 35 image predictors of the tree model, computed on a 0.25 m RGB image.

With ``L = log(I + 4)`` the logarithm of a band, and all averages taken over water only:

==========  =====  =====================================================================
Group       Count  Predictors
==========  =====  =====================================================================
Colour      15     Gaussian means of L (R, G, B) at sigma 0.3, 1 and 3 m; the log ratios
                   G-B and R-G at the same scales. A log ratio cancels a brightness factor
                   common to both bands (illumination, exposure).
Contrast    16     Distance of L from the local 10th and 90th percentiles in windows of
                   21 and 61 m (R, G, B), and the range between them (R, G). They tell dark
                   canopy beside bright sand from water that is dark everywhere.
Texture     4      Standard deviation of L_G in windows of 1.25, 3.25 and 10.25 m, and the
                   mean absolute high-pass response over 5.25 m. Tufted canopy is rough;
                   deep water is smooth.
==========  =====  =====================================================================

Distance from the shoreline is not a predictor, so results by distance do not follow from the model's input.
"""

from __future__ import annotations

import cv2
import numpy as np

SIGMAS = (1.2, 4, 12)
WINDOWS = (21, 61)
_STEP = 4  # local percentiles are computed on a grid four times coarser (1 m)


def feature_names() -> list[str]:
    names = []
    for s in SIGMAS:
        names += [f"{b}{s}" for b in "RGB"] + [f"GB{s}", f"RG{s}"]
    for b in "RGB":
        for w in WINDOWS:
            names += [f"{b}hi{w}", f"{b}lo{w}"] + ([f"{b}rng{w}"] if b != "B" else [])
    return names + ["sd5", "sd13", "sd41", "hp"]


def _local_percentiles(v: np.ndarray, mask: np.ndarray, win: int, qs) -> list[np.ndarray]:
    """Local percentiles of the masked values in a square window, from a 33-level cumulative histogram.

    Box filters make the cost independent of the window size.
    """
    lo, hi = np.percentile(v[mask], [0.2, 99.8])
    levels = np.linspace(lo, hi, 33)
    step = max(float(levels[1] - levels[0]), 1e-9)
    box = dict(ksize=(win, win), normalize=False, borderType=cv2.BORDER_CONSTANT)
    n = np.maximum(cv2.boxFilter(mask.astype(np.float32), -1, **box), 1)
    out = [np.full(v.shape, hi, np.float32) for _ in qs]
    prev = np.zeros(v.shape, np.float32)
    for t in levels:
        cdf = cv2.boxFilter(((v <= t) & mask).astype(np.float32), -1, **box) / n
        for o, q in zip(out, qs):
            u = (prev < q) & (cdf >= q)
            o[u] = t - step * (cdf[u] - q) / np.maximum(cdf[u] - prev[u], 1e-6)
        prev = cdf
    return out


def compute(rgb: np.ndarray, water: np.ndarray) -> dict[str, np.ndarray]:
    """All predictors as float32 arrays of the image size, in the order of :func:`feature_names`."""
    if water.sum() < 100:
        raise ValueError("fewer than 100 water pixels in the image")
    h, w = water.shape
    wf = water.astype(np.float32)
    L = np.log(rgb.astype(np.float32) + 4)
    out: dict[str, np.ndarray] = {}

    def blur(x, s):
        return cv2.GaussianBlur(x * wf, (0, 0), s) / np.maximum(cv2.GaussianBlur(wf, (0, 0), s), 1e-3)

    fine = None
    for s in SIGMAS:
        r, g, b = (blur(L[..., i], s) for i in range(3))
        fine = fine or (r, g, b)
        out.update({f"R{s}": r, f"G{s}": g, f"B{s}": b, f"GB{s}": g - b, f"RG{s}": r - g})

    size = (max(w // _STEP, 1), max(h // _STEP, 1))
    coarse_mask = cv2.resize(wf, size, interpolation=cv2.INTER_AREA) > 0.5
    if not coarse_mask.any():
        coarse_mask[:] = True
    for band, v in zip("RGB", fine):
        c = cv2.resize(v, size, interpolation=cv2.INTER_AREA)
        for win in WINDOWS:
            p10, p90 = (
                cv2.resize(cv2.GaussianBlur(p, (0, 0), win / 10), (w, h), interpolation=cv2.INTER_LINEAR)
                for p in _local_percentiles(c, coarse_mask, win, (0.1, 0.9))
            )
            out[f"{band}hi{win}"], out[f"{band}lo{win}"] = v - p90, v - p10
            if band != "B":
                out[f"{band}rng{win}"] = p90 - p10

    g = L[..., 1]
    for k in (5, 13, 41):
        m = cv2.blur(g, (k, k))
        out[f"sd{k}"] = np.sqrt(np.maximum(cv2.blur(g * g, (k, k)) - m * m, 0))
    out["hp"] = cv2.blur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 2)), (21, 21))
    return {n: out[n] for n in feature_names()}


def table(rgb: np.ndarray, water: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
    """Predictor matrix (pixels, 35) of the flat pixel numbers ``index`` (default: every water pixel)."""
    f = compute(rgb, water)
    index = np.flatnonzero(water) if index is None else index
    X = np.empty((len(index), len(f)), np.float32)
    for j, n in enumerate(list(f)):
        X[:, j] = f.pop(n).ravel()[index]
    return X
