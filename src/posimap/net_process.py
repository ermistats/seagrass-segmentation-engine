"""Runs the network in a process of its own. This module does not import PyTorch."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def predict_isolated(weights: str | Path, rgb: np.ndarray, **options) -> np.ndarray:
    """Class probabilities (H, W, 6) of an image from :func:`posimap.net.predict`, run in another process.

    PyTorch and LightGBM each bring a copy of the OpenMP runtime. On macOS two copies in one process end in
    a crash, so the package never loads both. The process also returns the network's memory when it ends.
    """
    with tempfile.TemporaryDirectory(prefix="posimap_") as tmp:
        a, b = Path(tmp) / "rgb.npy", Path(tmp) / "prob.npy"
        np.save(a, rgb)
        cmd = [sys.executable, "-m", "posimap.net", str(weights), str(a), str(b), json.dumps(options)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("the network failed: " + (r.stderr.strip().splitlines() or ["no message"])[-1])
        return np.load(b).astype(np.float32) / 255
