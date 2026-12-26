"""The refactored predictors must equal those of the program that made the published Samos map."""

import json
from pathlib import Path

import numpy as np

from posimap import features

GOLD = Path(__file__).parent / "data" / "features_golden.npz"


def test_equal_to_published_program():
    z = np.load(GOLD)
    f = features.compute(z["rgb"], z["water"])
    assert list(f) == json.loads(str(z["names"]))
    for j, n in enumerate(f):
        np.testing.assert_allclose(f[n][z["water"]][::7], z["X"][:, j], rtol=0, atol=2e-5, err_msg=n)


def test_log_ratios_ignore_brightness():
    z = np.load(GOLD)
    rgb = np.clip(z["rgb"].astype(np.float32), 40, 120)
    a, b = features.compute(rgb, z["water"]), features.compute(rgb * 2 + 4, z["water"])
    for n in ("GB4", "RG4", "Ghi21", "Glo61", "sd13"):
        assert np.abs(a[n] - b[n])[z["water"]].max() < 2e-3, n
