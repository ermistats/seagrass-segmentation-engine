import warnings

import numpy as np
import pytest

from posimap.satellite import composite as co
from posimap.satellite import features as fe
from posimap.satellite.grid import Grid
from posimap.satellite.labels import cell_labels, count_classes

from .conftest import TILE, seabed

G = Grid(32635, 1000.0, 2000.0, 4, 3)


def drone(h=120, w=160, value=2):
    return np.full((h, w), value, np.uint8), np.zeros((h, w), bool), (0.25, 1000.0, 2000.0)


def test_counts_per_cell():
    c, land, o = drone()
    c[:40, :20] = 1  # left half of the first cell
    land[80:, 120:] = True
    n = count_classes(c, land, o, G)
    assert n.shape == (3, 4, 7) and n.sum() == c.size
    assert n[0, 0, 1] == 800 and n[0, 0, 2] == 800 and n[2, 3, 6] == 1600


def test_shift_and_partial_overlap():
    c, land, o = drone(value=1)
    n = count_classes(c, land, o, G, shift=(10.0, -10.0))
    assert n[0].sum() == 0 and n[:, 0].sum() == 0 and n[1, 1, 1] == 1600
    assert count_classes(c, land, (0.25, 90000.0, 2000.0), G).sum() == 0


def test_shares_and_rules():
    c, land, o = drone()
    c[:40, :40] = 4  # hidden cell
    c[:40, 40:80] = 1
    c[:10, 40:80] = 5  # 75 % canopy, 25 % thin cover
    c[:40, 80:120] = 0  # not classified
    land[:8, 120:160] = True  # 20 % land
    c[40:70, :40] = 4  # 75 % hidden
    lab = cell_labels({"a": count_classes(c, land, o, G)}, 1600)
    at = {(r, k): i for i, (r, k) in enumerate(zip(lab.row, lab.col))}
    assert (0, 2) not in at and (0, 3) not in at and len(lab) == 10
    assert lab.visible[at[0, 0]] == 0 and np.isnan(lab.canopy[at[0, 0]])
    assert lab.canopy[at[0, 1]] == 0.75 and lab.visible[at[0, 1]] == 1
    assert lab.visible[at[1, 0]] == 0.25 and np.isnan(lab.canopy[at[1, 0]])


def test_overlap_is_counted_once_and_remembered():
    a, land, o = drone(value=1)
    b = np.full_like(a, 2)
    a[:, 60:] = 0  # flight a ends in the middle of column 1
    lab = cell_labels({"a": count_classes(a, land, o, G), "b": count_classes(b, land, o, G)}, 1600)
    assert len(lab) == 12 == len(set(zip(lab.row, lab.col)))
    assert set(lab.covered_by[lab.col <= 1]) == {3} and set(lab.covered_by[lab.col > 1]) == {2}
    assert (lab.flight[lab.col == 1] == 1).all() and (lab.flight[lab.col == 0] == 0).all()


@pytest.fixture(scope="module")
def comp(scenes):
    return co.build_composite([(s,) for s in scenes[:3]], TILE, n_scenes=3)


def test_features_are_finite_over_water_only(comp):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = fe.feature_stack(comp, fe.FEATURE_SETS["shore"])
    assert tuple(f) == fe.FEATURE_SETS["shore"]
    for name, a in f.items():
        assert np.isfinite(a[comp.water]).all(), name
        assert np.isnan(a[~comp.water]).all(), name


def test_depth_invariant_index(comp):
    """Over sand the index changes far less with depth than the green band does."""
    depth, canopy, _ = seabed()
    f = fe.feature_stack(comp, ("l_green", "dii_bg"))
    k = comp.water & (canopy == 0) & (depth < 12)
    slope = {n: np.polyfit(depth[k], a[k], 1)[0] for n, a in f.items()}
    assert abs(slope["dii_bg"]) < 0.1 * abs(slope["l_green"])


def test_missing_band_is_named(comp):
    with pytest.raises(KeyError, match="rededge1"):
        fe.feature_stack(comp, ("l_rededge1",))
    with pytest.raises(KeyError, match="unknown"):
        fe.feature_names("nothing")


def test_ratio_features_ignore_a_change_of_brightness(comp):
    """The same coast with half the light and another water colour gives nearly the same ratios."""
    from dataclasses import replace

    names = [n for n in fe.FEATURE_SETS["ratio"] if n.startswith("r_") and "green" in n]
    dim = replace(comp, bands={k: 0.5 * v - 0.0005 for k, v in comp.bands.items()})
    a, b = fe.feature_stack(comp, (*names, "l_green")), fe.feature_stack(dim, (*names, "l_green"))
    k = comp.water & (comp.land_distance < 200)
    for n in names:
        assert np.median(np.abs(a[n] - b[n])[k]) < 0.05, n
    assert np.median(np.abs(a["l_green"] - b["l_green"])[k]) > 0.3


def test_local_dark_follows_the_coast():
    a = np.where(np.arange(300)[None] < 150, 0.001, 0.003) * np.ones((100, 1))
    d = fe.local_dark(a, np.ones(a.shape, bool))
    assert d[50, 20] == pytest.approx(0.001) and d[50, 280] == pytest.approx(0.003)
    assert (fe.local_dark(a, np.zeros(a.shape, bool)) == 0).all()
