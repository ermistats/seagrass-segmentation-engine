import numpy as np
import pytest

from posimap.satellite import validate as va
from posimap.satellite.model import Blend, BoostedShare, LinearShare, MeanShare, SatelliteModel

FAST = {"min_data_in_leaf": 20, "num_threads": 2}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 4))
    y = 1 / (1 + np.exp(-(0.3 + 1.5 * X[:, 0] - 0.8 * X[:, 1])))
    return X, y


def test_linear_recovers_the_coefficients(data):
    X, y = data
    m = LinearShare(l2=1e-6).fit(X, y)
    np.testing.assert_allclose(m.coef / m.scale, [1.5, -0.8, 0, 0], atol=0.03)
    assert np.isfinite(m.predict(np.full((2, 4), np.nan))).all()


def test_mean_uses_weights():
    assert MeanShare().fit(np.zeros((2, 1)), np.array([0.0, 1.0]), np.array([1.0, 3.0])).mean == 0.75


def test_save_and_load_give_the_same_predictions(data, tmp_path):
    X, y = data
    names = ("a", "b", "c", "d")
    canopy = Blend([LinearShare(), BoostedShare(20, 2, FAST)]).fit(X, y)
    visible = BoostedShare(20, 1, FAST).fit(X[:, :2], 1 - y)
    m = SatelliteModel(canopy, visible, names, names[:2], 0.4, 0.5, {"note": "test"})
    sha = m.save(tmp_path)
    assert {p.suffix for p in tmp_path.iterdir()} == {".txt", ".json"}
    back = SatelliteModel.load(tmp_path)
    table = {n: X[:, i].astype(np.float32) for i, n in enumerate(names)}
    for a, b in zip(m.predict(table), back.predict(table)):
        np.testing.assert_allclose(a, b, atol=1e-6)
    assert back.threshold == 0.4 and back.info["sha256"] == sha and back.bands == ("blue", "green", "red", "nir")


def test_recalibration_corrects_a_shift(data, tmp_path):
    X, y = data
    m = SatelliteModel(LinearShare().fit(X, y), MeanShare(0.5), ("a", "b", "c", "d"), ("a",))
    table = {n: X[:, i] for i, n in enumerate("abcd")}
    p, _ = m.predict(table)
    truth = 1 / (1 + np.exp(-(np.log(p / (1 - p)) - 1.2)))
    new = m.recalibrate(p[:60], truth[:60])
    q, _ = new.predict(table)
    assert np.abs(q - truth).mean() < 0.25 * np.abs(p - truth).mean()
    again = new.recalibrate(q[:60], truth[:60])
    assert np.abs(again.predict(table)[0] - truth).mean() <= np.abs(q - truth).mean() + 1e-3
    assert m.calibration == (0.0, 1.0)


def test_binary_metrics_by_hand():
    m = va.binary_metrics([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
    assert m["precision"] == m["recall"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert m["kappa"] == pytest.approx((0.75 - 0.53125) / 0.46875)


def test_share_metrics_by_hand():
    m = va.share_metrics([0, 0.5, 1.0], [0.1, 0.5, 0.9])
    assert m["r2"] == pytest.approx(1 - 0.02 / 0.5) and m["spearman"] == pytest.approx(1)
    assert m["bias"] == pytest.approx(0)


def test_group_bootstrap_is_wider_than_an_independent_one():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(20), 50)
    v = rng.normal(size=20)[g] + rng.normal(scale=0.1, size=1000)
    width = [np.ptp(va.bootstrap(lambda i: {"m": v[i].mean()}, k, 300)["m"]) for k in (g, np.arange(1000))]
    assert width[0] > 3 * width[1]


def lattice():
    c, r = np.meshgrid(np.arange(60), np.arange(40))
    return np.stack([c.ravel() * 10.0 + 5, r.ravel() * 10.0 + 5], 1)


def test_flight_holdout_never_trains_on_photographed_cells():
    xy = lattice()
    flight = (xy[:, 0] > 300).astype(int)
    covered = np.where(xy[:, 0] < 340, 1, 0) | np.where(xy[:, 0] > 260, 2, 0)
    for f, train, test in va.holdout_splits(xy, flight, covered, gap=30.0):
        assert not (train & test).any() and test.sum() == (flight == f).sum()
        assert not (train & ((covered >> f) & 1 == 1)).any()
        d = np.abs(xy[train][:, None, 0] - xy[test][None, ::7, 0]).min()
        assert d > 30.0


def test_blocks_stay_whole_and_cover_everything():
    xy = lattice()
    b = va.blocks(xy[:, 0], xy[:, 1], 150.0)
    seen = np.zeros(len(xy), int)
    for _, train, test in va.block_splits(xy, 150.0, 5):
        assert not set(b[train]) & set(b[test])
        seen += test
    assert (seen == 1).all()


def test_point_groups_link_by_steps():
    g = va.point_groups([0, 90, 180, 1000, 1050], [0, 0, 0, 0, 0], 100.0)
    assert g[0] == g[1] == g[2] != g[3] == g[4]


def test_threshold_takes_the_middle_of_the_plateau():
    assert va.best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.6, 0.9]) == pytest.approx(0.405, abs=0.02)
    with pytest.raises(ValueError):
        va.best_threshold([1, 1], [0.1, 0.2])
