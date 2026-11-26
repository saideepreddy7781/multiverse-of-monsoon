import numpy as np

from twin.calibration import apply_calibration, identity_calibration

rng = np.random.default_rng(0)
ROLL = rng.normal(0, 1, (10, 6, 32, 36)).astype("f4"); ROLL[:, 1] = np.abs(ROLL[:, 1]) * 5
CLIM = rng.normal(0, 1, (10, 6, 32, 36)).astype("f4"); CLIM[:, 1] = np.abs(CLIM[:, 1]) * 5
P = rng.uniform(0, 1, (10, 32, 36)).astype("f4")


def test_beta_one_tau_high_is_identity():
    assert np.array_equal(apply_calibration(ROLL, CLIM, P, identity_calibration()), ROLL)


def test_beta_zero_is_climatology():
    c = {"beta": [[0.0] * 6] * 14, "tau": [2.0] * 14, "heavy_floor": 10.5}
    assert np.allclose(apply_calibration(ROLL, CLIM, P, c), CLIM)


def test_heavy_floor_applied():
    c = {"beta": [[1.0] * 6] * 14, "tau": [0.5] * 14, "heavy_floor": 10.5}
    out = apply_calibration(ROLL, CLIM, np.ones_like(P), c)
    assert out[:, 1].min() >= 10.5 and np.array_equal(out[:, 0], ROLL[:, 0])


def test_floor_only_where_probable():
    c = {"beta": [[1.0] * 6] * 14, "tau": [0.5] * 14, "heavy_floor": 10.5}
    out = apply_calibration(ROLL, CLIM, P, c)
    low = P <= 0.5
    assert np.array_equal(out[:, 1][low], ROLL[:, 1][low])


def test_does_not_mutate():
    r = ROLL.copy(); apply_calibration(r, CLIM, P, {"beta": [[0.5] * 6] * 14, "tau": [0.1] * 14, "heavy_floor": 10.5})
    assert np.array_equal(r, ROLL)
