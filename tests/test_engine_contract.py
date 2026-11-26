import numpy as np
from monsoon_r1 import scoring


def test_shape_and_dtype(eng, window):
    out = eng.simulate(window["init"], window["sc"], 10, None)
    assert out.shape == (10, 6, 32, 36) and out.dtype == np.float32


def test_validity_14_steps(eng, window):
    assert scoring.validity(eng.simulate(window["init"], window["sc"], 14, None), 14) == []


def test_null_shock_identical(eng, window, std):
    a = eng.simulate(window["init"], window["sc"], 10, None)
    b = eng.simulate(window["init"], window["sc"], 10, np.zeros((6, 32, 36), "f4"))
    assert scoring.null_consistent(a, b, std)


def test_perturbation_changes_output(eng, window, std):
    base = eng.simulate(window["init"], window["sc"], 10, None)
    d = scoring.make_shock("warm_ocean", window["init"][-1], std)
    assert not np.allclose(eng.simulate(window["init"], window["sc"], 10, d), base)


def test_deterministic_repeat(eng, window):
    a = eng.simulate(window["init"], window["sc"], 10, None)
    b = eng.simulate(window["init"], window["sc"], 10, None)
    assert np.array_equal(a, b)


def test_climatology_shape(eng, window):
    assert eng.climatology(window["sc"], 5).shape == (5, 6, 32, 36)


def test_does_not_mutate_inputs(eng, window, std):
    init = window["init"].copy(); d = scoring.make_shock("warm_ocean", init[-1], std); d0 = d.copy()
    eng.simulate(init, window["sc"], 3, d)
    assert np.array_equal(init, window["init"]) and np.array_equal(d, d0)
