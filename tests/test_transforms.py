import numpy as np
from monsoon_r1.contract import doy_sincos

from twin.constants import Norm
from twin.transforms import clim_window, doy_from_sincos, to_model, to_phys

NORM = Norm(mean=np.array([292.0, 0.9, 0.9, 0.2, 101122.0, 30.0], "f4"),
            std=np.array([13.5, 1.1, 2.9, 2.4, 619.0, 20.5], "f4"))


def _state(rng, lead=(3,)):
    x = np.empty(lead + (6, 32, 36), "f4")
    x[..., 0, :, :] = rng.uniform(260, 315, x[..., 0, :, :].shape)
    x[..., 1, :, :] = rng.gamma(0.6, 6.0, x[..., 1, :, :].shape)
    x[..., 2, :, :] = rng.normal(0, 4, x[..., 2, :, :].shape)
    x[..., 3, :, :] = rng.normal(0, 3, x[..., 3, :, :].shape)
    x[..., 4, :, :] = rng.normal(101000, 600, x[..., 4, :, :].shape)
    x[..., 5, :, :] = rng.uniform(2, 70, x[..., 5, :, :].shape)
    return x


def test_roundtrip_phys_model():
    x = _state(np.random.default_rng(0))
    assert np.allclose(to_phys(to_model(x, NORM), NORM), x, rtol=1e-4, atol=1e-2)


def test_to_phys_rain_nonneg():
    z = np.full((6, 32, 36), -50.0, "f4")
    assert to_phys(z, NORM)[1].min() >= 0


def test_doy_from_sincos_all_days():
    assert [doy_from_sincos(*doy_sincos(d)) for d in range(1, 366)] == list(range(1, 366))


def test_doy_366_maps_to_day_1_neighbourhood():
    assert doy_from_sincos(*doy_sincos(366)) in (1, 365)


def test_clim_wraps_year_end():
    clim = np.broadcast_to(np.arange(365, dtype="f4")[:, None, None, None], (365, 6, 32, 36))
    w = clim_window(clim, 364, 3)
    assert w.shape == (3, 6, 32, 36)
    assert [float(w[k, 0, 0, 0]) for k in range(3)] == [364.0, 0.0, 1.0]
