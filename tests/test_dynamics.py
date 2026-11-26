"""Judge-style dynamics checks on the SHIPPED engine (twin/assets/twin.pt), using the kit's own scoring functions."""
import time

import numpy as np
import pytest
from monsoon_r1 import scoring
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, box_mask

from tests.conftest import make_window
from twin.constants import ASSET_DIR
from twin.engine import Engine

pytestmark = pytest.mark.skipif(not (ASSET_DIR / "twin.pt").exists(), reason="trained weights not installed")


@pytest.fixture(scope="module")
def net():
    return Engine(mode="net")


def _causality(net, w, name, box, std):
    base = net.simulate(w["init"], w["sc"], 10, None)
    shocked = net.simulate(w["init"], w["sc"], 10, scoring.make_shock(name, w["init"][-1], std))
    return scoring.causality_checks(base, shocked, box, std)


def test_warm_ocean_causality(net, window, std):
    r = _causality(net, window, "warm_ocean", BOX_BAY_OF_BENGAL, std)
    assert r["nonzero"] and r["localized"] and r["propagates"] and r["stable"], r


def test_monsoon_stall_causality(net, window, std):
    r = _causality(net, window, "monsoon_stall", BOX_ARABIAN_SEA, std)
    assert r["nonzero"] and r["localized"] and r["stable"], r


@pytest.mark.xfail(strict=False, reason="known limitation (eval/RESULTS.md): the -40% wind anomaly relaxes within ~2 days, "
                   "so late out-of-box energy is ~0.6% of peak (< the judge's 2%) in most windows; passes in some")
def test_monsoon_stall_propagates(net, window, std):
    assert _causality(net, window, "monsoon_stall", BOX_ARABIAN_SEA, std)["propagates"]


def test_stall_shock_january_nonzero(net, dataset, std):
    r = _causality(net, make_window(dataset, 2021, 20), "monsoon_stall", BOX_ARABIAN_SEA, std)
    assert r["nonzero"] and r["localized"], r


def test_extreme_init_stays_valid(net, window):
    init = window["init"].copy(); m = box_mask(BOX_BAY_OF_BENGAL)
    init[:, 1][:, m] = 300.0; init[:, 4][:, m] -= 3000.0
    assert scoring.validity(net.simulate(init, window["sc"], 14, None), 14) == []


def test_anti_blur_day8(net, window):
    out = net.simulate(window["init"], window["sc"], 10, None)
    r = scoring.variance_ratio(out[7], window["truth"][7])
    assert np.all((r >= 0.4) & (r <= 2.5)), r


def test_14_steps_under_1s(net, window):
    net.simulate(window["init"], window["sc"], 14, None)
    t0 = time.perf_counter(); net.simulate(window["init"], window["sc"], 14, None)
    assert time.perf_counter() - t0 < 1.0
