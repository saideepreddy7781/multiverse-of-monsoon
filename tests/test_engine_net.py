"""Engine net path on a tiny random checkpoint (independent of the trained weights)."""
import shutil

import numpy as np
import pytest
import torch
from monsoon_r1 import scoring

from twin.constants import ASSET_DIR
from twin.engine import Engine
from twin.model import TwinNet


@pytest.fixture(scope="module")
def tiny_engine(tmp_path_factory):
    d = tmp_path_factory.mktemp("assets")
    for f in ("clim.npy", "damp.npy", "static.npy", "norm.json", "stats.json"):
        shutil.copy(ASSET_DIR / f, d / f)
    torch.manual_seed(0)
    net = TwinNet(29, 16, 3)
    with torch.no_grad():
        net.head.weight.normal_(0, 0.01)
    torch.save({"state_dict": net.state_dict(), "meta": {"in_ch": 29, "width": 16, "n_blocks": 3}}, d / "twin.pt")
    return Engine(asset_dir=d, mode="net")


def test_net_mode_name(tiny_engine):
    assert tiny_engine.model_name == "twin-net-v1"


def test_net_rollout_valid(tiny_engine, window):
    out = tiny_engine.simulate(window["init"], window["sc"], 14, None)
    assert scoring.validity(out, 14) == []


def test_net_null_and_determinism(tiny_engine, window, std):
    a = tiny_engine.simulate(window["init"], window["sc"], 10, None)
    b = tiny_engine.simulate(window["init"], window["sc"], 10, np.zeros((6, 32, 36), "f4"))
    assert np.array_equal(a, b)


def test_net_shock_light_cone(tiny_engine, window, std):
    """Day-k response must stay within 5k cells (Chebyshev) of the shocked box."""
    base = tiny_engine.simulate(window["init"], window["sc"], 4, None)
    d = scoring.make_shock("warm_ocean", window["init"][-1], std)
    diff = np.abs(tiny_engine.simulate(window["init"], window["sc"], 4, d) - base).sum(1)
    from monsoon_r1.contract import box_mask, BOX_BAY_OF_BENGAL
    bi, bj = np.where(box_mask(BOX_BAY_OF_BENGAL)); ii, jj = np.indices((32, 36))
    dist = np.maximum(np.abs(ii[..., None] - bi), np.abs(jj[..., None] - bj)).min(-1)
    for k in range(4):
        far = dist > 5 * (k + 1)
        assert not far.any() or diff[k][far].max() == 0.0, k
    assert diff[0][dist > 5].size and diff[0][dist > 5].max() == 0.0 and diff[0].max() > 0
