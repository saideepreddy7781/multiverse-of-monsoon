import json
import numpy as np
import pytest

from twin.constants import ASSET_DIR, load_norm

pytestmark = pytest.mark.skipif(not (ASSET_DIR / "clim.npy").exists(), reason="assets not built")


def test_asset_shapes():
    assert np.load(ASSET_DIR / "clim.npy").shape == (365, 6, 32, 36)
    assert np.load(ASSET_DIR / "static.npy").shape == (2, 32, 36)
    damp = np.load(ASSET_DIR / "damp.npy")
    assert damp.shape == (14, 6, 32, 36)
    assert damp.min() >= 0 and damp.max() <= 1


def test_clim_physical():
    clim = np.load(ASSET_DIR / "clim.npy")
    assert clim[:, 0].min() > 233 and clim[:, 0].max() < 333
    assert clim[:, 1].min() >= 0


def test_norm_tp_is_log_space():
    n = load_norm()
    assert n.mean[1] < 3 and n.std.shape == (6,) and (n.std > 0).all()


def test_stats_copied():
    s = json.loads((ASSET_DIR / "stats.json").read_text())
    assert s["channels"] == ["t2m", "tp", "u10", "v10", "msl", "tcwv"]
