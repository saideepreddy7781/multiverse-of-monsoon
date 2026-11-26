import numpy as np
import pytest

from twin.constants import ASSET_DIR, load_norm
from twin.transforms import day_index, to_phys
from train.data import RolloutDataset, split_starts


@pytest.fixture(scope="module")
def rds(dataset):
    clim = np.load(ASSET_DIR / "clim.npy")
    starts = split_starts(dataset, {2019}, 8)
    return RolloutDataset(dataset, starts, 8, clim, load_norm()), starts


def test_day_index_wraps():
    assert day_index(365, 1) == 0 and day_index(1, -1) == 364 and day_index(10, 0) == 9


def test_splits_disjoint(dataset):
    def days(starts, h):
        return {d for i in starts for d in range(i - 2, i + h + 1)}
    a, b = split_starts(dataset, {2019}, 8), split_starts(dataset, {2020}, 8)
    assert len(a) > 300 and len(b) > 300 and not (days(a, 8) & days(b, 8))


def test_item_shapes(rds):
    item = rds[0][0]
    assert item["hist_anom"].shape == (3, 6, 32, 36) and item["target_anom"].shape == (8, 6, 32, 36)
    assert item["clim_seq"].shape == (8, 6, 32, 36) and item["doy_sc_seq"].shape == (8, 2)
    assert item["target_heavy"].shape == (8, 1, 32, 36) and item["static"].shape == (2, 32, 36)


def test_heavy_label_matches_physical(rds, dataset):
    ds_, starts = rds; i = int(starts[5])
    assert np.array_equal(ds_[5]["target_heavy"][:, 0].numpy() > 0.5, dataset.X[i + 1:i + 9, 1] > 10.0)


def test_anomaly_reconstructs_state(rds, dataset):
    ds_, starts = rds; i = int(starts[7]); item = ds_[7]; n = load_norm()
    x = to_phys((item["target_anom"] + item["clim_seq"]).numpy(), n)
    std = np.array([13.5, 7.6, 2.9, 2.4, 619, 20.5])[None, :, None, None]
    assert (np.abs(x - dataset.X[i + 1:i + 9]) / std).max() < 1e-3


def test_vectorised_batch_matches_items(rds, dataset):
    ds_, _ = rds
    ds_.to_device(dataset, load_norm(), "cpu")
    b = ds_.batch(np.array([0, 3, 100]))
    for j, n in enumerate([0, 3, 100]):
        it = ds_[n]
        for k in it:
            assert np.allclose(b[k][j].numpy(), it[k].numpy(), atol=1e-5), k
