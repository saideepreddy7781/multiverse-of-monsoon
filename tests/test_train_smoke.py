import numpy as np
import torch

from tests.conftest import NC_PATH
from train.train import TrainCfg, train_model


def test_smoke_two_epochs(dataset, tmp_path):
    out = tmp_path / "t.pt"
    hist = train_model(TrainCfg(nc=NC_PATH, years={2019}, val_years={2020}, epochs=2, max_horizon=2, width=16,
                                out=out, device="cpu", max_batches=20))
    assert all(np.isfinite(hist["train_loss"])) and len(hist["val_rmse"]) == 2
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    ck = torch.load(out, weights_only=False)
    assert out.stat().st_size > 1024 and ck["meta"] == {"in_ch": 29, "width": 16, "n_blocks": 3}
