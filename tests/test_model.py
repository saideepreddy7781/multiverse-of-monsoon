import numpy as np
import torch

from twin.features import N_FEATURES, build_features
from twin.model import TwinNet

torch.manual_seed(0)


def _randomise_head(net):
    with torch.no_grad():
        net.head.weight.normal_(0, 0.1); net.head.bias.normal_(0, 0.1)
    return net


def test_output_shapes():
    delta, logit = TwinNet()(torch.randn(2, 29, 32, 36))
    assert delta.shape == (2, 6, 32, 36) and logit.shape == (2, 1, 32, 36)


def test_receptive_field_is_5_cells():
    net = _randomise_head(TwinNet()).eval()
    x0 = torch.randn(1, 29, 32, 36); x1 = x0.clone(); x1[0, 0, 16, 18] += 5.0
    with torch.no_grad():
        d = (net(x1)[0] - net(x0)[0]).abs().sum(1)[0].numpy()
    ii, jj = np.indices((32, 36)); cheb = np.maximum(abs(ii - 16), abs(jj - 18))
    assert d[cheb > 5].max() == 0.0
    assert d[16, 18] > 0 and d[cheb == 5].max() > 0


def test_param_budget():
    assert sum(p.numel() for p in TwinNet().parameters()) < 2_000_000


def test_zero_init_is_persistence():
    delta, _ = TwinNet()(torch.randn(1, 29, 32, 36))
    assert torch.count_nonzero(delta) == 0


def test_feature_channel_count():
    B = 2
    f = build_features(torch.randn(B, 3, 6, 32, 36), torch.randn(B, 2, 32, 36), torch.randn(B, 2),
                       torch.randn(B, 6, 32, 36), torch.linspace(6.5, 37.5, 32))
    assert f.shape == (B, 29, 32, 36) and N_FEATURES == 29


def test_features_are_local():
    """Feature building must not mix cells (it would break the light cone)."""
    B = 1; h = torch.randn(B, 3, 6, 32, 36); s = torch.randn(B, 2, 32, 36); sc = torch.randn(B, 2); c = torch.randn(B, 6, 32, 36)
    lat = torch.linspace(6.5, 37.5, 32)
    h2 = h.clone(); h2[0, 2, 0, 16, 18] += 1
    d = (build_features(h2, s, sc, c, lat) - build_features(h, s, sc, c, lat)).abs().sum(1)[0]
    assert torch.count_nonzero(d) == 1
