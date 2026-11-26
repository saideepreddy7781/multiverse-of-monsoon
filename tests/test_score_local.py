import numpy as np
import pytest

from eval.score_local import named_windows, score_engine
from twin.engine import Engine


class Persistence:
    model_name = "persistence"

    def simulate(self, init, sc, steps, pert=None):
        last = np.asarray(init, "f4")[-1] + (0 if pert is None else pert)
        return np.repeat(last[None], steps, axis=0)


@pytest.fixture(scope="module")
def wins(dataset):
    return named_windows(dataset)


def test_persistence_engine_scores_zero_rmse(dataset, wins):
    r = score_engine(Persistence(), dataset, wins["windows"], wins["shock"])
    assert r["rmse_pts"] == 0.0
    assert r["gate_passed"] is False


def test_baseline_engine_passes_gate(dataset, wins):
    r = score_engine(Engine(mode="baseline"), dataset, wins["windows"], wins["shock"])
    assert r["gate_passed"] is True
    assert 0 < r["auto_total"] <= 70


def test_null_shock_reported(dataset, wins):
    r = score_engine(Engine(mode="baseline"), dataset, wins["windows"], wins["shock"])
    assert set(r["shocks"]) == {"warm_ocean", "monsoon_stall"}
    assert r["null_ok"] is True


def test_named_windows_are_validation_years(dataset, wins):
    assert len(wins["windows"]) == 5
    assert all(dataset.year[i] in (2020, 2021) for i in wins["windows"])
