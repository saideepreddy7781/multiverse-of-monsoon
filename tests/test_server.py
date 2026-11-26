import numpy as np
from fastapi.testclient import TestClient

import serve

client = TestClient(serve.app)


def test_health_ready():
    r = client.post("/health")
    assert r.status_code == 200 and r.json()["status"] == "ready" and r.json()["model_name"]


def test_simulate_roundtrip(window):
    body = {"init_states": window["init"].tolist(), "doy_sincos": list(window["sc"]), "steps": 10, "perturbation": None}
    r = client.post("/simulate", json=body)
    assert r.status_code == 200
    out = np.asarray(r.json()["rollout"], "f4")
    assert out.shape == (10, 6, 32, 36) and np.isfinite(out).all()
    assert 0 <= r.json()["inference_ms"] < 5000
