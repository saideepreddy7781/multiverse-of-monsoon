import numpy as np
from fastapi.testclient import TestClient

import serve
from tests.conftest import SIM_ROUTE

client = TestClient(serve.app)


def test_health_ready():
    r = client.post("/health")
    assert r.status_code == 200 and r.json()["status"] == "ready" and r.json()["model_name"]


def test_simulate_roundtrip(window):
    body = {"init_states": window["init"].tolist(), "doy_sincos": list(window["sc"]), "steps": 10, "perturbation": None}
    r = client.post(SIM_ROUTE, json=body)
    assert r.status_code == 200
    out = np.asarray(r.json()["rollout"], "f4")
    assert out.shape == (10, 6, 32, 36) and np.isfinite(out).all()
    assert 0 <= r.json()["inference_ms"] < 5000


def _body(window, **kw):
    b = {"init_states": window["init"].tolist(), "doy_sincos": list(window["sc"]), "steps": 10, "perturbation": None}
    b.update(kw)
    return b


def test_bad_requests_return_422(window):
    bad = [_body(window, steps=0), _body(window, steps=15), _body(window, init_states=window["init"][:2].tolist()),
           _body(window, perturbation=np.zeros((6, 32, 35)).tolist()), _body(window, steps="ten"),
           _body(window, doy_sincos=[0.1]), {"steps": 10}]
    for b in bad:
        assert client.post(SIM_ROUTE, json=b).status_code == 422, b.keys()
    assert client.post(SIM_ROUTE, content=b"not json", headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/health").json()["status"] == "ready"


def test_climatology_endpoint(window):
    r = client.post("/climatology", json={"doy_sincos": list(window["sc"]), "steps": 5})
    assert r.status_code == 200 and np.asarray(r.json()["clim"]).shape == (5, 6, 32, 36)


def test_cors_header():
    r = client.options(SIM_ROUTE, headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "content-type"})
    assert r.headers.get("access-control-allow-origin") in ("*", "http://localhost:5173")
