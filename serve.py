"""Multiverse of Monsoon -- Climate Digital Twin server.

    python serve.py --port 8000

Offline, CPU-only. Loads the engine once at import (weights in twin/assets/), then serves:
  POST /health    -> {"status": "ready", "model_name": ...}
  POST /simulate  -> {"rollout": [steps, 6, 32, 36], "inference_ms": float}
  POST /climatology -> {"clim": [steps, 6, 32, 36]}   (smoothed day-of-year mean, for the dashboard's anomaly views)
All arrays are plain nested JSON lists in physical units (K, mm/day, m/s, m/s, Pa, kg/m2).
"""
import argparse
import time

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from twin.engine import Engine

ENGINE = Engine()
_WARM = np.repeat(ENGINE.clim[:1][None], 3, axis=0)[:, 0]
ENGINE.simulate(_WARM, [0.0, 1.0], 2, None)   # warm-up: cold-start cost is paid before /health says ready

app = FastAPI(title="Multiverse of Monsoon Digital Twin")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["POST", "OPTIONS"], allow_headers=["*"])


def _arr(x):
    """Nested lists (the contract) or {'b64': ..., 'shape': [...]} (tolerated)."""
    if isinstance(x, dict):
        import base64
        return np.frombuffer(base64.b64decode(x["b64"]), dtype="<f4").reshape(x["shape"]).astype("f4")
    return np.asarray(x, dtype="f4")


@app.post("/health")
def health():
    return {"status": "ready", "model_name": ENGINE.model_name}


@app.post("/simulate")
async def simulate_endpoint(request: Request):
    t0 = time.perf_counter()
    try:
        body = await request.json()
        init = _arr(body["init_states"])
        pert = None if body.get("perturbation") is None else _arr(body["perturbation"])
        out = ENGINE.simulate(init, body["doy_sincos"], int(body["steps"]), pert)
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=f"bad request: {type(e).__name__}: {str(e)[:200]}")
    return {"rollout": out.tolist(), "inference_ms": (time.perf_counter() - t0) * 1000.0}


@app.post("/climatology")
async def climatology_endpoint(request: Request):
    try:
        body = await request.json()
        clim = ENGINE.climatology(body["doy_sincos"], int(body["steps"]))
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=f"bad request: {type(e).__name__}: {str(e)[:200]}")
    return {"clim": clim.tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="0.0.0.0", port=ap.parse_args().port, log_level="warning")
