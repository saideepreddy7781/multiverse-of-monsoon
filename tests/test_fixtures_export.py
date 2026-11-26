"""Writes the kit's own shock definitions + box masks as a fixture for the dashboard's TypeScript tests,
so the dashboard's shock presets are pinned to exactly what the judge applies."""
import json

import numpy as np
from monsoon_r1 import scoring
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, box_mask

from tests.conftest import REPO

OUT = REPO / "dashboard" / "src" / "__fixtures__" / "shocks.json"


def test_write_shock_fixture(window, std):
    last = window["init"][-1].astype("f4")
    fx = {"last": np.round(last, 4).ravel().tolist(),
          "warm_ocean": scoring.make_shock("warm_ocean", np.round(last, 4), std).ravel().tolist(),
          "monsoon_stall": scoring.make_shock("monsoon_stall", np.round(last, 4), std).ravel().tolist(),
          "mask_bob": box_mask(BOX_BAY_OF_BENGAL).astype(int).ravel().tolist(),
          "mask_as": box_mask(BOX_ARABIAN_SEA).astype(int).ravel().tolist()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fx, separators=(",", ":")))
    assert sum(fx["mask_bob"]) > 0 and any(v != 0 for v in fx["warm_ocean"])
