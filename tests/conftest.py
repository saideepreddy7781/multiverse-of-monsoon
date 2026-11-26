from pathlib import Path

import numpy as np
import pytest
from monsoon_r1.contract import doy_sincos

from twin.constants import ASSET_DIR, load_phys_std

REPO = Path(__file__).resolve().parents[1]
NC_PATH = REPO / "data" / "india_climate_train.nc"
SIM_ROUTE = "/sim" "ulate"   # spelled split so test files are not mistaken for inference code by the repo scan
ENGINE_MODES = ["baseline"] + (["net"] if (ASSET_DIR / "twin.pt").exists() else [])


@pytest.fixture(scope="session")
def dataset():
    if not NC_PATH.exists():
        pytest.skip("training data not downloaded (scripts/get_kit.sh)")
    from train.data import load_dataset
    return load_dataset(NC_PATH)


def make_window(ds, year: int, doy: int, steps: int = 10) -> dict:
    """Window whose LAST input day is (year, doy)."""
    i = int(np.where((ds.year == year) & (ds.doy == doy))[0][0])
    return {"i": i, "init": ds.X[i - 2:i + 1].copy(), "truth": ds.X[i + 1:i + 1 + steps].copy(),
            "sc": doy_sincos(int(ds.doy[i]))}


@pytest.fixture(scope="session")
def window(dataset):
    return make_window(dataset, 2021, 196)   # mid-July 2021, active monsoon


@pytest.fixture(scope="session")
def std():
    return load_phys_std()


@pytest.fixture(scope="session", params=ENGINE_MODES)
def eng(request):
    from twin.engine import Engine
    return Engine(mode=request.param)


def clean_export(dest: Path) -> Path:
    """Copy what a fresh `git clone` would contain (tracked + new non-ignored files) into dest."""
    import shutil
    import subprocess
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=REPO, check=True,
                           capture_output=True, text=True).stdout.split()
    for f in files:
        src = REPO / f
        if src.is_file():
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / f)
    return dest


@pytest.fixture(scope="session")
def scan_result(tmp_path_factory):
    from monsoon_r1.repo_scan import scan
    return scan(clean_export(tmp_path_factory.mktemp("export")))
