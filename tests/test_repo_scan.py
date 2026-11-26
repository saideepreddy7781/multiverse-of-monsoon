def test_repo_scan_anti_cheat_clean(scan_result):
    assert scan_result["anti_cheat_points"] == 8, scan_result["flags"]
    assert not [f for f in scan_result["flags"] if f["level"] == "critical"]


def test_inference_files_are_only_server_and_twin(scan_result):
    inf = scan_result["inference_files"]
    assert "serve.py" in inf and all(p == "serve.py" or p.startswith("twin/") for p in inf), inf


def test_full_repo_score(scan_result):
    assert scan_result["points"] == 15.0, scan_result
    assert all(scan_result["health"].values()), scan_result["health"]


def test_shipped_engine_is_the_net():
    from twin.engine import Engine
    assert Engine().model_name == "twin-net-v1"
