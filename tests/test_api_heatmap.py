"""Tests for the Flask API (api/app.py) and force distribution heatmap (api/heatmap.py)."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest

from api.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_api_health_schema_examples_and_ui_serving(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "runs")
    client = app.test_client()

    # Static React UI & Explainer assets served cleanly
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert b"febprep" in r_idx.data
    assert client.get("/explainer").status_code == 200
    assert client.get("/ui/styles.css").status_code == 200
    assert client.get("/ui/src/App.jsx").status_code == 200
    assert client.get("/ui/src/ForceHeatmap.jsx").status_code == 200
    assert client.get("/ui/vendor/react.production.min.js").status_code == 200

    # Health & schema
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.get_json()["febio"]["pinned_version"] == "4.13.0"

    r_s = client.get("/api/schema")
    assert r_s.status_code == 200
    assert "$defs" in r_s.get_json()

    # Examples list
    r_ex = client.get("/api/examples")
    assert r_ex.status_code == 200
    ex_ids = {e["id"] for e in r_ex.get_json()["examples"]}
    assert "thingi10k_linear_z" in ex_ids
    assert "bologna_femur" in ex_ids
    assert "hard_nonlinear_block" in ex_ids


def test_api_validate_spec_and_numerical_tier_guard(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "runs")
    client = app.test_client()

    raw = (REPO_ROOT / "examples" / "thingi10k_linear_z" / "spec.yaml").read_text(encoding="utf-8")

    # Numerical edit: change mesh target_size -> allowed
    num_yaml = raw.replace("target_size: 3.5", "target_size: 3.0")
    r_num = client.post(
        "/api/validate-spec",
        json={"spec_yaml": num_yaml, "base_example": "thingi10k_linear_z"},
    )
    d_num = r_num.get_json()
    assert d_num["valid"] is True
    assert d_num["tier_diff"]["is_numerical_only"] is True

    # Physics edit: change Poisson's ratio v -> blocked when numerical_only=True
    phys_yaml = raw.replace("v: 0.3", "v: 0.35")
    r_phys = client.post(
        "/api/run",
        json={
            "example": "thingi10k_linear_z",
            "spec_yaml": phys_yaml,
            "run_smoke": False,
            "numerical_only": True,
        },
    )
    d_phys = r_phys.get_json()
    assert d_phys["ok"] is False
    assert d_phys["error"]["code"] == "E_SPEC_TIER_VIOLATION"


@pytest.mark.integration
def test_api_run_produces_force_heatmap_with_static_equilibrium(tmp_path: Path) -> None:
    if not (REPO_ROOT / "data" / "thingi10k" / "clean_1.stl").is_file():
        pytest.skip("Thingi10K dataset not downloaded")

    app = create_app(runs_dir=tmp_path / "runs")
    client = app.test_client()

    resp = client.post(
        "/api/run",
        json={
            "example": "thingi10k_linear_z",
            "run_smoke": True,
            "smoke_steps": 2,
            "include_reaction_forces": True,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["manifest"]["status"] == "passed"

    hm = data["force_heatmap"]
    assert hm is not None
    assert hm["has_reactions"] is True
    assert hm["summary"]["total_applied_magnitude"] > 0.0
    assert hm["summary"]["total_reaction_magnitude"] > 0.0
    # Static equilibrium check: |Sigma F_applied + Sigma R_reaction| << |Sigma F_applied|
    rel_err = hm["summary"]["force_balance_residual"] / hm["summary"]["total_applied_magnitude"]
    assert rel_err < 0.02, f"Force balance residual too high: {hm['summary']}"

    # Dedicated force-heatmap endpoint & 2D grids + mapped E grid
    case_name = data["case_name"]
    ts = data["timestamp"]
    r_hm = client.get(f"/api/runs/{case_name}/{ts}/force-heatmap")
    assert r_hm.status_code == 200
    hm2 = r_hm.get_json()
    assert len(hm2["grids"]["applied"]["xz"]["cells"]) > 0
    assert len(hm2["grids"]["reaction"]["xz"]["cells"]) > 0
    assert hm2["grids"]["modulus"] is not None

    # Runs list & detail endpoints
    r_list = client.get("/api/runs")
    assert len(r_list.get_json()["runs"]) == 1
    r_det = client.get(f"/api/runs/{case_name}/{ts}")
    assert r_det.status_code == 200
    assert "force_heatmap.json" in r_det.get_json()["artifacts"]


@pytest.mark.integration
def test_api_run_broken_case_returns_error_code(tmp_path: Path) -> None:
    if not (REPO_ROOT / "data" / "thingi10k" / "broken_open.stl").is_file():
        pytest.skip("Thingi10K dataset not downloaded")

    app = create_app(runs_dir=tmp_path / "runs")
    client = app.test_client()

    resp = client.post(
        "/api/run",
        json={"example": "broken_open_stl", "run_smoke": False},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is False
    assert data["error"]["code"] == "E_STL_NOT_WATERTIGHT"


@pytest.mark.integration
def test_api_run_succeeds_inside_worker_thread(tmp_path: Path) -> None:
    """Regression test for Gmsh signal.signal() main-thread error under threaded Flask."""
    if not (REPO_ROOT / "data" / "thingi10k" / "clean_1.stl").is_file():
        pytest.skip("Thingi10K dataset not downloaded")

    app = create_app(runs_dir=tmp_path / "runs")
    results: dict = {}

    def worker() -> None:
        client = app.test_client()
        resp = client.post(
            "/api/run",
            json={"example": "thingi10k_prescribed", "run_smoke": False},
        )
        results["status_code"] = resp.status_code
        results["json"] = resp.get_json()

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert results.get("status_code") == 200
    assert results["json"]["ok"] is True

