"""Unit tests for spec.py, config.py, and errors.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from febprep.config import load_config
from febprep.errors import ErrorCode, FebPrepError
from febprep.spec import (
    Spec,
    assert_numerical_only_edit,
    diff_spec_tiers,
    export_spec_json_schema,
    load_spec,
)


def minimal_valid_spec_dict() -> dict:
    return {
        "version": "1.0",
        "case_name": "cube_test",
        "units": {"length": "mm", "force": "N", "mass": "tonne", "time": "s"},
        "geometry": {"stl_path": "cube.stl"},
        "mesh": {"element_type": "tet4", "target_size": 2.0},
        "materials": [
            {
                "name": "bone",
                "type": "neo-Hookean",
                "parameters": {"E": 1000.0, "v": 0.3},
            }
        ],
        "regions": [{"name": "body", "tag": 1, "material": "bone"}],
        "boundary_conditions": [
            {
                "name": "fix_bottom",
                "type": "zero_displacement",
                "selector": {
                    "type": "plane",
                    "point": [0.0, 0.0, 0.0],
                    "normal": [0.0, 0.0, 1.0],
                    "tolerance": 0.1,
                },
                "dofs": ["x", "y", "z"],
            }
        ],
        "loads": [
            {
                "name": "top_pressure",
                "type": "pressure",
                "selector": {
                    "type": "plane",
                    "point": [0.0, 0.0, 10.0],
                    "normal": [0.0, 0.0, 1.0],
                    "tolerance": 0.1,
                },
                "magnitude": 1.0,
                "load_curve": 1,
            }
        ],
        "load_curves": [
            {"id": 1, "interpolate": "LINEAR", "points": [[0.0, 0.0], [1.0, 1.0]]}
        ],
    }


def test_config_loads_pinned_febio_413() -> None:
    cfg = load_config()
    assert cfg.febio.pinned_version == "4.13.0"
    assert cfg.febio.executable.endswith("febio4.exe")


def test_valid_spec_roundtrip(tmp_path: Path) -> None:
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(minimal_valid_spec_dict()), encoding="utf-8")
    spec = load_spec(spec_path)
    assert spec.case_name == "cube_test"
    assert spec.units.stress_unit_name() == "MPa"
    assert spec.units.stress_to_mpa() == pytest.approx(1.0)
    assert spec.units.length_to_mm() == pytest.approx(1.0)


def test_missing_units_fails_loudly(tmp_path: Path) -> None:
    data = minimal_valid_spec_dict()
    del data["units"]
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(FebPrepError) as exc_info:
        load_spec(spec_path)
    assert exc_info.value.code == ErrorCode.E_UNITS_MISSING


def test_inconsistent_units_fails_loudly(tmp_path: Path) -> None:
    data = minimal_valid_spec_dict()
    # mm + N + kg + s is inconsistent (1 kg * 1 mm / s^2 = 1 mN != 1 N)
    data["units"] = {"length": "mm", "force": "N", "mass": "kg", "time": "s"}
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(FebPrepError) as exc_info:
        load_spec(spec_path)
    assert exc_info.value.code == ErrorCode.E_UNITS_INCONSISTENT


def test_unknown_material_or_loadcurve_ref_fails(tmp_path: Path) -> None:
    data = minimal_valid_spec_dict()
    data["regions"][0]["material"] = "does_not_exist"
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(FebPrepError) as exc_info:
        load_spec(spec_path)
    assert exc_info.value.code == ErrorCode.E_SPEC_INVALID


def test_json_schema_exposes_tier_metadata() -> None:
    schema = export_spec_json_schema()
    defs = schema["$defs"]
    assert defs["MeshSpec"]["properties"]["target_size"]["tier"] == "numerical"
    assert defs["SolverSpec"]["properties"]["step_size"]["tier"] == "numerical"
    assert defs["UnitsSpec"]["properties"]["length"]["tier"] == "physics"
    assert defs["MaterialSpec"]["properties"]["type"]["tier"] == "physics"
    assert defs["GeometrySpec"]["properties"]["stl_path"]["tier"] == "physics"
    assert defs["GeometrySpec"]["properties"]["repair_policy"]["tier"] == "numerical"


def test_tier_diff_allows_numerical_and_blocks_physics() -> None:
    base = Spec.model_validate(minimal_valid_spec_dict())

    num_data = minimal_valid_spec_dict()
    num_data["mesh"]["target_size"] = 1.5
    num_data["solver"] = {"time_steps": 20, "step_size": 0.05}
    num_spec = Spec.model_validate(num_data)

    diff = assert_numerical_only_edit(base, num_spec)
    assert diff.is_numerical_only
    changed_paths = {c.path for c in diff.numerical_changes}
    assert "mesh.target_size" in changed_paths
    assert "solver.time_steps" in changed_paths

    phys_data = minimal_valid_spec_dict()
    phys_data["materials"][0]["parameters"]["E"] = 2000.0
    phys_spec = Spec.model_validate(phys_data)

    diff_p = diff_spec_tiers(base, phys_spec)
    assert not diff_p.is_numerical_only
    with pytest.raises(FebPrepError) as exc_info:
        assert_numerical_only_edit(base, phys_spec)
    assert exc_info.value.code == ErrorCode.E_SPEC_TIER_VIOLATION
