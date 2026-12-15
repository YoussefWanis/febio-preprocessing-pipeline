"""End-to-end pipeline, manifest, and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import trimesh
import yaml

from febprep.cli import main
from febprep.errors import ErrorCode, FebPrepError
from febprep.pipeline import run_pipeline


def _make_cube_case(tmp_path: Path, *, open_stl: bool = False) -> Path:
    box = trimesh.creation.box(extents=[10.0, 10.0, 20.0])
    box.apply_translation([5.0, 5.0, 10.0])  # x,y in [0,10], z in [0,20]
    if open_stl:
        box = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-2], process=False)
    stl_path = tmp_path / "bar.stl"
    box.export(stl_path)

    spec_dict = {
        "version": "1.0",
        "case_name": "cli_bar",
        "units": {"length": "mm", "force": "N", "mass": "tonne", "time": "s"},
        "geometry": {"stl_path": str(stl_path), "repair_policy": "none" if open_stl else "conservative"},
        "mesh": {"element_type": "tet4", "target_size": 4.0, "seed": 42},
        "materials": [
            {"name": "Rubber", "type": "neo-Hookean", "parameters": {"density": 1e-9, "E": 1000.0, "v": 0.3}}
        ],
        "regions": [{"name": "Part1", "tag": 1, "material": "Rubber"}],
        "boundary_conditions": [
            {
                "name": "FixBottom",
                "type": "zero_displacement",
                "selector": {"type": "plane", "point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "tolerance": 0.05},
                "dofs": ["x", "y", "z"],
            }
        ],
        "loads": [
            {
                "name": "TopPressure",
                "type": "pressure",
                "selector": {"type": "plane", "point": [0.0, 0.0, 20.0], "normal": [0.0, 0.0, 1.0], "tolerance": 0.05},
                "magnitude": 5.0,
                "load_curve": 1,
            }
        ],
        "load_curves": [{"id": 1, "interpolate": "LINEAR", "points": [[0.0, 0.0], [1.0, 1.0]]}],
        "solver": {"time_steps": 4, "step_size": 0.25, "time_stepper": {"dtmin": 0.01, "dtmax": 0.25}},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    return spec_path


@pytest.mark.integration
def test_pipeline_end_to_end_with_smoke_and_manifest(tmp_path: Path) -> None:
    spec_path = _make_cube_case(tmp_path)
    out_base = tmp_path / "runs" / "cli_bar"

    m1 = run_pipeline(spec_path, out_base=out_base, run_smoke=True, smoke_steps=2, timestamp="run_a")
    m2 = run_pipeline(spec_path, out_base=out_base, run_smoke=False, timestamp="run_b")

    assert m1.status == "passed"
    assert m1.validation is not None and m1.validation.passed
    assert m1.smoke_run is not None and m1.smoke_run.normal_termination
    assert m1.tool_versions["febio"] == "4.13.0"

    run_a = Path(m1.run_dir)
    run_b = Path(m2.run_dir)
    for fname in ("spec.yaml", "repaired.stl", "mesh.vtu", "cli_bar.feb", "validation.json", "manifest.json", "cli_bar_smoke.log"):
        assert (run_a / fname).is_file(), f"Missing artifact: {fname}"

    # Byte-identical .feb across runs
    assert (run_a / "cli_bar.feb").read_bytes() == (run_b / "cli_bar.feb").read_bytes()
    assert m1.file_hashes_sha256["cli_bar.feb"] == m2.file_hashes_sha256["cli_bar.feb"]


def test_pipeline_writes_failure_manifest_on_open_stl(tmp_path: Path) -> None:
    spec_path = _make_cube_case(tmp_path, open_stl=True)
    out_base = tmp_path / "runs" / "broken_bar"
    with pytest.raises(FebPrepError) as exc_info:
        run_pipeline(spec_path, out_base=out_base, run_smoke=False, timestamp="fail_run")
    assert exc_info.value.code == ErrorCode.E_STL_NOT_WATERTIGHT

    manifest_file = out_base / "fail_run" / "manifest.json"
    assert manifest_file.is_file()
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert data["status"] == "failed"
    assert any(d["code"] == "E_STL_NOT_WATERTIGHT" for d in data["diagnostics"])


def test_cli_schema_and_stage_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["schema"])
    assert rc == 0
    schema = json.loads(capsys.readouterr().out)
    assert "$defs" in schema

    spec_path = _make_cube_case(tmp_path)
    out_base = tmp_path / "cli_out"
    rc_run = main(["run", str(spec_path), "--out", str(out_base), "--no-smoke"])
    assert rc_run == 0
    out_manifest = json.loads(capsys.readouterr().out)
    assert out_manifest["status"] == "passed"
