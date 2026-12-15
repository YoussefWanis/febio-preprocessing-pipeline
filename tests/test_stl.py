"""Unit and negative tests for stl_check.py and stl_repair.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from febprep.errors import ErrorCode, FebPrepError, Severity
from febprep.spec import UnitsSpec
from febprep.stl_check import check_stl
from febprep.stl_repair import repair_stl


def _mm_units(stl_scale: float = 1.0) -> UnitsSpec:
    return UnitsSpec(length="mm", force="N", mass="tonne", time="s", stl_scale=stl_scale)


def test_clean_closed_cube_passes_check(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    stl = tmp_path / "cube.stl"
    box.export(stl)

    report = check_stl(stl, _mm_units())
    assert report.passed
    assert report.is_watertight
    assert report.is_manifold
    assert report.component_count == 1
    assert report.degenerate_face_count == 0
    assert report.self_intersection_count == 0
    assert report.volume == pytest.approx(1000.0, rel=1e-6)


def test_open_stl_produces_not_watertight_error(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    # Drop 2 faces on one side to leave a clean open hole
    open_mesh = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-2], process=False)
    stl = tmp_path / "open_cube.stl"
    open_mesh.export(stl)

    report = check_stl(stl, _mm_units())
    assert not report.passed
    codes = {d.code for d in report.diagnostics if d.severity == Severity.ERROR}
    assert ErrorCode.E_STL_NOT_WATERTIGHT in codes

    # Policy 'none' must fail loudly with E_STL_NOT_WATERTIGHT
    with pytest.raises(FebPrepError) as exc_info:
        repair_stl(stl, tmp_path / "out.stl", _mm_units(), policy="none")
    assert exc_info.value.code == ErrorCode.E_STL_NOT_WATERTIGHT


def test_self_intersecting_stl_detected(tmp_path: Path) -> None:
    # Two overlapping boxes merged into one STL -> definite triangle self-intersections
    b1 = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    b2 = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    b2.apply_translation([5.0, 5.0, 5.0])
    combined = trimesh.util.concatenate([b1, b2])
    stl = tmp_path / "self_intersect.stl"
    combined.export(stl)

    report = check_stl(stl, _mm_units(), allow_multiple_components=True)
    assert not report.passed
    assert report.self_intersection_count > 0
    codes = {d.code for d in report.diagnostics}
    assert ErrorCode.E_STL_SELF_INTERSECTING in codes


def test_bbox_plausibility_emits_warning_not_error(tmp_path: Path) -> None:
    # Tiny 0.01 mm cube -> should warn W_STL_BBOX_PLAUSIBILITY, still pass!
    tiny = trimesh.creation.box(extents=[0.01, 0.01, 0.01])
    stl = tmp_path / "tiny.stl"
    tiny.export(stl)

    report = check_stl(stl, _mm_units(), degenerate_area_tol=1e-18)
    assert report.passed
    warnings = [d for d in report.diagnostics if d.severity == Severity.WARNING]
    assert any(w.code == ErrorCode.W_STL_BBOX_PLAUSIBILITY for w in warnings)


def test_conservative_repair_fixes_single_triangle_hole_and_logs(tmp_path: Path) -> None:
    # Subdivided icosphere missing a single small triangle: hole fill changes volume << 2%
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    open_sphere = trimesh.Trimesh(vertices=sphere.vertices, faces=sphere.faces[:-1], process=False)
    in_stl = tmp_path / "open_sphere.stl"
    out_stl = tmp_path / "repaired_sphere.stl"
    open_sphere.export(in_stl)

    report = repair_stl(in_stl, out_stl, _mm_units(), policy="conservative", max_volume_change_pct=2.0)
    assert report.repaired
    assert report.after.passed
    assert report.after.is_watertight
    assert any(a.step == "fill_holes" for a in report.actions)
    assert report.volume_change_pct is not None and report.volume_change_pct < 2.0


def test_conservative_repair_fails_when_volume_drift_exceeds_limit(tmp_path: Path) -> None:
    # Cube missing an entire face triangle (1/12 of faces -> centroid-shifted volume drift ~8-16%)
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    open_box = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=False)
    in_stl = tmp_path / "open_box.stl"
    out_stl = tmp_path / "repaired_box.stl"
    open_box.export(in_stl)

    with pytest.raises(FebPrepError) as exc_info:
        repair_stl(in_stl, out_stl, _mm_units(), policy="conservative", max_volume_change_pct=0.5)
    assert exc_info.value.code == ErrorCode.E_STL_REPAIR_VOL_DRIFT
