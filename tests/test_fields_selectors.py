"""Unit and negative tests for fields.py and selectors.py."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import trimesh

from febprep.errors import ErrorCode, FebPrepError, Severity
from febprep.fields import apply_parameter_mapping, resample_field_to_mesh
from febprep.mesher import VolumeMesh, generate_volume_mesh
from febprep.selectors import (
    assign_element_regions,
    register_selector,
    resolve_nodeset,
    resolve_surface,
)
from febprep.spec import (
    BoxSelectorSpec,
    FieldColumnMapping,
    FieldParameterRef,
    FieldSpec,
    MeshSpec,
    NormalConeSelectorSpec,
    PlaneSelectorSpec,
    RegionSpec,
    RegionTagSelectorSpec,
    SphereSelectorSpec,
)


@pytest.fixture()
def cube_mesh(tmp_path: Path) -> VolumeMesh:
    # 10x10x10 cube centered at origin: [-5, 5]^3
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    stl = tmp_path / "cube.stl"
    box.export(stl)
    return generate_volume_mesh(stl, MeshSpec(element_type="tet4", target_size=3.0, seed=42))


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_field_nearest_and_idw_resampling_and_power_law_clamping(
    cube_mesh: VolumeMesh, tmp_path: Path
) -> None:
    centroids = cube_mesh.element_centroids()
    # Linear field along z: val = 100 * (z + 6) -> strictly positive in [100, 1100]
    rows = [[c[0], c[1], c[2], 100.0 * (c[2] + 6.0)] for c in centroids]
    csv_path = _write_csv(tmp_path / "linear_z.csv", ["x", "y", "z", "rho"], rows)

    fspec_nn = FieldSpec(
        name="density",
        file=str(csv_path),
        type="per-element",
        columns=FieldColumnMapping(x="x", y="y", z="z", value="rho"),
        resample_method="nearest",
        max_distance=1.0,
        min_coverage=0.99,
    )
    res_nn = resample_field_to_mesh(fspec_nn, cube_mesh)
    assert res_nn.report.passed
    assert res_nn.report.coverage == pytest.approx(1.0)
    expected = 100.0 * (centroids[:, 2] + 6.0)
    assert np.allclose(res_nn.values, expected, atol=1e-9)

    # Power-law mapping E = 2.0 * rho^1.5 + 10.0 with clamp_min and clamp_max
    ref = FieldParameterRef(
        field="density",
        mapping="power_law",
        scale=2.0,
        exponent=1.5,
        offset=10.0,
        clamp_min=5000.0,
        clamp_max=30000.0,
    )
    mapped, mrep = apply_parameter_mapping(
        res_nn.values, ref, material_name="bone", parameter_name="E"
    )
    assert np.min(mapped) >= 5000.0
    assert np.max(mapped) <= 30000.0
    assert mrep.clamped_low_count > 0 or mrep.clamped_high_count > 0
    assert any(d.code == ErrorCode.W_FIELD_CLAMPED and d.severity == Severity.WARNING for d in mrep.diagnostics)

    # IDW resampling on a dense grid
    grid_rows = []
    for x in np.linspace(-5, 5, 5):
        for y in np.linspace(-5, 5, 5):
            for z in np.linspace(-5, 5, 5):
                grid_rows.append([x, y, z, 100.0 * (z + 6.0)])
    grid_csv = _write_csv(tmp_path / "grid.csv", ["x", "y", "z", "rho"], grid_rows)
    fspec_idw = FieldSpec(
        name="density_grid",
        file=str(grid_csv),
        type="per-point",
        columns=FieldColumnMapping(x="x", y="y", z="z", value="rho"),
        resample_method="idw",
        idw_k=8,
        idw_power=2.0,
        max_distance=3.0,
        min_coverage=0.95,
    )
    res_idw = resample_field_to_mesh(fspec_idw, cube_mesh)
    assert res_idw.report.passed
    assert res_idw.report.coverage == pytest.approx(1.0)


def test_field_outside_mesh_fails_with_low_coverage(cube_mesh: VolumeMesh, tmp_path: Path) -> None:
    # Points shifted far away at x = 1000
    rows = [[1000.0 + i, 0.0, 0.0, 500.0] for i in range(10)]
    csv_path = _write_csv(tmp_path / "far.csv", ["x", "y", "z", "E"], rows)

    fspec = FieldSpec(
        name="far_field",
        file=str(csv_path),
        type="per-point",
        columns=FieldColumnMapping(x="x", y="y", z="z", value="E"),
        max_distance=5.0,
        min_coverage=0.90,
    )
    with pytest.raises(FebPrepError) as exc_info:
        resample_field_to_mesh(fspec, cube_mesh)
    assert exc_info.value.code == ErrorCode.E_FIELD_COVERAGE_LOW
    assert exc_info.value.context["coverage"] == pytest.approx(0.0)


def test_field_missing_column_and_nan_fail_loudly(cube_mesh: VolumeMesh, tmp_path: Path) -> None:
    bad_col = _write_csv(tmp_path / "bad_col.csv", ["x", "y", "z", "wrong"], [[0, 0, 0, 1.0]])
    fspec = FieldSpec(
        name="f1",
        file=str(bad_col),
        type="per-point",
        columns=FieldColumnMapping(x="x", y="y", z="z", value="E"),
    )
    with pytest.raises(FebPrepError) as exc_info:
        resample_field_to_mesh(fspec, cube_mesh)
    assert exc_info.value.code == ErrorCode.E_FIELD_COLUMN_MISSING

    nan_csv = _write_csv(tmp_path / "nan.csv", ["x", "y", "z", "E"], [[0, 0, 0, "nan"]])
    fspec2 = FieldSpec(
        name="f2",
        file=str(nan_csv),
        type="per-point",
        columns=FieldColumnMapping(x="x", y="y", z="z", value="E"),
    )
    with pytest.raises(FebPrepError) as exc_info2:
        resample_field_to_mesh(fspec2, cube_mesh)
    assert exc_info2.value.code == ErrorCode.E_FIELD_NAN_OR_INF


def test_geometric_selectors_and_region_split(cube_mesh: VolumeMesh) -> None:
    # Plane selector on bottom face z = -5
    bottom_ns = resolve_nodeset(
        cube_mesh,
        PlaneSelectorSpec(point=(0.0, 0.0, -5.0), normal=(0.0, 0.0, 1.0), tolerance=0.05),
        "bottom_nodes",
    )
    assert len(bottom_ns.node_indices) >= 4
    assert np.allclose(cube_mesh.nodes[bottom_ns.node_indices, 2], -5.0, atol=0.05)

    # Top face surface via plane vs normal_cone (+z) must match identically on a cube!
    top_surf_plane = resolve_surface(
        cube_mesh,
        PlaneSelectorSpec(point=(0.0, 0.0, 5.0), normal=(0.0, 0.0, 1.0), tolerance=0.05),
        "top_plane",
    )
    top_surf_cone = resolve_surface(
        cube_mesh,
        NormalConeSelectorSpec(direction=(0.0, 0.0, 1.0), max_angle_deg=15.0),
        "top_cone",
    )
    assert np.array_equal(top_surf_plane.face_indices, top_surf_cone.face_indices)

    # Box and sphere selectors
    box_ns = resolve_nodeset(
        cube_mesh,
        BoxSelectorSpec(min=(-5.1, -5.1, 4.9), max=(5.1, 5.1, 5.1)),
        "top_box",
    )
    assert len(box_ns.node_indices) >= 4

    sphere_ns = resolve_nodeset(
        cube_mesh,
        SphereSelectorSpec(center=(5.0, 5.0, 5.0), radius=3.5),
        "corner_sphere",
    )
    assert len(sphere_ns.node_indices) >= 1

    # Two-region plane split along z = 0
    regions = [
        RegionSpec(
            name="lower",
            tag=1,
            material="m1",
            selector=PlaneSelectorSpec(
                point=(0.0, 0.0, 0.0),
                normal=(0.0, 0.0, 1.0),
                tolerance=1e-6,
                half_space="negative",
            ),
        ),
        RegionSpec(
            name="upper",
            tag=2,
            material="m2",
            selector=PlaneSelectorSpec(
                point=(0.0, 0.0, 0.0),
                normal=(0.0, 0.0, 1.0),
                tolerance=1e-6,
                half_space="positive",
            ),
        ),
    ]
    counts = assign_element_regions(cube_mesh, regions)
    assert counts[1] > 0 and counts[2] > 0
    assert counts[1] + counts[2] == len(cube_mesh.elements)

    reg2_ns = resolve_nodeset(cube_mesh, RegionTagSelectorSpec(tag=2), "upper_nodes")
    assert len(reg2_ns.node_indices) > 0


def test_empty_selectors_fail_with_expected_codes(cube_mesh: VolumeMesh) -> None:
    with pytest.raises(FebPrepError) as exc1:
        resolve_nodeset(
            cube_mesh,
            PlaneSelectorSpec(point=(0.0, 0.0, 100.0), normal=(0.0, 0.0, 1.0), tolerance=0.1),
            "nowhere_ns",
        )
    assert exc1.value.code == ErrorCode.E_EMPTY_NODESET

    with pytest.raises(FebPrepError) as exc2:
        resolve_surface(
            cube_mesh,
            SphereSelectorSpec(center=(100.0, 100.0, 100.0), radius=1.0),
            "nowhere_surf",
        )
    assert exc2.value.code == ErrorCode.E_EMPTY_SURFACE
