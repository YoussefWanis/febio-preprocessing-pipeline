"""Unit and negative tests for mesher.py and quality.py."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from febprep.errors import ErrorCode, FebPrepError
from febprep.mesher import VolumeMesh, flip_tet_orientation, generate_volume_mesh
from febprep.quality import compute_tet_metrics, evaluate_mesh_quality
from febprep.spec import MeshSpec, QualityThresholdsSpec


def _regular_tet_mesh() -> VolumeMesh:
    # Regular tetrahedron of edge length sqrt(2)
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Check orientation: (v1-v0)x(v2-v0) . (v3-v0) = (1,1,0)x(1,0,1).(0,1,1) = (1,-1,-1).(0,1,1) = -2 -> swap 1,2
    elems = np.array([[0, 2, 1, 3]], dtype=np.int64)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [2, 1, 3]], dtype=np.int64)
    return VolumeMesh(
        nodes=nodes,
        elements=elems,
        element_type="tet4",
        surface_faces=faces,
        surface_type="tri3",
    )


def test_regular_tet_analytic_quality_metrics() -> None:
    mesh = _regular_tet_mesh()
    m = compute_tet_metrics(mesh)
    assert m["signed_volume"][0] == pytest.approx(1.0 / 3.0, rel=1e-9)
    assert m["scaled_jacobian"][0] == pytest.approx(1.0, rel=1e-9)
    assert m["aspect_ratio"][0] == pytest.approx(1.0, rel=1e-9)
    expected_dihedral = math.degrees(math.acos(1.0 / 3.0))
    assert m["min_dihedral_deg"][0] == pytest.approx(expected_dihedral, rel=1e-9)

    rep = evaluate_mesh_quality(mesh, QualityThresholdsSpec())
    assert rep.passed
    assert rep.negative_jacobian_count == 0


def test_inverted_tet_produces_neg_jacobian_and_flip_fixes_it() -> None:
    mesh = _regular_tet_mesh()
    inv_elems = flip_tet_orientation(mesh.elements, np.array([True]), "tet4")
    inv_mesh = VolumeMesh(
        nodes=mesh.nodes,
        elements=inv_elems,
        element_type="tet4",
        surface_faces=mesh.surface_faces,
        surface_type="tri3",
    )
    with pytest.raises(FebPrepError) as exc_info:
        evaluate_mesh_quality(inv_mesh, QualityThresholdsSpec(), raise_on_failure=True)
    assert exc_info.value.code == ErrorCode.E_MESH_NEG_JACOBIAN

    fixed_elems = flip_tet_orientation(inv_mesh.elements, np.array([True]), "tet4")
    fixed_mesh = VolumeMesh(
        nodes=mesh.nodes,
        elements=fixed_elems,
        element_type="tet4",
        surface_faces=mesh.surface_faces,
        surface_type="tri3",
    )
    rep = evaluate_mesh_quality(fixed_mesh, QualityThresholdsSpec())
    assert rep.passed


def test_sliver_tet_fails_quality_thresholds() -> None:
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [1.0, 1.0, 0.05],
        ],
        dtype=np.float64,
    )
    mesh = VolumeMesh(
        nodes=nodes,
        elements=np.array([[0, 1, 2, 3]], dtype=np.int64),
        element_type="tet4",
        surface_faces=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64),
        surface_type="tri3",
    )
    rep = evaluate_mesh_quality(mesh, QualityThresholdsSpec())
    assert not rep.passed
    codes = {d.code for d in rep.diagnostics}
    assert ErrorCode.E_MESH_QUALITY_ASPECT_RATIO in codes
    assert ErrorCode.E_MESH_QUALITY_DIHEDRAL in codes


def test_gmsh_cube_tet4_is_deterministic_and_passes_quality(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    stl = tmp_path / "cube.stl"
    box.export(stl)

    mspec = MeshSpec(element_type="tet4", target_size=3.0, seed=42)
    m1 = generate_volume_mesh(stl, mspec)
    m2 = generate_volume_mesh(stl, mspec)

    assert m1.element_type == "tet4"
    assert m1.surface_type == "tri3"
    assert len(m1.elements) > 20
    assert len(m1.surface_faces) > 20
    assert m1.summary().total_volume == pytest.approx(1000.0, rel=1e-4)

    # Byte-identical determinism
    assert np.array_equal(m1.nodes, m2.nodes)
    assert np.array_equal(m1.elements, m2.elements)
    assert np.array_equal(m1.surface_faces, m2.surface_faces)

    # All boundary surface normals point outward from center (0,0,0)
    centroids = m1.surface_centroids()
    normals = m1.surface_normals()
    assert np.all(np.einsum("ij,ij->i", centroids, normals) > 0.0)

    qrep = evaluate_mesh_quality(m1, mspec.quality_thresholds)
    assert qrep.passed


def test_gmsh_cube_tet10_produces_tri6_and_passes_quality(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    stl = tmp_path / "cube.stl"
    box.export(stl)

    mspec = MeshSpec(element_type="tet10", target_size=5.0, seed=42)
    m = generate_volume_mesh(stl, mspec)
    assert m.elements.shape[1] == 10
    assert m.surface_faces.shape[1] == 6
    assert m.surface_type == "tri6"
    qrep = evaluate_mesh_quality(m, mspec.quality_thresholds)
    assert qrep.passed
