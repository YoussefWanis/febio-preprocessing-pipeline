"""Golden-file, determinism, orientation-fix, mapped-E hand-calc, and tet10 FEBio tests for feb_writer.py."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pytest
import trimesh
from lxml import etree

from febprep.config import load_config
from febprep.feb_writer import write_feb
from febprep.fields import resample_field_to_mesh
from febprep.mesher import VolumeMesh, extract_boundary_faces, flip_tet_orientation, generate_volume_mesh
from febprep.smoke_run import run_febio_smoke
from febprep.spec import (
    BoundaryConditionSpec,
    FieldColumnMapping,
    FieldParameterRef,
    FieldSpec,
    GeometrySpec,
    LoadCurveSpec,
    LoadSpec,
    LogDataSpec,
    MaterialSpec,
    MeshSpec,
    OutputSpec,
    PlaneSelectorSpec,
    RegionSpec,
    SolverSpec,
    Spec,
    TimeStepperSpec,
    UnitsSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REF_STATIC = REPO_ROOT / "templates" / "reference_static.feb"


def _parse_last_node_data_record(log_text: str) -> dict[int, tuple[float, float, float]]:
    """Parse the final Data Record block from an FEBio plain-text .log file."""
    blocks = re.split(r"Data Record #\d+", log_text)
    assert len(blocks) > 1, "No Data Record found in FEBio log output."
    last_block = blocks[-1]
    result: dict[int, tuple[float, float, float]] = {}
    for line in last_block.splitlines():
        s = line.strip()
        if not s or s.startswith("Step") or s.startswith("Time") or s.startswith("Data") or s.startswith("="):
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) == 4:
            try:
                nid = int(parts[0])
                result[nid] = (float(parts[1]), float(parts[2]), float(parts[3]))
            except ValueError:
                break
        elif result:
            break
    return result


def _bar_mesh_from_reference_static() -> VolumeMesh:
    """Build the exact 10x10x20 mm structured tet4 bar from templates/reference_static.feb."""
    tree = etree.parse(str(REF_STATIC))
    root = tree.getroot()
    nodes_list = []
    for n in root.findall("Mesh/Nodes/node"):
        vals = [float(x) for x in (n.text or "").split(",")]
        nodes_list.append(vals)
    elems_list = []
    for e in root.findall("Mesh/Elements/elem"):
        ids = [int(x) - 1 for x in (e.text or "").split(",")]
        elems_list.append(ids)
    nodes = np.asarray(nodes_list, dtype=np.float64)
    elems = np.asarray(elems_list, dtype=np.int64)
    faces = extract_boundary_faces(elems, "tet4")
    return VolumeMesh(
        nodes=nodes,
        elements=elems,
        element_type="tet4",
        surface_faces=faces,
        surface_type="tri3",
    )


def test_golden_structure_and_byte_determinism(tmp_path: Path) -> None:
    mesh = _bar_mesh_from_reference_static()
    spec = Spec(
        version="1.0",
        case_name="golden_bar",
        units=UnitsSpec(length="mm", force="N", mass="tonne", time="s"),
        geometry=GeometrySpec(stl_path="bar.stl"),
        mesh=MeshSpec(element_type="tet4", target_size=5.0),
        materials=[
            MaterialSpec(
                name="Material1",
                type="neo-Hookean",
                parameters={"density": 1e-9, "E": 1000.0, "v": 0.3},
            )
        ],
        regions=[RegionSpec(name="Part1", tag=1, material="Material1")],
        boundary_conditions=[
            BoundaryConditionSpec(
                name="FixedFace",
                type="zero_displacement",
                selector=PlaneSelectorSpec(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), tolerance=0.01),
                dofs=["x", "y", "z"],
            )
        ],
        loads=[
            LoadSpec(
                name="Pressure1",
                type="pressure",
                selector=PlaneSelectorSpec(point=(0.0, 0.0, 20.0), normal=(0.0, 0.0, 1.0), tolerance=0.01),
                magnitude=10.0,
                load_curve=1,
                symmetric_stiffness=True,
                linear=False,
            )
        ],
        load_curves=[LoadCurveSpec(id=1, interpolate="LINEAR", points=[(0.0, 0.0), (1.0, 1.0)])],
        output=OutputSpec(plot_variables=["displacement", "stress"]),
    )

    out1 = tmp_path / "run1.feb"
    out2 = tmp_path / "run2.feb"
    rep1 = write_feb(spec, mesh, REF_STATIC, out1)
    rep2 = write_feb(spec, mesh, REF_STATIC, out2)

    # Byte-identical determinism
    assert out1.read_bytes() == out2.read_bytes()
    assert rep1.inverted_tets_fixed == 0
    assert rep2.node_count == 45
    assert rep2.element_count == 96

    # Golden comparison against reference_static.feb section tags & structure
    ref_root = etree.parse(str(REF_STATIC)).getroot()
    gen_root = etree.parse(str(out1)).getroot()
    assert gen_root.tag == ref_root.tag == "febio_spec"
    assert gen_root.get("version") == ref_root.get("version") == "4.0"
    assert [c.tag for c in gen_root] == [c.tag for c in ref_root]
    assert len(gen_root.findall("Mesh/Nodes/node")) == len(ref_root.findall("Mesh/Nodes/node"))
    assert len(gen_root.findall("Mesh/Elements/elem")) == len(ref_root.findall("Mesh/Elements/elem"))
    assert len(gen_root.findall("Mesh/Surface/tri3")) == len(ref_root.findall("Mesh/Surface/tri3"))


def test_writer_fixes_inverted_tets_and_logs(tmp_path: Path) -> None:
    mesh = _bar_mesh_from_reference_static()
    # Flip first 5 tetrahedra to have negative Jacobians
    mask = np.zeros(len(mesh.elements), dtype=bool)
    mask[:5] = True
    inverted_mesh = VolumeMesh(
        nodes=mesh.nodes.copy(),
        elements=flip_tet_orientation(mesh.elements, mask, "tet4"),
        element_type="tet4",
        surface_faces=mesh.surface_faces.copy(),
        surface_type="tri3",
    )
    spec = Spec(
        version="1.0",
        case_name="flip_test",
        units=UnitsSpec(length="mm", force="N", mass="tonne", time="s"),
        geometry=GeometrySpec(stl_path="bar.stl"),
        mesh=MeshSpec(element_type="tet4", target_size=5.0),
        materials=[MaterialSpec(name="Mat1", type="neo-Hookean", parameters={"E": 1000.0, "v": 0.3})],
        regions=[RegionSpec(name="Part1", tag=1, material="Mat1")],
        boundary_conditions=[
            BoundaryConditionSpec(
                name="Fixed",
                type="zero_displacement",
                selector=PlaneSelectorSpec(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), tolerance=0.01),
                dofs=["x", "y", "z"],
            )
        ],
    )
    out = tmp_path / "fixed.feb"
    rep = write_feb(spec, inverted_mesh, REF_STATIC, out)
    assert rep.inverted_tets_fixed == 5
    assert rep.inverted_tet_sample_ids == [1, 2, 3, 4, 5]


@pytest.mark.integration
def test_heterogeneous_two_half_bar_matches_hand_calculation(tmp_path: Path) -> None:
    """Verify FEBio 4.13 MeshData/ElementData mapped E against exact 1D hand calculation.

    Bar: 10x10x20 mm (z in [0, 20]), isotropic elastic with v=0.0 (zero Poisson coupling):
      - Bottom half (z < 10 mm): E1 = 1000 MPa (L1 = 10 mm)
      - Top half    (z > 10 mm): E2 = 2000 MPa (L2 = 10 mm)
    Uniform tensile traction sigma = +1.0 MPa on z = 20 mm (small strain ~ 1e-3):
      - Analytical u_z(z=10) = sigma * L1 / E1 = 1.0 * 10 / 1000 = 0.010 mm
      - Analytical u_z(z=20) = 0.010 + 1.0 * 10 / 2000           = 0.015 mm
    """
    cfg = load_config()
    mesh = _bar_mesh_from_reference_static()
    centroids = mesh.element_centroids()

    # Write CSV with E1=1000 for z < 10 and E2=2000 for z > 10
    csv_path = tmp_path / "two_half_E.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "z", "E_mpa"])
        for c in centroids:
            e_val = 1000.0 if c[2] < 10.0 else 2000.0
            w.writerow([c[0], c[1], c[2], e_val])

    fspec = FieldSpec(
        name="E_field",
        file=str(csv_path),
        type="per-element",
        columns=FieldColumnMapping(x="x", y="y", z="z", value="E_mpa"),
        units="MPa",
        resample_method="nearest",
        max_distance=1.0,
        min_coverage=1.0,
    )
    resampled = resample_field_to_mesh(fspec, mesh)

    spec = Spec(
        version="1.0",
        case_name="two_half_bar_mapped_E",
        units=UnitsSpec(length="mm", force="N", mass="tonne", time="s"),
        geometry=GeometrySpec(stl_path="bar.stl"),
        mesh=MeshSpec(element_type="tet4", target_size=5.0),
        fields=[fspec],
        materials=[
            MaterialSpec(
                name="HetBar",
                type="isotropic elastic",
                parameters={
                    "E": FieldParameterRef(field="E_field", mapping="identity", clamp_min=10.0),
                    "v": 0.0,
                },
            )
        ],
        regions=[RegionSpec(name="Part1", tag=1, material="HetBar")],
        boundary_conditions=[
            BoundaryConditionSpec(
                name="FixBottom",
                type="zero_displacement",
                selector=PlaneSelectorSpec(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), tolerance=0.01),
                dofs=["x", "y", "z"],
            )
        ],
        loads=[
            LoadSpec(
                name="TopTraction",
                type="traction",
                selector=PlaneSelectorSpec(point=(0.0, 0.0, 20.0), normal=(0.0, 0.0, 1.0), tolerance=0.01),
                vector=(0.0, 0.0, 1.0),
                load_curve=1,
            )
        ],
        load_curves=[LoadCurveSpec(id=1, interpolate="LINEAR", points=[(0.0, 0.0), (1.0, 1.0)])],
        solver=SolverSpec(
            time_steps=2,
            step_size=0.5,
            time_stepper=TimeStepperSpec(dtmin=0.01, dtmax=0.5, max_retries=5, opt_iter=10),
        ),
        output=OutputSpec(
            plot_variables=["displacement", "stress"],
            log_node_data=[LogDataSpec(data="ux;uy;uz", delim=",")],
        ),
    )

    feb_path = tmp_path / "two_half_bar.feb"
    write_feb(spec, mesh, REF_STATIC, feb_path, resampled_fields={"E_field": resampled})

    smoke = run_febio_smoke(
        feb_path,
        executable=cfg.febio.executable,
        pinned_version=cfg.febio.pinned_version,
        timeout_seconds=60,
    )
    assert smoke.normal_termination, f"FEBio failed: {smoke.error_lines}\n{smoke.stdout_tail}"
    assert smoke.febio_version_detected == "4.13.0"

    log_text = Path(smoke.log_path).read_text(encoding="utf-8", errors="replace")
    disp = _parse_last_node_data_record(log_text)

    # Check mid-plane (z=10) and top-plane (z=20) nodal z-displacements
    mid_nodes = [i + 1 for i, p in enumerate(mesh.nodes) if abs(p[2] - 10.0) < 1e-6]
    top_nodes = [i + 1 for i, p in enumerate(mesh.nodes) if abs(p[2] - 20.0) < 1e-6]

    mid_uz = float(np.mean([disp[nid][2] for nid in mid_nodes]))
    top_uz = float(np.mean([disp[nid][2] for nid in top_nodes]))

    assert mid_uz == pytest.approx(0.010, rel=1e-2)
    assert top_uz == pytest.approx(0.015, rel=1e-2)


@pytest.mark.integration
def test_tet10_node_ordering_and_tri6_solve_against_febio(tmp_path: Path) -> None:
    """Verify Gmsh->FEBio tet10/tri6 node ordering solves cleanly and matches 1D bar hand calc."""
    cfg = load_config()
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    box.apply_translation([5.0, 5.0, 5.0])  # [0, 10]^3
    stl = tmp_path / "cube10.stl"
    box.export(stl)

    mesh = generate_volume_mesh(stl, MeshSpec(element_type="tet10", target_size=5.0, seed=42))
    spec = Spec(
        version="1.0",
        case_name="tet10_order_check",
        units=UnitsSpec(length="mm", force="N", mass="tonne", time="s"),
        geometry=GeometrySpec(stl_path=str(stl)),
        mesh=MeshSpec(element_type="tet10", target_size=5.0, seed=42),
        materials=[MaterialSpec(name="Lin", type="isotropic elastic", parameters={"E": 1000.0, "v": 0.0})],
        regions=[RegionSpec(name="Part1", tag=1, material="Lin")],
        boundary_conditions=[
            BoundaryConditionSpec(
                name="FixBot",
                type="zero_displacement",
                selector=PlaneSelectorSpec(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), tolerance=0.05),
                dofs=["x", "y", "z"],
            )
        ],
        loads=[
            LoadSpec(
                name="TopTract",
                type="traction",
                selector=PlaneSelectorSpec(point=(0.0, 0.0, 10.0), normal=(0.0, 0.0, 1.0), tolerance=0.05),
                vector=(0.0, 0.0, 1.0),
                load_curve=1,
            )
        ],
        load_curves=[LoadCurveSpec(id=1, interpolate="LINEAR", points=[(0.0, 0.0), (1.0, 1.0)])],
        solver=SolverSpec(
            time_steps=2,
            step_size=0.5,
            time_stepper=TimeStepperSpec(dtmin=0.01, dtmax=0.5, max_retries=5, opt_iter=10),
        ),
        output=OutputSpec(
            plot_variables=["displacement"],
            log_node_data=[LogDataSpec(data="ux;uy;uz", delim=",")],
        ),
    )

    feb_path = tmp_path / "tet10.feb"
    write_feb(spec, mesh, REF_STATIC, feb_path)
    smoke = run_febio_smoke(feb_path, executable=cfg.febio.executable, pinned_version="4.13.0", timeout_seconds=60)
    assert smoke.normal_termination, f"FEBio tet10 failed: {smoke.error_lines}\n{smoke.stdout_tail}"

    log_text = Path(smoke.log_path).read_text(encoding="utf-8", errors="replace")
    disp = _parse_last_node_data_record(log_text)
    top_nodes = [i + 1 for i, p in enumerate(mesh.nodes) if abs(p[2] - 10.0) < 0.05]
    top_uz = float(np.mean([disp[nid][2] for nid in top_nodes]))
    # Expected u_z = sigma * L / E = 1.0 * 10.0 / 1000.0 = 0.010 mm
    assert top_uz == pytest.approx(0.010, rel=1e-2)
