"""Static validation of FEBio 4.0 .feb files returning stable machine-readable error codes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from lxml import etree
from pydantic import BaseModel, Field

from febprep.config import ValidationDefaults
from febprep.errors import Diagnostic, ErrorCode, Severity
from febprep.fields import FieldResampleReport
from febprep.spec import UnitsSpec

_EXPECTED_SURF_FOR_ELEM: dict[str, set[str]] = {
    "tet4": {"tri3"},
    "tet10": {"tri6"},
    "hex8": {"quad4"},
    "hex20": {"quad8"},
}


class ValidationReport(BaseModel):
    feb_path: str
    passed: bool
    error_count: int
    warning_count: int
    node_count: int = 0
    element_count: int = 0
    constrained_dof_count: int = 0
    rbm_rank: int = 0
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def error_codes(self) -> list[ErrorCode]:
        return [d.code for d in self.diagnostics if d.severity == Severity.ERROR]


def _parse_int_list(text: str | None) -> list[int]:
    if not text:
        return []
    out: list[int] = []
    for tok in text.replace("\n", ",").split(","):
        s = tok.strip()
        if s:
            out.append(int(s))
    return out


def _check_rbm_rank(
    node_coords: dict[int, np.ndarray],
    constrained_dofs: list[tuple[int, int]],
    svd_tol: float,
) -> int:
    """Compute rank (0..6) of linearized 3D rigid-body constraint matrix."""
    if not constrained_dofs:
        return 0
    all_pts = np.asarray(list(node_coords.values()), dtype=np.float64)
    center = all_pts.mean(axis=0)
    span = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
    char_len = max(span, 1.0)

    # Deduplicate (node_id, dof_idx)
    uniq = sorted(set(constrained_dofs))
    rows = np.zeros((len(uniq), 6), dtype=np.float64)
    for r, (nid, dof_idx) in enumerate(uniq):
        p = (node_coords[nid] - center) / char_len
        px, py, pz = p[0], p[1], p[2]
        if dof_idx == 0:
            rows[r] = [1.0, 0.0, 0.0, 0.0, pz, -py]
        elif dof_idx == 1:
            rows[r] = [0.0, 1.0, 0.0, -pz, 0.0, px]
        else:
            rows[r] = [0.0, 0.0, 1.0, py, -px, 0.0]

    svals = np.linalg.svd(rows, compute_uv=False)
    if len(svals) == 0 or svals[0] <= 0.0:
        return 0
    return int(np.sum(svals > svd_tol * svals[0]))


def validate_feb(
    feb_path: Path | str,
    *,
    units: UnitsSpec | None = None,
    defaults: ValidationDefaults | None = None,
    field_reports: list[FieldResampleReport] | None = None,
) -> ValidationReport:
    """Run static validation checks on a .feb XML file and return structured diagnostics."""
    path = Path(feb_path)
    cfg = defaults or ValidationDefaults()
    diagnostics: list[Diagnostic] = []

    if field_reports:
        for frep in field_reports:
            for d in frep.diagnostics:
                diagnostics.append(d)

    if not path.is_file():
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_XML_MALFORMED,
                severity=Severity.ERROR,
                stage="feb_validate",
                message=f".feb file does not exist: {path}",
                context={"feb_path": str(path)},
            )
        )
        return ValidationReport(
            feb_path=str(path),
            passed=False,
            error_count=1,
            warning_count=0,
            diagnostics=diagnostics,
        )

    # 1. XML well-formedness
    try:
        tree = etree.parse(str(path))
        root = tree.getroot()
    except etree.XMLSyntaxError as exc:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_XML_MALFORMED,
                severity=Severity.ERROR,
                stage="feb_validate",
                message=f"Malformed XML in '{path}': {exc}",
                context={"feb_path": str(path)},
            )
        )
        return ValidationReport(
            feb_path=str(path),
            passed=False,
            error_count=1,
            warning_count=0,
            diagnostics=diagnostics,
        )

    if root.tag != "febio_spec":
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_XML_MALFORMED,
                severity=Severity.ERROR,
                stage="feb_validate",
                message=f"Expected root tag <febio_spec>, found <{root.tag}>.",
                context={"root_tag": root.tag},
            )
        )

    # 2. Parse Mesh: Nodes, Elements, NodeSets, Surfaces
    node_coords: dict[int, np.ndarray] = {}
    for n_el in root.findall("Mesh/Nodes/node"):
        nid_str = n_el.get("id")
        if nid_str is None:
            continue
        nid = int(nid_str)
        coords = [float(v.strip()) for v in (n_el.text or "").split(",")]
        node_coords[nid] = np.asarray(coords, dtype=np.float64)

    elem_sets: dict[str, tuple[str, list[tuple[int, list[int]]]]] = {}
    elem_types_seen: set[str] = set()
    total_elements = 0
    neg_jac_ids: list[int] = []

    for es_el in root.findall("Mesh/Elements"):
        es_name = es_el.get("name", "")
        es_type = es_el.get("type", "")
        elem_types_seen.add(es_type)
        elems: list[tuple[int, list[int]]] = []
        for e_el in es_el.findall("elem"):
            eid = int(e_el.get("id", "0"))
            nids = _parse_int_list(e_el.text)
            elems.append((eid, nids))
            total_elements += 1
            if es_type in ("tet4", "tet10") and len(nids) >= 4:
                if all(n in node_coords for n in nids[:4]):
                    v0, v1, v2, v3 = (node_coords[n] for n in nids[:4])
                    det_j = float(np.dot(np.cross(v1 - v0, v2 - v0), v3 - v0))
                    if det_j <= 0.0:
                        neg_jac_ids.append(eid)
        elem_sets[es_name] = (es_type, elems)

    if total_elements == 0 or len(node_coords) == 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_EMPTY,
                severity=Severity.ERROR,
                stage="feb_validate",
                message=f"Mesh is empty (nodes={len(node_coords)}, elements={total_elements}).",
                context={"node_count": len(node_coords), "element_count": total_elements},
            )
        )

    if neg_jac_ids:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_NEG_JACOBIAN,
                severity=Severity.ERROR,
                stage="feb_validate",
                message=f"Detected {len(neg_jac_ids)} tetrahedral element(s) with non-positive Jacobian.",
                context={"count": len(neg_jac_ids), "sample_element_ids": neg_jac_ids[:25]},
            )
        )

    # Parse NodeSets
    nodesets: dict[str, list[int]] = {}
    for ns_el in root.findall("Mesh/NodeSet"):
        ns_name = ns_el.get("name", "")
        nids = _parse_int_list(ns_el.text)
        # Also handle <node id="..."/> form if present in hand-edited files
        if not nids:
            nids = [int(c.get("id", "0")) for c in ns_el.findall("node") if c.get("id")]
        nodesets[ns_name] = nids
        if len(nids) == 0:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_EMPTY_NODESET,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"NodeSet '{ns_name}' is empty.",
                    context={"nodeset": ns_name},
                )
            )
        else:
            missing_nids = [n for n in nids if n not in node_coords]
            if missing_nids:
                diagnostics.append(
                    Diagnostic(
                        code=ErrorCode.E_REF_MISSING_NODESET,
                        severity=Severity.ERROR,
                        stage="feb_validate",
                        message=f"NodeSet '{ns_name}' references {len(missing_nids)} non-existent node ID(s).",
                        context={"nodeset": ns_name, "sample_missing_ids": missing_nids[:20]},
                    )
                )

    # Parse Surfaces + check element/surface type pairing
    surfaces: dict[str, list[str]] = {}
    allowed_surf_tags: set[str] = set()
    for et in elem_types_seen:
        allowed_surf_tags.update(_EXPECTED_SURF_FOR_ELEM.get(et, set()))

    for s_el in root.findall("Mesh/Surface"):
        s_name = s_el.get("name", "")
        face_tags = [c.tag for c in s_el]
        surfaces[s_name] = face_tags
        if len(face_tags) == 0:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_EMPTY_SURFACE,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"Surface '{s_name}' has 0 faces.",
                    context={"surface": s_name},
                )
            )
        elif allowed_surf_tags:
            bad_tags = sorted(set(face_tags) - allowed_surf_tags)
            if bad_tags:
                diagnostics.append(
                    Diagnostic(
                        code=ErrorCode.E_ELEM_SURF_MISMATCH,
                        severity=Severity.ERROR,
                        stage="feb_validate",
                        message=(
                            f"Surface '{s_name}' uses face type(s) {bad_tags}, which do not match "
                            f"volume element type(s) {sorted(elem_types_seen)} (expected {sorted(allowed_surf_tags)})."
                        ),
                        context={
                            "surface": s_name,
                            "surface_types": bad_tags,
                            "element_types": sorted(elem_types_seen),
                            "expected_surface_types": sorted(allowed_surf_tags),
                        },
                    )
                )

    # 3. Parse Materials, MeshData, LoadData
    materials: dict[str, etree._Element] = {}
    for m_el in root.findall("Material/material"):
        mname = m_el.get("name") or m_el.get("id") or ""
        materials[mname] = m_el

    element_data_maps: dict[str, tuple[str, list[float]]] = {}
    for ed_el in root.findall("MeshData/ElementData"):
        ed_name = ed_el.get("name", "")
        es_ref = ed_el.get("elem_set", "")
        if es_ref and es_ref not in elem_sets:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_REF_MISSING_DOMAIN,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"MeshData ElementData '{ed_name}' references unknown elem_set '{es_ref}'.",
                    context={"element_data": ed_name, "elem_set": es_ref},
                )
            )
        vals: list[float] = []
        for el in ed_el.findall("elem"):
            try:
                vals.append(float((el.text or "").strip()))
            except ValueError:
                pass
        element_data_maps[ed_name] = (es_ref, vals)

    load_curves: set[str] = set()
    for lc_el in root.findall("LoadData/load_controller"):
        lcid = lc_el.get("id")
        if lcid is not None:
            load_curves.add(lcid)

    # 4. Cross-references: MeshDomains
    for dom_el in root.findall("MeshDomains/SolidDomain"):
        dname = dom_el.get("name", "")
        mat_ref = dom_el.get("mat", "")
        if dname not in elem_sets:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_REF_MISSING_DOMAIN,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"SolidDomain '{dname}' references missing <Elements name='{dname}'>.",
                    context={"domain": dname},
                )
            )
        if mat_ref not in materials:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_REF_MISSING_MATERIAL,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"SolidDomain '{dname}' references unknown material '{mat_ref}'.",
                    context={"domain": dname, "material": mat_ref},
                )
            )

    # 5. Material parameter ranges + mapped data references
    stress_to_mpa = units.stress_to_mpa() if units is not None else 1.0
    for mname, m_el in materials.items():
        for child in m_el:
            pname = child.tag
            if child.get("type") == "map":
                map_ref = (child.text or "").strip()
                if map_ref not in element_data_maps:
                    diagnostics.append(
                        Diagnostic(
                            code=ErrorCode.E_REF_MISSING_ELEMENTDATA,
                            severity=Severity.ERROR,
                            stage="feb_validate",
                            message=f"Material '{mname}.{pname}' references missing ElementData map '{map_ref}'.",
                            context={"material": mname, "parameter": pname, "map_name": map_ref},
                        )
                    )
                else:
                    _, vals = element_data_maps[map_ref]
                    if pname == "E" and vals:
                        vmin_mpa = min(vals) * stress_to_mpa
                        vmax_mpa = max(vals) * stress_to_mpa
                        if vmin_mpa < cfg.youngs_modulus_min_mpa or vmax_mpa > cfg.youngs_modulus_max_mpa:
                            diagnostics.append(
                                Diagnostic(
                                    code=ErrorCode.E_MATERIAL_PARAM_OUT_OF_RANGE,
                                    severity=Severity.ERROR,
                                    stage="feb_validate",
                                    message=(
                                        f"Mapped '{mname}.E' range [{vmin_mpa:.4g}, {vmax_mpa:.4g}] MPa "
                                        f"outside plausible bounds [{cfg.youngs_modulus_min_mpa:g}, {cfg.youngs_modulus_max_mpa:g}] MPa."
                                    ),
                                    context={
                                        "material": mname,
                                        "parameter": "E",
                                        "min_mpa": vmin_mpa,
                                        "max_mpa": vmax_mpa,
                                    },
                                )
                            )
            else:
                try:
                    val = float((child.text or "").strip())
                except ValueError:
                    continue
                if pname == "E":
                    val_mpa = val * stress_to_mpa
                    if val_mpa < cfg.youngs_modulus_min_mpa or val_mpa > cfg.youngs_modulus_max_mpa:
                        diagnostics.append(
                            Diagnostic(
                                code=ErrorCode.E_MATERIAL_PARAM_OUT_OF_RANGE,
                                severity=Severity.ERROR,
                                stage="feb_validate",
                                message=(
                                    f"Material '{mname}.E' = {val_mpa:.4g} MPa outside plausible range "
                                    f"[{cfg.youngs_modulus_min_mpa:g}, {cfg.youngs_modulus_max_mpa:g}] MPa."
                                ),
                                context={"material": mname, "parameter": "E", "value_mpa": val_mpa},
                            )
                        )
                elif pname == "v":
                    if val < cfg.poisson_min or val > cfg.poisson_max:
                        diagnostics.append(
                            Diagnostic(
                                code=ErrorCode.E_MATERIAL_PARAM_OUT_OF_RANGE,
                                severity=Severity.ERROR,
                                stage="feb_validate",
                                message=(
                                    f"Material '{mname}.v' = {val:.6g} outside valid range "
                                    f"[{cfg.poisson_min:g}, {cfg.poisson_max:g}]."
                                ),
                                context={"material": mname, "parameter": "v", "value": val},
                            )
                        )
                elif pname == "density":
                    if val <= 0.0:
                        diagnostics.append(
                            Diagnostic(
                                code=ErrorCode.E_MATERIAL_PARAM_OUT_OF_RANGE,
                                severity=Severity.ERROR,
                                stage="feb_validate",
                                message=f"Material '{mname}.density' = {val:g} must be positive.",
                                context={"material": mname, "parameter": "density", "value": val},
                            )
                        )

    # 6. Boundary conditions: cross-refs + constrained DOF collection for RBM check
    dof_axis_map = {"x": 0, "y": 1, "z": 2}
    constrained_dofs: list[tuple[int, int]] = []
    for bc_el in root.findall("Boundary/bc"):
        bc_name = bc_el.get("name", "")
        bc_type = bc_el.get("type", "")
        ns_ref = bc_el.get("node_set", "")
        if ns_ref not in nodesets:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_REF_MISSING_NODESET,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"Boundary condition '{bc_name}' references missing NodeSet '{ns_ref}'.",
                    context={"bc": bc_name, "node_set": ns_ref},
                )
            )
            nids: list[int] = []
        else:
            nids = [n for n in nodesets[ns_ref] if n in node_coords]

        # Check any load curve references inside <bc>
        for sub in bc_el:
            lc_ref = sub.get("lc")
            if lc_ref is not None and lc_ref not in load_curves:
                diagnostics.append(
                    Diagnostic(
                        code=ErrorCode.E_REF_MISSING_LOADCURVE,
                        severity=Severity.ERROR,
                        stage="feb_validate",
                        message=f"Boundary condition '{bc_name}' references missing load_controller id='{lc_ref}'.",
                        context={"bc": bc_name, "load_curve": lc_ref},
                    )
                )

        if bc_type == "zero displacement":
            for axis, idx in dof_axis_map.items():
                sub = bc_el.find(f"{axis}_dof")
                if sub is not None and (sub.text or "").strip() == "1":
                    for nid in nids:
                        constrained_dofs.append((nid, idx))
        elif bc_type == "prescribed displacement":
            dof_el = bc_el.find("dof")
            if dof_el is not None:
                axis = (dof_el.text or "").strip()
                if axis in dof_axis_map:
                    idx = dof_axis_map[axis]
                    for nid in nids:
                        constrained_dofs.append((nid, idx))

    # 7. Loads cross-references
    for sl_el in root.findall("Loads/surface_load"):
        lname = sl_el.get("name", "")
        sref = sl_el.get("surface", "")
        if sref not in surfaces:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_REF_MISSING_SURFACE,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"Surface load '{lname}' references missing Surface '{sref}'.",
                    context={"load": lname, "surface": sref},
                )
            )
        for sub in sl_el:
            lc_ref = sub.get("lc")
            if lc_ref is not None and lc_ref not in load_curves:
                diagnostics.append(
                    Diagnostic(
                        code=ErrorCode.E_REF_MISSING_LOADCURVE,
                        severity=Severity.ERROR,
                        stage="feb_validate",
                        message=f"Surface load '{lname}' references missing load_controller id='{lc_ref}'.",
                        context={"load": lname, "load_curve": lc_ref},
                    )
                )

    for nl_el in root.findall("Loads/nodal_load"):
        lname = nl_el.get("name", "")
        ns_ref = nl_el.get("node_set", "")
        if ns_ref not in nodesets:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_REF_MISSING_NODESET,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=f"Nodal load '{lname}' references missing NodeSet '{ns_ref}'.",
                    context={"load": lname, "node_set": ns_ref},
                )
            )
        for sub in nl_el:
            lc_ref = sub.get("lc")
            if lc_ref is not None and lc_ref not in load_curves:
                diagnostics.append(
                    Diagnostic(
                        code=ErrorCode.E_REF_MISSING_LOADCURVE,
                        severity=Severity.ERROR,
                        stage="feb_validate",
                        message=f"Nodal load '{lname}' references missing load_controller id='{lc_ref}'.",
                        context={"load": lname, "load_curve": lc_ref},
                    )
                )

    # 8. Rigid-body-motion (RBM) & constraint sufficiency check
    rbm_rank = 0
    if len(constrained_dofs) == 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_NO_CONSTRAINTS,
                severity=Severity.ERROR,
                stage="feb_validate",
                message="Model has 0 constrained displacement DOFs (unconstrained rigid body).",
                context={"constrained_dof_count": 0},
            )
        )
    elif node_coords:
        rbm_rank = _check_rbm_rank(node_coords, constrained_dofs, cfg.rbm_svd_tol)
        if rbm_rank < 6:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_RIGID_BODY_MOTION,
                    severity=Severity.ERROR,
                    stage="feb_validate",
                    message=(
                        f"Insufficient displacement constraints to suppress rigid-body motion "
                        f"(rank={rbm_rank}/6, free_rigid_modes={6 - rbm_rank})."
                    ),
                    context={
                        "constrained_dof_count": len(set(constrained_dofs)),
                        "rbm_rank": rbm_rank,
                        "free_rigid_modes": 6 - rbm_rank,
                    },
                )
            )

    err_count = sum(1 for d in diagnostics if d.severity == Severity.ERROR)
    warn_count = sum(1 for d in diagnostics if d.severity == Severity.WARNING)

    return ValidationReport(
        feb_path=str(path),
        passed=(err_count == 0),
        error_count=err_count,
        warning_count=warn_count,
        node_count=len(node_coords),
        element_count=total_elements,
        constrained_dof_count=len(set(constrained_dofs)),
        rbm_rank=rbm_rank,
        diagnostics=diagnostics,
    )
