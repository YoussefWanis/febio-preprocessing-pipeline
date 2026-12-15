"""Deterministic lxml-based FEBio 4.0 XML writer grounded in reference templates and FEBio 4.13 manual."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from lxml import etree
from pydantic import BaseModel, Field

from febprep.errors import Diagnostic, ErrorCode, FebPrepError, Severity
from febprep.fields import MappedParameterReport, ResampledField, apply_parameter_mapping
from febprep.mesher import VolumeMesh, extract_boundary_faces, flip_tet_orientation
from febprep.selectors import (
    ResolvedNodeSet,
    ResolvedSurface,
    SelectorSummary,
    assign_element_regions,
    resolve_nodeset,
    resolve_surface,
)
from febprep.spec import FieldParameterRef, Spec


class WriteReport(BaseModel):
    output_path: str
    template_path: str
    feb_version: str
    element_type: str
    surface_type: str
    node_count: int
    element_count: int
    inverted_tets_fixed: int = 0
    inverted_tet_sample_ids: list[int] = Field(default_factory=list)
    region_element_counts: dict[str, int] = Field(default_factory=dict)
    selectors: list[SelectorSummary] = Field(default_factory=list)
    mapped_parameters: list[MappedParameterReport] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)


@dataclass
class PreparedModel:
    """Resolved geometry, selections, and mapped element data ready for XML emission."""

    mesh: VolumeMesh
    nodesets: dict[str, ResolvedNodeSet] = field(default_factory=dict)
    surfaces: dict[str, ResolvedSurface] = field(default_factory=dict)
    bc_nodeset_names: dict[str, str] = field(default_factory=dict)
    load_target_names: dict[str, str] = field(default_factory=dict)
    mapped_element_arrays: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    mapped_reports: list[MappedParameterReport] = field(default_factory=list)
    region_element_counts: dict[str, int] = field(default_factory=dict)
    inverted_tets_fixed: int = 0
    inverted_tet_sample_ids: list[int] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)


def _fmt(val: float) -> str:
    """Canonical deterministic float formatting (normalizes -0.0 -> 0)."""
    f = float(val)
    if abs(f) == 0.0:
        f = 0.0
    return f"{f:.10g}"


def _prepare_model(
    spec: Spec,
    mesh: VolumeMesh,
    resampled_fields: dict[str, ResampledField] | None = None,
) -> PreparedModel:
    """Fix pure tet orientation inversions, assign regions, resolve selectors, and evaluate mapped fields."""
    fields_map = resampled_fields or {}
    diagnostics: list[Diagnostic] = []

    # Copy mesh arrays so we never silently mutate caller's mesh
    elems = mesh.elements.copy()
    nodes = mesh.nodes.copy()
    tags = mesh.element_tags.copy()

    # Check signed volumes for pure orientation inversions vs zero-volume degeneracy
    tmp_mesh = VolumeMesh(
        nodes=nodes,
        elements=elems,
        element_type=mesh.element_type,
        surface_faces=mesh.surface_faces.copy(),
        surface_type=mesh.surface_type,
        element_tags=tags,
        gmsh_version=mesh.gmsh_version,
        remeshed_surface=mesh.remeshed_surface,
        orientation_flips_in_mesher=mesh.orientation_flips_in_mesher,
    )
    svols = tmp_mesh.signed_volumes()
    zero_mask = svols == 0.0
    if np.any(zero_mask):
        bad_ids = (np.nonzero(zero_mask)[0][:20] + 1).tolist()
        raise FebPrepError(
            ErrorCode.E_MESH_DEGENERATE_ELEMENT,
            f"Found {int(np.sum(zero_mask))} zero-volume degenerate element(s); cannot orient.",
            stage="feb_writer",
            context={"count": int(np.sum(zero_mask)), "sample_element_ids": bad_ids},
        )

    neg_mask = svols < 0.0
    inverted_fixed = int(np.sum(neg_mask))
    inverted_sample_ids = (np.nonzero(neg_mask)[0][:25] + 1).tolist()
    if inverted_fixed > 0:
        elems = flip_tet_orientation(elems, neg_mask, mesh.element_type)
        surf_faces = extract_boundary_faces(elems, mesh.element_type)
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_NEG_JACOBIAN,
                severity=Severity.INFO,
                stage="feb_writer",
                message=f"Fixed node orientation on {inverted_fixed} inverted {mesh.element_type} element(s).",
                context={
                    "inverted_tets_fixed": inverted_fixed,
                    "sample_element_ids": inverted_sample_ids,
                },
            )
        )
    else:
        surf_faces = mesh.surface_faces.copy()

    work_mesh = VolumeMesh(
        nodes=nodes,
        elements=elems,
        element_type=mesh.element_type,
        surface_faces=surf_faces,
        surface_type=mesh.surface_type,
        element_tags=tags,
        gmsh_version=mesh.gmsh_version,
        remeshed_surface=mesh.remeshed_surface,
        orientation_flips_in_mesher=mesh.orientation_flips_in_mesher,
    )

    # Assign element regions
    tag_counts = assign_element_regions(work_mesh, spec.regions)
    region_counts = {reg.name: tag_counts[int(reg.tag)] for reg in spec.regions}

    # Resolve NodeSets and Surfaces for BCs and Loads
    nodesets: dict[str, ResolvedNodeSet] = {}
    surfaces: dict[str, ResolvedSurface] = {}
    bc_nodeset_names: dict[str, str] = {}
    load_target_names: dict[str, str] = {}

    for bc in spec.boundary_conditions:
        ns_name = f"ns_{bc.name}"
        ns = resolve_nodeset(work_mesh, bc.selector, ns_name)
        nodesets[ns_name] = ns
        bc_nodeset_names[bc.name] = ns_name

    for ld in spec.loads:
        if ld.type in ("pressure", "traction"):
            surf_name = f"surf_{ld.name}"
            surf = resolve_surface(work_mesh, ld.selector, surf_name)
            surfaces[surf_name] = surf
            load_target_names[ld.name] = surf_name
        elif ld.type == "nodal_load":
            ns_name = f"ns_{ld.name}"
            ns = resolve_nodeset(work_mesh, ld.selector, ns_name)
            nodesets[ns_name] = ns
            load_target_names[ld.name] = ns_name

    # Evaluate mapped material parameters
    mapped_arrays: dict[tuple[str, str], np.ndarray] = {}
    mapped_reports: list[MappedParameterReport] = []
    for mat in spec.materials:
        for pname, pval in mat.parameters.items():
            if isinstance(pval, FieldParameterRef):
                if pval.field not in fields_map:
                    raise FebPrepError(
                        ErrorCode.E_REF_MISSING_ELEMENTDATA,
                        f"Material '{mat.name}.{pname}' requires resampled field '{pval.field}', which was not supplied.",
                        stage="feb_writer",
                        context={"material": mat.name, "parameter": pname, "field": pval.field},
                    )
                arr, mrep = apply_parameter_mapping(
                    fields_map[pval.field].values,
                    pval,
                    material_name=mat.name,
                    parameter_name=pname,
                )
                mapped_arrays[(mat.name, pname)] = arr
                mapped_reports.append(mrep)
                diagnostics.extend(mrep.diagnostics)

    return PreparedModel(
        mesh=work_mesh,
        nodesets=nodesets,
        surfaces=surfaces,
        bc_nodeset_names=bc_nodeset_names,
        load_target_names=load_target_names,
        mapped_element_arrays=mapped_arrays,
        mapped_reports=mapped_reports,
        region_element_counts=region_counts,
        inverted_tets_fixed=inverted_fixed,
        inverted_tet_sample_ids=inverted_sample_ids,
        diagnostics=diagnostics,
    )


def _set_or_create_child(parent: etree._Element, tag: str, text: str) -> etree._Element:
    elem = parent.find(tag)
    if elem is None:
        elem = etree.SubElement(parent, tag)
    elem.text = text
    return elem


def _replace_section(root: etree._Element, tag: str, insert_after: str | None = None) -> etree._Element:
    existing = root.find(tag)
    if existing is not None:
        existing.clear()
        return existing
    new_el = etree.Element(tag)
    if insert_after is not None:
        anchor = root.find(insert_after)
        if anchor is not None:
            idx = list(root).index(anchor) + 1
            root.insert(idx, new_el)
            return new_el
    root.append(new_el)
    return new_el


def _remove_section_if_present(root: etree._Element, tag: str) -> None:
    existing = root.find(tag)
    if existing is not None:
        root.remove(existing)


def write_feb(
    spec: Spec,
    mesh: VolumeMesh,
    template_path: Path | str,
    output_path: Path | str,
    *,
    resampled_fields: dict[str, ResampledField] | None = None,
) -> WriteReport:
    """Populate a reference FEBio 4.0 XML template via lxml and write a deterministic .feb file."""
    tpl_path = Path(template_path)
    out_path = Path(output_path)

    if not tpl_path.is_file():
        raise FebPrepError(
            ErrorCode.E_TEMPLATE_NOT_FOUND,
            f"Reference .feb template not found: {tpl_path}",
            stage="feb_writer",
            context={"template_path": str(tpl_path)},
        )

    parser = etree.XMLParser(remove_blank_text=True)
    try:
        tree = etree.parse(str(tpl_path), parser)
    except etree.XMLSyntaxError as exc:
        raise FebPrepError(
            ErrorCode.E_XML_MALFORMED,
            f"Reference template '{tpl_path}' is not well-formed XML: {exc}",
            stage="feb_writer",
            context={"template_path": str(tpl_path)},
        ) from exc

    root = tree.getroot()
    feb_version = str(root.get("version", "4.0"))

    prepared = _prepare_model(spec, mesh, resampled_fields=resampled_fields)
    wmesh = prepared.mesh

    # 1. <Control> (preserve template defaults for auxiliary fields; override spec solver fields)
    ctrl = root.find("Control")
    if ctrl is None:
        ctrl = _replace_section(root, "Control", insert_after="Module")
    sv = spec.solver
    _set_or_create_child(ctrl, "analysis", sv.analysis)
    _set_or_create_child(ctrl, "time_steps", str(sv.time_steps))
    _set_or_create_child(ctrl, "step_size", _fmt(sv.step_size))

    ts_el = ctrl.find("time_stepper")
    if ts_el is None:
        ts_el = etree.SubElement(ctrl, "time_stepper", type="default")
    _set_or_create_child(ts_el, "max_retries", str(sv.time_stepper.max_retries))
    _set_or_create_child(ts_el, "opt_iter", str(sv.time_stepper.opt_iter))
    _set_or_create_child(ts_el, "dtmin", _fmt(sv.time_stepper.dtmin))
    _set_or_create_child(ts_el, "dtmax", _fmt(sv.time_stepper.dtmax))
    _set_or_create_child(ts_el, "aggressiveness", _fmt(sv.time_stepper.aggressiveness))

    sol_el = ctrl.find("solver")
    if sol_el is None:
        sol_el = etree.SubElement(ctrl, "solver", type="solid")
    _set_or_create_child(sol_el, "lstol", _fmt(sv.lstol))
    _set_or_create_child(sol_el, "max_refs", str(sv.max_refs))
    _set_or_create_child(sol_el, "reform_each_time_step", "1" if sv.reform_each_time_step else "0")
    _set_or_create_child(sol_el, "diverge_reform", "1" if sv.diverge_reform else "0")
    _set_or_create_child(sol_el, "min_residual", _fmt(sv.min_residual))
    _set_or_create_child(sol_el, "dtol", _fmt(sv.dtol))
    _set_or_create_child(sol_el, "etol", _fmt(sv.etol))
    _set_or_create_child(sol_el, "rtol", _fmt(sv.rtol))

    qn_el = sol_el.find("qn_method")
    if qn_el is None:
        qn_el = etree.SubElement(sol_el, "qn_method")
    qn_el.set("type", sv.qn_method)
    _set_or_create_child(qn_el, "max_ups", str(sv.max_ups))

    # 2. <Material>
    mat_sec = _replace_section(root, "Material", insert_after="Control")
    # Track which (material_name, param_name) use element data maps -> map name
    param_map_names: dict[tuple[str, str], str] = {}
    for mat_idx, mat in enumerate(spec.materials, start=1):
        mat_el = etree.SubElement(
            mat_sec,
            "material",
            id=str(mat_idx),
            name=mat.name,
            type=mat.type,
        )
        # Canonical parameter order: density, E, v, then remaining sorted alphabetically
        ordered_keys = [k for k in ("density", "E", "v") if k in mat.parameters]
        ordered_keys += sorted(k for k in mat.parameters if k not in ("density", "E", "v"))
        for pname in ordered_keys:
            pval = mat.parameters[pname]
            if isinstance(pval, FieldParameterRef):
                map_name = f"map_{mat.name}_{pname}"
                param_map_names[(mat.name, pname)] = map_name
                p_el = etree.SubElement(mat_el, pname, type="map")
                p_el.text = map_name
            else:
                p_el = etree.SubElement(mat_el, pname)
                p_el.text = _fmt(pval)

    # 3. <Mesh>
    mesh_sec = _replace_section(root, "Mesh", insert_after="Material")
    nodes_el = etree.SubElement(mesh_sec, "Nodes", name="AllNodes")
    for n_idx in range(len(wmesh.nodes)):
        x, y, z = wmesh.nodes[n_idx]
        n_el = etree.SubElement(nodes_el, "node", id=str(n_idx + 1))
        n_el.text = f"{_fmt(x)},{_fmt(y)},{_fmt(z)}"

    # Emit one <Elements> section per RegionSpec; record global element indices per region for MeshData
    region_elem_indices: dict[str, np.ndarray] = {}
    global_elem_id = 1
    for reg in spec.regions:
        r_indices = np.nonzero(wmesh.element_tags == int(reg.tag))[0]
        region_elem_indices[reg.name] = r_indices
        elems_el = etree.SubElement(mesh_sec, "Elements", type=wmesh.element_type, name=reg.name)
        for idx in r_indices:
            conn = ",".join(str(int(n) + 1) for n in wmesh.elements[idx])
            e_el = etree.SubElement(elems_el, "elem", id=str(global_elem_id))
            e_el.text = conn
            global_elem_id += 1

    # Emit <NodeSet> blocks (canonical sorted by name)
    for ns_name in sorted(prepared.nodesets.keys()):
        ns = prepared.nodesets[ns_name]
        ns_el = etree.SubElement(mesh_sec, "NodeSet", name=ns_name)
        ns_el.text = ", ".join(str(nid) for nid in ns.febio_node_ids)

    # Emit <Surface> blocks (canonical sorted by name)
    for surf_name in sorted(prepared.surfaces.keys()):
        surf = prepared.surfaces[surf_name]
        s_el = etree.SubElement(mesh_sec, "Surface", name=surf_name)
        for fid, face in enumerate(surf.faces, start=1):
            f_el = etree.SubElement(s_el, surf.surface_type, id=str(fid))
            f_el.text = ",".join(str(int(n) + 1) for n in face)

    # 4. <MeshDomains>
    dom_sec = _replace_section(root, "MeshDomains", insert_after="Mesh")
    for reg in spec.regions:
        etree.SubElement(dom_sec, "SolidDomain", name=reg.name, mat=reg.material)

    # 5. <MeshData> (Section 3.8.2 & Appendix A.2 of FEBio 4.13 manual)
    if param_map_names:
        md_sec = _replace_section(root, "MeshData", insert_after="MeshDomains")
        for (mat_name, pname), map_name in sorted(param_map_names.items()):
            full_arr = prepared.mapped_element_arrays[(mat_name, pname)]
            # Regions using this material
            matching_regs = [r for r in spec.regions if r.material == mat_name]
            for reg in matching_regs:
                r_indices = region_elem_indices[reg.name]
                ed_el = etree.SubElement(
                    md_sec,
                    "ElementData",
                    name=map_name,
                    elem_set=reg.name,
                )
                for lid, global_idx in enumerate(r_indices, start=1):
                    el_val = etree.SubElement(ed_el, "elem", lid=str(lid))
                    el_val.text = _fmt(full_arr[global_idx])
    else:
        _remove_section_if_present(root, "MeshData")

    # 6. <Boundary>
    anchor_for_bc = "MeshData" if param_map_names else "MeshDomains"
    if spec.boundary_conditions:
        bc_sec = _replace_section(root, "Boundary", insert_after=anchor_for_bc)
        for bc in spec.boundary_conditions:
            ns_name = prepared.bc_nodeset_names[bc.name]
            if bc.type == "zero_displacement":
                bc_el = etree.SubElement(
                    bc_sec,
                    "bc",
                    name=bc.name,
                    node_set=ns_name,
                    type="zero displacement",
                )
                for axis in ("x", "y", "z"):
                    dof_el = etree.SubElement(bc_el, f"{axis}_dof")
                    dof_el.text = "1" if axis in bc.dofs else "0"
            elif bc.type == "prescribed_displacement":
                # reference_prescribed.feb uses one <dof> per <bc>
                for dof in bc.dofs:
                    bc_name = bc.name if len(bc.dofs) == 1 else f"{bc.name}_{dof}"
                    bc_el = etree.SubElement(
                        bc_sec,
                        "bc",
                        name=bc_name,
                        node_set=ns_name,
                        type="prescribed displacement",
                    )
                    etree.SubElement(bc_el, "dof").text = dof
                    val_el = etree.SubElement(bc_el, "value", lc=str(bc.load_curve))
                    val_el.text = _fmt(float(bc.value))  # type: ignore[arg-type]
                    etree.SubElement(bc_el, "relative").text = "1" if bc.relative else "0"
    else:
        _remove_section_if_present(root, "Boundary")

    # 7. <Loads>
    anchor_for_loads = "Boundary" if spec.boundary_conditions else anchor_for_bc
    if spec.loads:
        ld_sec = _replace_section(root, "Loads", insert_after=anchor_for_loads)
        for ld in spec.loads:
            target_name = prepared.load_target_names[ld.name]
            if ld.type == "pressure":
                sl_el = etree.SubElement(
                    ld_sec,
                    "surface_load",
                    name=ld.name,
                    type="pressure",
                    surface=target_name,
                )
                p_el = etree.SubElement(sl_el, "pressure", lc=str(ld.load_curve))
                p_el.text = _fmt(float(ld.magnitude))  # type: ignore[arg-type]
                etree.SubElement(sl_el, "symmetric_stiffness").text = (
                    "1" if ld.symmetric_stiffness else "0"
                )
                etree.SubElement(sl_el, "linear").text = "1" if ld.linear else "0"
            elif ld.type == "traction":
                # Manual Section 3.13.2.2 (p. 121)
                sl_el = etree.SubElement(
                    ld_sec,
                    "surface_load",
                    name=ld.name,
                    type="traction",
                    surface=target_name,
                )
                sc_el = etree.SubElement(sl_el, "scale", lc=str(ld.load_curve))
                sc_el.text = "1.0"
                tx, ty, tz = ld.vector  # type: ignore[misc]
                etree.SubElement(sl_el, "traction").text = f"{_fmt(tx)},{_fmt(ty)},{_fmt(tz)}"
            elif ld.type == "nodal_load":
                # Manual Section 3.13.1.1 (p. 119)
                nl_el = etree.SubElement(
                    ld_sec,
                    "nodal_load",
                    name=ld.name,
                    type="nodal_load",
                    node_set=target_name,
                )
                etree.SubElement(nl_el, "dof").text = str(ld.dof)
                sc_el = etree.SubElement(nl_el, "scale", lc=str(ld.load_curve))
                sc_el.text = _fmt(float(ld.magnitude))  # type: ignore[arg-type]
    else:
        _remove_section_if_present(root, "Loads")

    # 8. <LoadData>
    anchor_for_lc = "Loads" if spec.loads else anchor_for_loads
    if spec.load_curves:
        lc_sec = _replace_section(root, "LoadData", insert_after=anchor_for_lc)
        for lc in sorted(spec.load_curves, key=lambda c: c.id):
            ctrl_el = etree.SubElement(
                lc_sec,
                "load_controller",
                id=str(lc.id),
                name=f"LC{lc.id}",
                type="loadcurve",
            )
            etree.SubElement(ctrl_el, "interpolate").text = lc.interpolate
            if lc.extend != "CONSTANT":
                etree.SubElement(ctrl_el, "extend").text = lc.extend
            pts_el = etree.SubElement(ctrl_el, "points")
            for t, v in lc.points:
                etree.SubElement(pts_el, "pt").text = f"{_fmt(t)},{_fmt(v)}"
    else:
        _remove_section_if_present(root, "LoadData")

    # 9. <Output>
    out_sec = _replace_section(root, "Output")
    pf_el = etree.SubElement(out_sec, "plotfile", type="febio")
    for var_name in spec.output.plot_variables:
        etree.SubElement(pf_el, "var", type=var_name)

    if spec.output.log_node_data or spec.output.log_element_data:
        lf_el = etree.SubElement(out_sec, "logfile")
        for nd in spec.output.log_node_data:
            attrs = {"data": nd.data, "delim": nd.delim}
            if nd.file:
                attrs["file"] = nd.file
            etree.SubElement(lf_el, "node_data", **attrs)
        for ed in spec.output.log_element_data:
            attrs = {"data": ed.data, "delim": ed.delim}
            if ed.file:
                attrs["file"] = ed.file
            etree.SubElement(lf_el, "element_data", **attrs)

    # Deterministic indentation and UTF-8 serialization
    etree.indent(root, space="\t")
    xml_bytes = etree.tostring(
        tree,
        xml_declaration=True,
        encoding="UTF-8",
        pretty_print=True,
    )
    # Normalize CRLF -> LF for cross-platform byte-identical output
    xml_bytes = xml_bytes.replace(b"\r\n", b"\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(xml_bytes)

    selectors_summary = [
        *[ns.summary() for ns in prepared.nodesets.values()],
        *[sf.summary() for sf in prepared.surfaces.values()],
    ]

    return WriteReport(
        output_path=str(out_path),
        template_path=str(tpl_path),
        feb_version=feb_version,
        element_type=wmesh.element_type,
        surface_type=wmesh.surface_type,
        node_count=int(len(wmesh.nodes)),
        element_count=int(len(wmesh.elements)),
        inverted_tets_fixed=prepared.inverted_tets_fixed,
        inverted_tet_sample_ids=prepared.inverted_tet_sample_ids,
        region_element_counts=prepared.region_element_counts,
        selectors=selectors_summary,
        mapped_parameters=prepared.mapped_reports,
        diagnostics=prepared.diagnostics,
    )
