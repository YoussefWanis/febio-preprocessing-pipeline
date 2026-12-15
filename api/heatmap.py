"""Force distribution heatmap computation (applied nodal equivalent forces + FEBio reaction forces)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from lxml import etree

from febprep.config import AppConfig, load_config
from febprep.smoke_run import SmokeRunResult, run_febio_smoke


def _parse_int_list(text: str | None) -> list[int]:
    if not text:
        return []
    out: list[int] = []
    for tok in text.replace("\n", ",").split(","):
        s = tok.strip()
        if s:
            out.append(int(s))
    return out


def _eval_load_curve_at_time(points: list[tuple[float, float]], t: float) -> float:
    if not points:
        return 1.0
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    for i in range(len(points) - 1):
        t0, v0 = points[i]
        t1, v1 = points[i + 1]
        if t0 <= t <= t1:
            if abs(t1 - t0) < 1e-15:
                return v1
            alpha = (t - t0) / (t1 - t0)
            return v0 + alpha * (v1 - v0)
    return points[-1][1]


def run_febio_with_reaction_log(
    feb_path: Path | str,
    *,
    config: AppConfig | None = None,
    max_steps: int = 2,
    log_path: Path | str | None = None,
) -> SmokeRunResult:
    """Create a separate smoke copy requesting plain-text `ux;uy;uz;Rx;Ry;Rz` log data and run FEBio.

    Leaves the canonical `<case>.feb` completely untouched and byte-identical.
    """
    cfg = config or load_config()
    src = Path(feb_path).resolve()
    smoke_feb = src.with_name(f"{src.stem}_forces_smoke.feb")

    parser = etree.XMLParser(remove_blank_text=True)
    tree = etree.parse(str(src), parser)
    root = tree.getroot()

    # Cap time_steps to max_steps in the smoke copy
    ts = root.find("Control/time_steps")
    if ts is not None and ts.text:
        try:
            orig = int(ts.text.strip())
            if orig > max_steps:
                ts.text = str(max_steps)
        except ValueError:
            pass

    # Add plain-text nodal displacement + reaction force logging (FEBio 4.13 Manual E.2.1 p. 490)
    out_sec = root.find("Output")
    if out_sec is None:
        out_sec = etree.SubElement(root, "Output")
    lf_el = out_sec.find("logfile")
    if lf_el is None:
        lf_el = etree.SubElement(out_sec, "logfile")
    # Avoid duplicating if already present
    existing_nd = [
        nd for nd in lf_el.findall("node_data") if nd.get("name") == "febprep_force_heatmap"
    ]
    if not existing_nd:
        etree.SubElement(
            lf_el,
            "node_data",
            name="febprep_force_heatmap",
            data="ux;uy;uz;Rx;Ry;Rz",
            delim=",",
        )

    etree.indent(root, space="\t")
    xml_bytes = etree.tostring(tree, xml_declaration=True, encoding="UTF-8", pretty_print=True)
    smoke_feb.write_bytes(xml_bytes.replace(b"\r\n", b"\n"))

    out_log = Path(log_path) if log_path is not None else src.with_name(f"{src.stem}_forces_smoke.log")
    return run_febio_smoke(
        smoke_feb,
        executable=cfg.febio.executable,
        pinned_version=cfg.febio.pinned_version,
        timeout_seconds=cfg.febio.smoke_timeout_seconds,
        max_steps=None,
        log_path=out_log,
    )


def parse_febio_force_log(log_path: Path) -> tuple[float | None, dict[int, tuple[float, ...]]]:
    """Parse final step's (ux, uy, uz, Rx, Ry, Rz) Data Record from an FEBio .log file."""
    if not log_path.is_file():
        return None, {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # Match Data Record blocks containing febprep_force_heatmap or ux;uy;uz;Rx;Ry;Rz
    pattern = re.compile(
        r"Data Record #\d+\s*\n"
        r"(?:=+\s*\n)?"
        r"\s*Step\s*=\s*\d+\s*\n"
        r"\s*Time\s*=\s*([0-9eE.+-]+)\s*\n"
        r'\s*Data\s*=\s*"?(febprep_force_heatmap|ux;uy;uz;Rx;Ry;Rz)"?\s*\n',
        re.MULTILINE,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return None, {}

    last = matches[-1]
    final_time = float(last.group(1))
    start_pos = last.end()
    rows: dict[int, tuple[float, ...]] = {}
    for line in text[start_pos:].splitlines():
        s = line.strip()
        if not s:
            if rows:
                break
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) == 7:
            try:
                nid = int(parts[0])
                vals = tuple(float(v) for v in parts[1:])
                rows[nid] = vals
            except ValueError:
                break
        else:
            if rows:
                break
    return final_time, rows


def _build_2d_heatmap_grid(
    coords: np.ndarray,
    values: np.ndarray,
    axis_u: int,
    axis_v: int,
    bins: int = 44,
) -> dict[str, Any]:
    """Bin 3D nodal/element values onto a 2D (u, v) grid taking the max intensity per cell."""
    if len(coords) == 0:
        return {"bins": bins, "u_min": 0.0, "u_max": 1.0, "v_min": 0.0, "v_max": 1.0, "max_val": 0.0, "cells": []}

    u = coords[:, axis_u]
    v = coords[:, axis_v]
    u_min, u_max = float(u.min()), float(u.max())
    v_min, v_max = float(v.min()), float(v.max())
    du = max(u_max - u_min, 1e-9)
    dv = max(v_max - v_min, 1e-9)

    iu = np.clip(((u - u_min) / du * (bins - 1)).astype(np.int64), 0, bins - 1)
    iv = np.clip(((v - v_min) / dv * (bins - 1)).astype(np.int64), 0, bins - 1)

    grid = np.full((bins, bins), -1.0, dtype=np.float64)  # -1 = outside mesh silhouette
    for k in range(len(coords)):
        r, c = int(iv[k]), int(iu[k])
        val = float(values[k])
        if grid[r, c] < val:
            grid[r, c] = val

    pos = values[values > 0.0]
    max_val = float(pos.max()) if len(pos) > 0 else 0.0

    # Sparse list of occupied cells [col_u, row_v, value] for compact JSON
    occ_r, occ_c = np.nonzero(grid >= 0.0)
    cells = [
        [int(c), int(r), round(float(grid[r, c]), 6)]
        for r, c in zip(occ_r.tolist(), occ_c.tolist())
    ]
    return {
        "bins": bins,
        "u_min": round(u_min, 4),
        "u_max": round(u_max, 4),
        "v_min": round(v_min, 4),
        "v_max": round(v_max, 4),
        "max_val": round(max_val, 6),
        "cells": cells,
    }


def compute_force_heatmap(
    run_dir: Path | str,
    *,
    feb_path: Path | str | None = None,
    save_json: bool = True,
) -> dict[str, Any]:
    """Compute applied & FEBio reaction force distributions + 2D projection grids for a run."""
    rdir = Path(run_dir).resolve()

    manifest_data: dict[str, Any] = {}
    manifest_file = rdir / "manifest.json"
    if manifest_file.is_file():
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))

    # Locate canonical .feb file
    if feb_path is not None:
        fpath = Path(feb_path).resolve()
    else:
        febs = [
            p
            for p in sorted(rdir.glob("*.feb"))
            if not p.name.endswith("_smoke.feb")
        ]
        if not febs:
            raise FileNotFoundError(f"No .feb file found in {rdir}")
        fpath = febs[0]

    tree = etree.parse(str(fpath))
    root = tree.getroot()

    # 1. Nodes
    node_ids: list[int] = []
    node_coords_list: list[list[float]] = []
    id_to_idx: dict[int, int] = {}
    for n_el in root.findall("Mesh/Nodes/node"):
        nid = int(n_el.get("id", "0"))
        xyz = [float(x.strip()) for x in (n_el.text or "").split(",")]
        id_to_idx[nid] = len(node_ids)
        node_ids.append(nid)
        node_coords_list.append(xyz)

    n_nodes = len(node_ids)
    coords = np.asarray(node_coords_list, dtype=np.float64) if n_nodes else np.zeros((0, 3))

    # 2. Load curves
    lc_points: dict[str, list[tuple[float, float]]] = {}
    for lc_el in root.findall("LoadData/load_controller"):
        lcid = lc_el.get("id", "")
        pts: list[tuple[float, float]] = []
        for pt_el in lc_el.findall("points/pt"):
            parts = [float(x.strip()) for x in (pt_el.text or "").split(",")]
            if len(parts) == 2:
                pts.append((parts[0], parts[1]))
        lc_points[lcid] = pts

    # 3. Check for FEBio reaction force log first so we evaluate applied forces at the SAME time!
    log_candidates = [
        rdir / f"{fpath.stem}_forces_smoke.log",
        rdir / f"{fpath.stem}_smoke.log",
        rdir / f"{fpath.stem}.log",
    ]
    eval_time: float | None = None
    febio_nodal_data: dict[int, tuple[float, ...]] = {}
    for cand in log_candidates:
        t_log, data_log = parse_febio_force_log(cand)
        if data_log:
            eval_time = t_log
            febio_nodal_data = data_log
            break

    # If no log time available, evaluate at end of full load step (time_steps * step_size)
    if eval_time is None:
        ts_el = root.find("Control/time_steps")
        ss_el = root.find("Control/step_size")
        try:
            eval_time = int((ts_el.text or "1").strip()) * float((ss_el.text or "1.0").strip())  # type: ignore[union-attr]
        except Exception:
            eval_time = 1.0

    def lc_scale(lc_id: str | None) -> float:
        if not lc_id or lc_id not in lc_points:
            return 1.0
        return _eval_load_curve_at_time(lc_points[lc_id], float(eval_time))

    # 4. NodeSets & Surfaces
    nodesets: dict[str, list[int]] = {}
    for ns_el in root.findall("Mesh/NodeSet"):
        nodesets[ns_el.get("name", "")] = _parse_int_list(ns_el.text)

    surfaces: dict[str, list[list[int]]] = {}
    for s_el in root.findall("Mesh/Surface"):
        faces: list[list[int]] = []
        for f_el in s_el:
            faces.append(_parse_int_list(f_el.text))
        surfaces[s_el.get("name", "")] = faces

    # 5. Compute exact nodal equivalent applied forces
    f_app = np.zeros((n_nodes, 3), dtype=np.float64)
    load_summaries: list[dict[str, Any]] = []
    surface_face_forces: list[dict[str, Any]] = []

    for sl_el in root.findall("Loads/surface_load"):
        lname = sl_el.get("name", "surface_load")
        ltype = sl_el.get("type", "")
        sname = sl_el.get("surface", "")
        faces = surfaces.get(sname, [])
        load_total = np.zeros(3, dtype=np.float64)
        total_area = 0.0

        if ltype == "pressure":
            p_el = sl_el.find("pressure")
            p_val = float((p_el.text or "0").strip()) if p_el is not None else 0.0
            scale = lc_scale(p_el.get("lc") if p_el is not None else None)
            p_eff = p_val * scale
            for face in faces:
                if len(face) < 3 or any(n not in id_to_idx for n in face[:3]):
                    continue
                i0, i1, i2 = id_to_idx[face[0]], id_to_idx[face[1]], id_to_idx[face[2]]
                v0, v1, v2 = coords[i0], coords[i1], coords[i2]
                cross = np.cross(v1 - v0, v2 - v0)
                area = 0.5 * float(np.linalg.norm(cross))
                if area <= 1e-18:
                    continue
                n_hat = cross / (2.0 * area)
                # Positive pressure acts opposite outward normal
                face_force = -p_eff * area * n_hat
                f_app[i0] += face_force / 3.0
                f_app[i1] += face_force / 3.0
                f_app[i2] += face_force / 3.0
                load_total += face_force
                total_area += area
                c = (v0 + v1 + v2) / 3.0
                surface_face_forces.append(
                    {
                        "load": lname,
                        "c": [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)],
                        "f": [round(float(face_force[0]), 5), round(float(face_force[1]), 5), round(float(face_force[2]), 5)],
                        "mag": round(float(np.linalg.norm(face_force)), 5),
                        "area": round(area, 5),
                    }
                )
        elif ltype == "traction":
            sc_el = sl_el.find("scale")
            sc_val = float((sc_el.text or "1").strip()) if sc_el is not None else 1.0
            sc_lc = lc_scale(sc_el.get("lc") if sc_el is not None else None)
            tr_el = sl_el.find("traction")
            t_vec = np.asarray(
                [float(x.strip()) for x in (tr_el.text or "0,0,0").split(",")], dtype=np.float64
            )
            t_eff = t_vec * sc_val * sc_lc
            for face in faces:
                if len(face) < 3 or any(n not in id_to_idx for n in face[:3]):
                    continue
                i0, i1, i2 = id_to_idx[face[0]], id_to_idx[face[1]], id_to_idx[face[2]]
                v0, v1, v2 = coords[i0], coords[i1], coords[i2]
                area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
                if area <= 1e-18:
                    continue
                face_force = area * t_eff
                f_app[i0] += face_force / 3.0
                f_app[i1] += face_force / 3.0
                f_app[i2] += face_force / 3.0
                load_total += face_force
                total_area += area
                c = (v0 + v1 + v2) / 3.0
                surface_face_forces.append(
                    {
                        "load": lname,
                        "c": [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)],
                        "f": [round(float(face_force[0]), 5), round(float(face_force[1]), 5), round(float(face_force[2]), 5)],
                        "mag": round(float(np.linalg.norm(face_force)), 5),
                        "area": round(area, 5),
                    }
                )

        load_summaries.append(
            {
                "name": lname,
                "type": ltype,
                "target": sname,
                "face_count": len(faces),
                "total_area": round(total_area, 4),
                "resultant_force": [round(float(x), 5) for x in load_total],
                "resultant_magnitude": round(float(np.linalg.norm(load_total)), 5),
            }
        )

    dof_map = {"x": 0, "y": 1, "z": 2}
    for nl_el in root.findall("Loads/nodal_load"):
        lname = nl_el.get("name", "nodal_load")
        ns_name = nl_el.get("node_set", "")
        dof_el = nl_el.find("dof")
        sc_el = nl_el.find("scale")
        dof_axis = (dof_el.text or "z").strip() if dof_el is not None else "z"
        sc_val = float((sc_el.text or "0").strip()) if sc_el is not None else 0.0
        sc_lc = lc_scale(sc_el.get("lc") if sc_el is not None else None)
        f_val = sc_val * sc_lc
        nids = nodesets.get(ns_name, [])
        load_total = np.zeros(3, dtype=np.float64)
        axis_idx = dof_map.get(dof_axis, 2)
        for nid in nids:
            if nid in id_to_idx:
                f_app[id_to_idx[nid], axis_idx] += f_val
                load_total[axis_idx] += f_val
        load_summaries.append(
            {
                "name": lname,
                "type": "nodal_load",
                "target": ns_name,
                "node_count": len(nids),
                "resultant_force": [round(float(x), 5) for x in load_total],
                "resultant_magnitude": round(float(np.linalg.norm(load_total)), 5),
            }
        )

    # 6. Constrained boundary nodes
    bc_flags = np.zeros(n_nodes, dtype=np.int8)  # 0=free, 1=fixed, 2=prescribed
    for bc_el in root.findall("Boundary/bc"):
        btype = bc_el.get("type", "")
        ns_name = bc_el.get("node_set", "")
        flag = 2 if "prescribed" in btype else 1
        for nid in nodesets.get(ns_name, []):
            if nid in id_to_idx:
                bc_flags[id_to_idx[nid]] = max(bc_flags[id_to_idx[nid]], flag)

    # 7. FEBio computed reactions & displacements (if parsed from log)
    f_react = np.zeros((n_nodes, 3), dtype=np.float64)
    disp = np.zeros((n_nodes, 3), dtype=np.float64)
    has_reactions = len(febio_nodal_data) > 0
    if has_reactions:
        for nid, vals in febio_nodal_data.items():
            if nid in id_to_idx:
                idx = id_to_idx[nid]
                disp[idx] = vals[:3]
                f_react[idx] = vals[3:6]

    f_app_mag = np.linalg.norm(f_app, axis=1)
    f_react_mag = np.linalg.norm(f_react, axis=1)
    # Zero out tiny solver convergence-residual dust (< 1e-4 of peak) on unloaded free nodes
    if has_reactions and float(f_react_mag.max()) > 0.0:
        noise_floor = float(f_react_mag.max()) * 1.0e-4
        small_mask = f_react_mag < noise_floor
        f_react[small_mask] = 0.0
        f_react_mag[small_mask] = 0.0
    disp_mag = np.linalg.norm(disp, axis=1)
    combined_mag = f_app_mag + f_react_mag

    # 8. Optional heterogeneous Young's modulus E distribution from <MeshData><ElementData>
    modulus_points: list[dict[str, Any]] = []
    modulus_grids: dict[str, Any] | None = None
    modulus_stats: dict[str, float] | None = None

    e_map_names = set()
    for m_el in root.findall("Material/material"):
        e_el = m_el.find("E")
        if e_el is not None and e_el.get("type") == "map" and e_el.text:
            e_map_names.add(e_el.text.strip())

    if e_map_names:
        elem_sets_conn: dict[str, list[list[int]]] = {}
        for es_el in root.findall("Mesh/Elements"):
            es_name = es_el.get("name", "")
            elem_sets_conn[es_name] = [_parse_int_list(e.text)[:4] for e in es_el.findall("elem")]

        e_centroids_list: list[np.ndarray] = []
        e_vals_list: list[float] = []
        for ed_el in root.findall("MeshData/ElementData"):
            if ed_el.get("name", "") not in e_map_names:
                continue
            conns = elem_sets_conn.get(ed_el.get("elem_set", ""), [])
            for el in ed_el.findall("elem"):
                lid = int(el.get("lid", "0"))
                if 1 <= lid <= len(conns):
                    nids = conns[lid - 1]
                    if all(n in id_to_idx for n in nids):
                        c = np.mean([coords[id_to_idx[n]] for n in nids], axis=0)
                        e_centroids_list.append(c)
                        e_vals_list.append(float((el.text or "0").strip()))

        if e_vals_list:
            ec = np.asarray(e_centroids_list, dtype=np.float64)
            ev = np.asarray(e_vals_list, dtype=np.float64)
            modulus_stats = {
                "min": round(float(ev.min()), 4),
                "median": round(float(np.median(ev)), 4),
                "max": round(float(ev.max()), 4),
                "count": int(len(ev)),
            }
            modulus_grids = {
                "xy": _build_2d_heatmap_grid(ec, ev, 0, 1),
                "xz": _build_2d_heatmap_grid(ec, ev, 0, 2),
                "yz": _build_2d_heatmap_grid(ec, ev, 1, 2),
            }
            # Deterministic stride downsampling for 3D point cloud if > 3000 elements
            step = max(1, len(ev) // 3000)
            for k in range(0, len(ev), step):
                modulus_points.append(
                    {
                        "x": round(float(ec[k, 0]), 3),
                        "y": round(float(ec[k, 1]), 3),
                        "z": round(float(ec[k, 2]), 3),
                        "v": round(float(ev[k]), 3),
                    }
                )

    # 9. Build compact node list for interactive 3D + 2D hover inspection
    # Always include ALL loaded & constrained nodes; deterministically subsample interior free nodes if > 2500
    active_mask = (f_app_mag > 0.0) | (f_react_mag > 0.0) | (bc_flags > 0)
    active_indices = np.nonzero(active_mask)[0]
    free_indices = np.nonzero(~active_mask)[0]
    if len(free_indices) > 2000:
        stride = max(1, len(free_indices) // 2000)
        free_indices = free_indices[::stride]
    kept_indices = np.sort(np.concatenate([active_indices, free_indices]))

    nodes_payload = [
        {
            "id": int(node_ids[i]),
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "z": round(float(coords[i, 2]), 4),
            "bc": int(bc_flags[i]),
            "fa": [round(float(f_app[i, 0]), 5), round(float(f_app[i, 1]), 5), round(float(f_app[i, 2]), 5)],
            "fa_mag": round(float(f_app_mag[i]), 5),
            "fr": [round(float(f_react[i, 0]), 5), round(float(f_react[i, 1]), 5), round(float(f_react[i, 2]), 5)],
            "fr_mag": round(float(f_react_mag[i]), 5),
            "u_mag": round(float(disp_mag[i]), 6),
        }
        for i in kept_indices.tolist()
    ]

    total_applied = f_app.sum(axis=0)
    total_reaction = f_react.sum(axis=0)
    # Note: for prescribed displacement BCs with zero external loads, reaction forces occur on both fixed & prescribed ends (sum ~ 0).
    force_balance_res = (
        float(np.linalg.norm(total_applied + total_reaction)) if has_reactions else None
    )

    units_dict = manifest_data.get("units", {"length": "mm", "force": "N", "mass": "tonne", "time": "s"})
    stress_unit = "MPa" if units_dict.get("length") == "mm" and units_dict.get("force") == "N" else f"{units_dict.get('force', 'N')}/{units_dict.get('length', 'mm')}^2"

    result: dict[str, Any] = {
        "case_name": manifest_data.get("case_name", fpath.stem),
        "feb_file": fpath.name,
        "eval_time": round(float(eval_time), 6),
        "has_reactions": has_reactions,
        "units": {
            "length": units_dict.get("length", "mm"),
            "force": units_dict.get("force", "N"),
            "stress": stress_unit,
        },
        "bbox": {
            "min": [round(float(x), 4) for x in coords.min(axis=0)] if n_nodes else [0, 0, 0],
            "max": [round(float(x), 4) for x in coords.max(axis=0)] if n_nodes else [0, 0, 0],
            "extents": [round(float(x), 4) for x in (coords.max(axis=0) - coords.min(axis=0))] if n_nodes else [0, 0, 0],
        },
        "summary": {
            "total_nodes": n_nodes,
            "loaded_nodes": int(np.sum(f_app_mag > 0.0)),
            "constrained_nodes": int(np.sum(bc_flags > 0)),
            "reaction_nodes": int(np.sum(f_react_mag > 1e-12)),
            "total_applied_force": [round(float(x), 5) for x in total_applied],
            "total_applied_magnitude": round(float(np.linalg.norm(total_applied)), 5),
            "max_nodal_applied_force": round(float(f_app_mag.max()) if n_nodes else 0.0, 5),
            "total_reaction_force": [round(float(x), 5) for x in total_reaction] if has_reactions else None,
            "total_reaction_magnitude": round(float(np.linalg.norm(total_reaction)), 5) if has_reactions else None,
            "max_nodal_reaction_force": round(float(f_react_mag.max()) if has_reactions else 0.0, 5),
            "force_balance_residual": round(force_balance_res, 5) if force_balance_res is not None else None,
            "max_displacement": round(float(disp_mag.max()) if has_reactions else 0.0, 6),
        },
        "loads": load_summaries,
        "grids": {
            "applied": {
                "xy": _build_2d_heatmap_grid(coords, f_app_mag, 0, 1),
                "xz": _build_2d_heatmap_grid(coords, f_app_mag, 0, 2),
                "yz": _build_2d_heatmap_grid(coords, f_app_mag, 1, 2),
            },
            "reaction": (
                {
                    "xy": _build_2d_heatmap_grid(coords, f_react_mag, 0, 1),
                    "xz": _build_2d_heatmap_grid(coords, f_react_mag, 0, 2),
                    "yz": _build_2d_heatmap_grid(coords, f_react_mag, 1, 2),
                }
                if has_reactions
                else None
            ),
            "combined": {
                "xy": _build_2d_heatmap_grid(coords, combined_mag, 0, 1),
                "xz": _build_2d_heatmap_grid(coords, combined_mag, 0, 2),
                "yz": _build_2d_heatmap_grid(coords, combined_mag, 1, 2),
            },
            "modulus": modulus_grids,
        },
        "modulus_stats": modulus_stats,
        "modulus_points": modulus_points,
        "nodes": nodes_payload,
        "surface_face_forces": surface_face_forces[:1000],
    }

    if save_json:
        out_file = rdir / "force_heatmap.json"
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result
