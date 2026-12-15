"""Conservative STL repair with explicit change logging and volume-drift gating."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from pydantic import BaseModel, Field

from febprep.errors import Diagnostic, ErrorCode, FebPrepError, Severity
from febprep.spec import UnitsSpec
from febprep.stl_check import (
    StlCheckReport,
    _weld_vertices_for_topology,
    check_stl,
    load_raw_stl,
)


class RepairAction(BaseModel):
    step: str
    detail: str
    before: dict[str, Any] = Field(default_factory=dict)
    after: dict[str, Any] = Field(default_factory=dict)


class StlRepairReport(BaseModel):
    input_path: str
    output_path: str
    policy: Literal["none", "conservative", "strict"]
    repaired: bool
    used_pymeshfix: bool = False
    before: StlCheckReport
    after: StlCheckReport
    before_volume_ref: float | None = None
    after_volume: float | None = None
    volume_change_pct: float | None = None
    actions: list[RepairAction] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def _centroid_shifted_volume(vertices: np.ndarray, faces: np.ndarray) -> float | None:
    """Shift-invariant signed-volume magnitude estimate (exact for closed meshes)."""
    if len(vertices) == 0 or len(faces) == 0:
        return None
    v = vertices - vertices.mean(axis=0, keepdims=True)
    tris = v[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    vol = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], cross)) / 6.0)
    return abs(vol)


def _try_pymeshfix(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Invoke optional pymeshfix extra if installed; return None if unavailable."""
    try:
        import pymeshfix  # type: ignore[import-not-found]
    except ImportError:
        return None
    fixer = pymeshfix.MeshFix(vertices, faces)
    fixer.repair(verbose=False)
    return np.asarray(fixer.v, dtype=np.float64), np.asarray(fixer.f, dtype=np.int64)


def _fix_winding_deterministic(faces: np.ndarray) -> tuple[np.ndarray, int]:
    """Propagate consistent triangle winding across manifold edges via BFS (zero networkx dependency)."""
    if len(faces) == 0:
        return faces, 0
    out = faces.copy()
    edge_faces: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(out.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append((fi, u, v))

    # Build adjacency only across manifold edges (shared by exactly 2 faces)
    adj: dict[int, list[tuple[int, bool]]] = defaultdict(list)
    for incident in edge_faces.values():
        if len(incident) == 2:
            (f0, u0, v0), (f1, u1, v1) = incident
            same_dir = (u0 == u1 and v0 == v1)
            adj[f0].append((f1, same_dir))
            adj[f1].append((f0, same_dir))

    visited = np.zeros(len(out), dtype=bool)
    flipped = 0
    for start in range(len(out)):
        if visited[start]:
            continue
        visited[start] = True
        q = deque([(start, False)])
        while q:
            curr, curr_flipped = q.popleft()
            for nb, same_dir in adj.get(curr, ()):
                if visited[nb]:
                    continue
                visited[nb] = True
                # If curr and nb traversed the shared edge in the same direction originally,
                # one of them must be flipped relative to the other.
                nb_flipped = (not curr_flipped) if same_dir else curr_flipped
                if nb_flipped:
                    out[nb, 1], out[nb, 2] = out[nb, 2], out[nb, 1]
                    flipped += 1
                q.append((nb, nb_flipped))
    return out, flipped


def _fill_simple_holes_deterministic(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deterministically cap simple closed boundary loops with consistent winding.

    A directed boundary half-edge (u -> v) belongs to exactly one face, so the capping
    face must traverse the reverse edge (v -> u) to preserve consistent orientation.
    - 3-vertex loop: single triangle (c0, c2, c1) -> wait: reversed cycle!
    - k-vertex loop (k >= 4): fan from loop centroid vertex.
    """
    if len(faces) == 0:
        return vertices, faces, 0

    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    directed = np.vstack([e0, e1, e2])
    undir_counts = Counter(map(tuple, np.sort(directed, axis=1).tolist()))

    # Collect directed boundary edges (u, v) whose undirected edge has multiplicity 1
    next_map: dict[int, list[int]] = defaultdict(list)
    for u, v in directed.tolist():
        key = (u, v) if u < v else (v, u)
        if undir_counts[key] == 1:
            # Cap triangle must traverse (v -> u) so interior edge is opposite existing (u -> v)
            next_map[v].append(u)

    if not next_map:
        return vertices, faces, 0

    # Only fill manifold simple boundary loops (out-degree == 1 for every vertex in loop)
    visited_edges: set[tuple[int, int]] = set()
    new_verts: list[np.ndarray] = []
    new_faces: list[list[int]] = []
    n_orig_verts = len(vertices)

    for start in sorted(next_map.keys()):
        if len(next_map[start]) != 1:
            continue
        nxt = next_map[start][0]
        if (start, nxt) in visited_edges:
            continue

        loop = [start]
        curr = start
        closed = False
        while True:
            outs = next_map.get(curr, [])
            if len(outs) != 1:
                break
            nb = outs[0]
            if (curr, nb) in visited_edges:
                break
            visited_edges.add((curr, nb))
            if nb == start:
                closed = True
                break
            if nb in loop:
                break
            loop.append(nb)
            curr = nb

        if not closed or len(loop) < 3:
            continue

        if len(loop) == 3:
            new_faces.append([loop[0], loop[1], loop[2]])
        else:
            center_idx = n_orig_verts + len(new_verts)
            center_pt = vertices[loop].mean(axis=0)
            new_verts.append(center_pt)
            for i in range(len(loop)):
                a = loop[i]
                b = loop[(i + 1) % len(loop)]
                new_faces.append([a, b, center_idx])

    if not new_faces:
        return vertices, faces, 0

    out_verts = np.vstack([vertices, np.asarray(new_verts, dtype=np.float64)]) if new_verts else vertices
    out_faces = np.vstack([faces, np.asarray(new_faces, dtype=np.int64)])
    return out_verts, out_faces, len(new_faces)


def _export_deterministic_stl(mesh: trimesh.Trimesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use binary STL with fixed deterministic header/ordering
    data = trimesh.exchange.stl.export_stl(mesh)
    path.write_bytes(data)


def repair_stl(
    input_path: Path | str,
    output_path: Path | str,
    units: UnitsSpec,
    *,
    policy: Literal["none", "conservative", "strict"] = "conservative",
    max_volume_change_pct: float = 2.0,
    allow_multiple_components: bool = False,
    degenerate_area_tol: float = 1.0e-12,
    duplicate_vertex_tol: float = 1.0e-9,
    bbox_warn_min_mm: float = 0.1,
    bbox_warn_max_mm: float = 10000.0,
) -> StlRepairReport:
    """Check and (optionally) conservatively repair an STL, logging every change.

    Raises FebPrepError with a stable ErrorCode if the mesh cannot satisfy checks
    within the configured policy and volume-change threshold.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)

    before = check_stl(
        in_path,
        units,
        allow_multiple_components=allow_multiple_components,
        degenerate_area_tol=degenerate_area_tol,
        duplicate_vertex_tol=duplicate_vertex_tol,
        bbox_warn_min_mm=bbox_warn_min_mm,
        bbox_warn_max_mm=bbox_warn_max_mm,
    )

    actions: list[RepairAction] = []
    diagnostics: list[Diagnostic] = list(before.diagnostics)
    used_pymeshfix = False

    if policy in ("none", "strict"):
        if not before.passed:
            first_err = next(d for d in before.diagnostics if d.severity == Severity.ERROR)
            raise FebPrepError(
                first_err.code,
                f"STL failed check under policy='{policy}': {first_err.message}",
                stage="stl_repair",
                context={"before": before.model_dump()},
                diagnostics=before.diagnostics,
            )
        mesh = load_raw_stl(in_path, stl_scale=units.stl_scale)
        _export_deterministic_stl(mesh, out_path)
        after = check_stl(
            out_path,
            UnitsSpec(
                length=units.length,
                force=units.force,
                mass=units.mass,
                time=units.time,
                stl_scale=1.0,
            ),
            allow_multiple_components=allow_multiple_components,
            degenerate_area_tol=degenerate_area_tol,
            duplicate_vertex_tol=duplicate_vertex_tol,
            bbox_warn_min_mm=bbox_warn_min_mm,
            bbox_warn_max_mm=bbox_warn_max_mm,
        )
        return StlRepairReport(
            input_path=str(in_path),
            output_path=str(out_path),
            policy=policy,
            repaired=False,
            before=before,
            after=after,
            before_volume_ref=before.volume,
            after_volume=after.volume,
            volume_change_pct=0.0 if before.volume else None,
            actions=actions,
            diagnostics=after.diagnostics,
        )

    # policy == "conservative"
    raw_mesh = load_raw_stl(in_path, stl_scale=units.stl_scale)
    raw_verts = np.asarray(raw_mesh.vertices, dtype=np.float64)
    raw_faces = np.asarray(raw_mesh.faces, dtype=np.int64)
    before_vol_ref = before.volume if before.volume is not None else _centroid_shifted_volume(raw_verts, raw_faces)

    if before.passed:
        # Check outward orientation without modifying geometry if already outward
        w_verts, w_faces = _weld_vertices_for_topology(raw_verts, raw_faces, duplicate_vertex_tol)
        mesh = trimesh.Trimesh(vertices=w_verts, faces=w_faces, process=False)
        if mesh.volume < 0:
            mesh.invert()
            actions.append(
                RepairAction(
                    step="fix_inversion",
                    detail="Flipped globally inverted face winding so surface normals point outward.",
                    before={"signed_volume": float(-mesh.volume)},
                    after={"signed_volume": float(mesh.volume)},
                )
            )
        _export_deterministic_stl(mesh, out_path)
        after = check_stl(
            out_path,
            UnitsSpec(
                length=units.length,
                force=units.force,
                mass=units.mass,
                time=units.time,
                stl_scale=1.0,
            ),
            allow_multiple_components=allow_multiple_components,
            degenerate_area_tol=degenerate_area_tol,
            duplicate_vertex_tol=duplicate_vertex_tol,
            bbox_warn_min_mm=bbox_warn_min_mm,
            bbox_warn_max_mm=bbox_warn_max_mm,
        )
        return StlRepairReport(
            input_path=str(in_path),
            output_path=str(out_path),
            policy=policy,
            repaired=len(actions) > 0,
            before=before,
            after=after,
            before_volume_ref=before_vol_ref,
            after_volume=after.volume,
            volume_change_pct=0.0 if before_vol_ref else None,
            actions=actions,
            diagnostics=after.diagnostics,
        )

    # Perform conservative repair steps, logging every change
    verts, faces = _weld_vertices_for_topology(raw_verts, raw_faces, duplicate_vertex_tol)
    if len(verts) != len(raw_verts):
        actions.append(
            RepairAction(
                step="weld_vertices",
                detail=f"Welded coincident vertices within tol={duplicate_vertex_tol:g}.",
                before={"vertex_count": int(len(raw_verts))},
                after={"vertex_count": int(len(verts))},
            )
        )

    # Remove degenerate faces
    tris = verts[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    dup_v = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    keep_mask = (areas > degenerate_area_tol) & (~dup_v)
    removed_degen = int(np.sum(~keep_mask))
    if removed_degen > 0:
        before_fc = int(len(faces))
        faces = faces[keep_mask]
        actions.append(
            RepairAction(
                step="remove_degenerate_faces",
                detail=f"Removed {removed_degen} degenerate triangle(s).",
                before={"face_count": before_fc},
                after={"face_count": int(len(faces))},
            )
        )

    # Remove duplicate faces (same sorted vertex triple)
    if len(faces) > 0:
        sorted_f = np.sort(faces, axis=1)
        _, first_f_idx = np.unique(sorted_f, axis=0, return_index=True)
        first_f_idx = np.sort(first_f_idx)
        removed_dup = int(len(faces) - len(first_f_idx))
        if removed_dup > 0:
            before_fc = int(len(faces))
            faces = faces[first_f_idx]
            actions.append(
                RepairAction(
                    step="remove_duplicate_faces",
                    detail=f"Removed {removed_dup} duplicate face(s).",
                    before={"face_count": before_fc},
                    after={"face_count": int(len(faces))},
                )
            )

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    # Remove unreferenced vertices
    before_vc = int(len(mesh.vertices))
    mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) != before_vc:
        actions.append(
            RepairAction(
                step="remove_unreferenced_vertices",
                detail=f"Removed {before_vc - len(mesh.vertices)} unreferenced vertex/vertices.",
                before={"vertex_count": before_vc},
                after={"vertex_count": int(len(mesh.vertices))},
            )
        )

    # Fix winding & outward normals (pure Python BFS, zero networkx dependency)
    fixed_f, n_flipped = _fix_winding_deterministic(np.asarray(mesh.faces, dtype=np.int64))
    mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices, dtype=np.float64), faces=fixed_f, process=False)
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    if n_flipped > 0 or not before.is_winding_consistent:
        actions.append(
            RepairAction(
                step="fix_normals",
                detail=f"Enforced consistent face winding ({n_flipped} face(s) flipped) and outward orientation.",
                before={"winding_consistent": before.is_winding_consistent},
                after={"winding_consistent": bool(mesh.is_winding_consistent), "flipped_faces": n_flipped},
            )
        )

    # Fill simple boundary holes if still open
    if not mesh.is_watertight:
        before_fc = int(len(mesh.faces))
        filled_v, filled_f, added_faces = _fill_simple_holes_deterministic(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int64),
        )
        if added_faces > 0:
            filled_f, _ = _fix_winding_deterministic(filled_f)
            mesh = trimesh.Trimesh(vertices=filled_v, faces=filled_f, process=False)
            if mesh.is_watertight and mesh.volume < 0:
                mesh.invert()
            actions.append(
                RepairAction(
                    step="fill_holes",
                    detail=f"Capped simple boundary loop(s) by adding {added_faces} triangle(s).",
                    before={"face_count": before_fc, "is_watertight": False},
                    after={"face_count": int(len(mesh.faces)), "is_watertight": bool(mesh.is_watertight)},
                )
            )

    # Write intermediate result and inspect
    _export_deterministic_stl(mesh, out_path)
    unit_unscaled = UnitsSpec(
        length=units.length,
        force=units.force,
        mass=units.mass,
        time=units.time,
        stl_scale=1.0,
    )
    after = check_stl(
        out_path,
        unit_unscaled,
        allow_multiple_components=allow_multiple_components,
        degenerate_area_tol=degenerate_area_tol,
        duplicate_vertex_tol=duplicate_vertex_tol,
        bbox_warn_min_mm=bbox_warn_min_mm,
        bbox_warn_max_mm=bbox_warn_max_mm,
    )

    # Optional pymeshfix fallback only if still failing and extra is installed
    if not after.passed:
        pmf_result = _try_pymeshfix(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int64),
        )
        if pmf_result is not None:
            used_pymeshfix = True
            pmf_v, pmf_f = pmf_result
            actions.append(
                RepairAction(
                    step="pymeshfix_repair",
                    detail="Applied optional pymeshfix topological repair.",
                    before={
                        "vertex_count": int(len(mesh.vertices)),
                        "face_count": int(len(mesh.faces)),
                        "is_watertight": after.is_watertight,
                        "self_intersections": after.self_intersection_count,
                    },
                    after={
                        "vertex_count": int(len(pmf_v)),
                        "face_count": int(len(pmf_f)),
                    },
                )
            )
            mesh = trimesh.Trimesh(vertices=pmf_v, faces=pmf_f, process=False)
            if mesh.is_watertight and mesh.volume < 0:
                mesh.invert()
            _export_deterministic_stl(mesh, out_path)
            after = check_stl(
                out_path,
                unit_unscaled,
                allow_multiple_components=allow_multiple_components,
                degenerate_area_tol=degenerate_area_tol,
                duplicate_vertex_tol=duplicate_vertex_tol,
                bbox_warn_min_mm=bbox_warn_min_mm,
                bbox_warn_max_mm=bbox_warn_max_mm,
            )

    # Compute volume drift
    vol_change_pct: float | None = None
    if before_vol_ref is not None and before_vol_ref > 0 and after.volume is not None:
        vol_change_pct = abs(after.volume - before_vol_ref) / before_vol_ref * 100.0
        if vol_change_pct > max_volume_change_pct:
            diag = Diagnostic(
                code=ErrorCode.E_STL_REPAIR_VOL_DRIFT,
                severity=Severity.ERROR,
                stage="stl_repair",
                message=(
                    f"STL repair altered volume by {vol_change_pct:.3f}% "
                    f"(limit {max_volume_change_pct:.3f}%; before={before_vol_ref:.6g}, after={after.volume:.6g})."
                ),
                context={
                    "before_volume": before_vol_ref,
                    "after_volume": after.volume,
                    "volume_change_pct": vol_change_pct,
                    "max_volume_change_pct": max_volume_change_pct,
                },
            )
            raise FebPrepError(
                ErrorCode.E_STL_REPAIR_VOL_DRIFT,
                diag.message,
                stage="stl_repair",
                context=diag.context,
                diagnostics=[*after.diagnostics, diag],
            )

    if not after.passed:
        first_err = next(d for d in after.diagnostics if d.severity == Severity.ERROR)
        raise FebPrepError(
            first_err.code,
            f"STL remains invalid after conservative repair: {first_err.message}",
            stage="stl_repair",
            context={
                "before": before.model_dump(),
                "after": after.model_dump(),
                "actions": [a.model_dump() for a in actions],
                "used_pymeshfix": used_pymeshfix,
            },
            diagnostics=after.diagnostics,
        )

    return StlRepairReport(
        input_path=str(in_path),
        output_path=str(out_path),
        policy=policy,
        repaired=len(actions) > 0,
        used_pymeshfix=used_pymeshfix,
        before=before,
        after=after,
        before_volume_ref=before_vol_ref,
        after_volume=after.volume,
        volume_change_pct=vol_change_pct,
        actions=actions,
        diagnostics=after.diagnostics,
    )
