"""STL geometry inspection: watertightness, manifoldness, self-intersections, components, units/bbox sanity."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from pydantic import BaseModel, Field
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from febprep.errors import Diagnostic, ErrorCode, FebPrepError, Severity
from febprep.spec import UnitsSpec


class StlCheckReport(BaseModel):
    path: str
    units_length: str
    stl_scale: float
    raw_vertex_count: int
    merged_vertex_count: int
    face_count: int
    component_count: int
    degenerate_face_count: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    self_intersection_count: int
    is_watertight: bool
    is_manifold: bool
    is_winding_consistent: bool
    volume: float | None = None
    surface_area: float
    bbox_min: list[float]
    bbox_max: list[float]
    extents: list[float]
    extents_mm: list[float]
    passed: bool
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def load_raw_stl(path: Path | str, stl_scale: float = 1.0) -> trimesh.Trimesh:
    """Load an STL without silent mesh cleanup; apply explicit stl_scale if != 1.0."""
    stl_path = Path(path)
    if not stl_path.is_file():
        raise FebPrepError(
            ErrorCode.E_STL_LOAD_FAILED,
            f"STL file not found: {stl_path}",
            stage="stl_check",
            context={"path": str(stl_path)},
        )
    try:
        loaded = trimesh.load(str(stl_path), force="mesh", process=False)
    except Exception as exc:
        raise FebPrepError(
            ErrorCode.E_STL_LOAD_FAILED,
            f"Failed to load STL '{stl_path}': {exc}",
            stage="stl_check",
            context={"path": str(stl_path)},
        ) from exc

    if not isinstance(loaded, trimesh.Trimesh):
        raise FebPrepError(
            ErrorCode.E_STL_LOAD_FAILED,
            f"Loaded geometry is not a triangle mesh ({type(loaded).__name__}): {stl_path}",
            stage="stl_check",
            context={"path": str(stl_path)},
        )

    if stl_scale != 1.0:
        loaded = loaded.copy()
        loaded.vertices = np.asarray(loaded.vertices, dtype=np.float64) * float(stl_scale)
    else:
        loaded = loaded.copy()
        loaded.vertices = np.asarray(loaded.vertices, dtype=np.float64)
    return loaded


def _weld_vertices_for_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically weld coincident vertices within `tol` on a copy for topology analysis."""
    if len(vertices) == 0:
        return vertices.copy(), faces.copy()
    if tol <= 0:
        uniq, inv = np.unique(vertices, axis=0, return_inverse=True)
        return uniq, inv[faces]
    quant = np.round(vertices / tol).astype(np.int64)
    _, first_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    # Canonical ordering by first occurrence so vertex order stays stable
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    welded_verts = vertices[first_idx[order]]
    welded_faces = remap[inv[faces]]
    return welded_verts, welded_faces


def _edge_incidence_stats(faces: np.ndarray) -> tuple[int, int, bool]:
    """Return (boundary_edge_count, non_manifold_edge_count, winding_consistent)."""
    if len(faces) == 0:
        return 0, 0, False
    # Filter out topologically collapsed faces before edge counting
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    vfaces = faces[valid]
    if len(vfaces) == 0:
        return 0, 0, False

    e0 = vfaces[:, [0, 1]]
    e1 = vfaces[:, [1, 2]]
    e2 = vfaces[:, [2, 0]]
    directed = np.vstack([e0, e1, e2])
    undirected = np.sort(directed, axis=1)

    # Count undirected edge multiplicities
    undir_tuples = list(map(tuple, undirected.tolist()))
    undir_counts = Counter(undir_tuples)

    boundary_edges = sum(1 for c in undir_counts.values() if c == 1)
    non_manifold_edges = sum(1 for c in undir_counts.values() if c > 2)

    # Winding consistency: every interior manifold edge (count == 2) must appear once in each direction
    dir_counts = Counter(map(tuple, directed.tolist()))
    winding_consistent = True
    for (u, v), cnt in undir_counts.items():
        if cnt == 2:
            if dir_counts.get((u, v), 0) != 1 or dir_counts.get((v, u), 0) != 1:
                winding_consistent = False
                break

    return boundary_edges, non_manifold_edges, winding_consistent


def _segment_triangle_intersect(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-10,
) -> np.ndarray:
    """Vectorized Möller-Trumbore segment-triangle intersection test.

    Returns boolean mask for each row i where open/closed segment (p0[i], p1[i])
    strictly pierces triangle (v0[i], v1[i], v2[i]).
    """
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    non_parallel = np.abs(a) > eps
    safe_a = np.where(non_parallel, a, 1.0)
    f = 1.0 / safe_a
    s = p0 - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    return (
        non_parallel
        & (u >= -eps)
        & (v >= -eps)
        & ((u + v) <= 1.0 + eps)
        & (t > eps)
        & (t < 1.0 - eps)
    )


def count_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_report: int = 50,
) -> tuple[int, list[tuple[int, int]]]:
    """Detect non-adjacent triangle-triangle self-intersections deterministically.

    Uses sweep-and-prune on face AABBs along the longest spread axis, followed by
    vectorized segment-triangle intersection tests. Zero external C dependencies.
    """
    n_faces = len(faces)
    if n_faces < 2:
        return 0, []

    tris = vertices[faces]  # (F, 3, 3)
    fmin = tris.min(axis=1)  # (F, 3)
    fmax = tris.max(axis=1)  # (F, 3)

    # Pick axis with largest spread for sweep-and-prune
    spreads = fmax.max(axis=0) - fmin.min(axis=0)
    axis = int(np.argmax(spreads))
    other_axes = [a for a in (0, 1, 2) if a != axis]

    order = np.argsort(fmin[:, axis], kind="mergesort")
    sorted_min = fmin[order]
    sorted_max = fmax[order]
    sorted_faces = faces[order]

    # Collect AABB-overlapping candidate pairs that share NO vertices
    cand_i: list[np.ndarray] = []
    cand_j: list[np.ndarray] = []

    min_a = sorted_min[:, axis]
    max_a = sorted_max[:, axis]
    oa0, oa1 = other_axes

    # Right endpoint index for each interval via searchsorted
    right_idx = np.searchsorted(min_a, max_a, side="right")

    for i in range(n_faces - 1):
        r = int(right_idx[i])
        if r <= i + 1:
            continue
        js = np.arange(i + 1, r, dtype=np.int64)
        # Check overlap on remaining 2 axes
        ov = (
            (sorted_min[js, oa0] <= sorted_max[i, oa0])
            & (sorted_max[js, oa0] >= sorted_min[i, oa0])
            & (sorted_min[js, oa1] <= sorted_max[i, oa1])
            & (sorted_max[js, oa1] >= sorted_min[i, oa1])
        )
        js = js[ov]
        if len(js) == 0:
            continue
        # Exclude pairs sharing any vertex (adjacent triangles)
        fi = sorted_faces[i]
        fj = sorted_faces[js]
        shared = (
            (fj[:, 0] == fi[0]) | (fj[:, 0] == fi[1]) | (fj[:, 0] == fi[2])
            | (fj[:, 1] == fi[0]) | (fj[:, 1] == fi[1]) | (fj[:, 1] == fi[2])
            | (fj[:, 2] == fi[0]) | (fj[:, 2] == fi[1]) | (fj[:, 2] == fi[2])
        )
        js = js[~shared]
        if len(js) > 0:
            cand_i.append(np.full(len(js), i, dtype=np.int64))
            cand_j.append(js)

    if not cand_i:
        return 0, []

    idx_i = order[np.concatenate(cand_i)]
    idx_j = order[np.concatenate(cand_j)]

    ti = tris[idx_i]  # (P, 3, 3)
    tj = tris[idx_j]  # (P, 3, 3)

    # Test all 3 edges of ti against tj and all 3 edges of tj against ti
    hit = np.zeros(len(idx_i), dtype=bool)
    edges = ((0, 1), (1, 2), (2, 0))
    for a, b in edges:
        hit |= _segment_triangle_intersect(ti[:, a], ti[:, b], tj[:, 0], tj[:, 1], tj[:, 2])
        hit |= _segment_triangle_intersect(tj[:, a], tj[:, b], ti[:, 0], ti[:, 1], ti[:, 2])

    hit_indices = np.nonzero(hit)[0]
    count = int(len(hit_indices))
    samples = [
        (int(min(idx_i[k], idx_j[k])), int(max(idx_i[k], idx_j[k])))
        for k in hit_indices[:max_report]
    ]
    return count, samples


def check_stl(
    path: Path | str,
    units: UnitsSpec,
    *,
    allow_multiple_components: bool = False,
    degenerate_area_tol: float = 1.0e-12,
    duplicate_vertex_tol: float = 1.0e-9,
    bbox_warn_min_mm: float = 0.1,
    bbox_warn_max_mm: float = 10000.0,
    check_self_intersections: bool = True,
) -> StlCheckReport:
    """Inspect an STL mesh for geometric & topological validity without modifying it."""
    mesh = load_raw_stl(path, stl_scale=units.stl_scale)
    diagnostics: list[Diagnostic] = []

    raw_verts = np.asarray(mesh.vertices, dtype=np.float64)
    raw_faces = np.asarray(mesh.faces, dtype=np.int64)
    raw_vertex_count = int(len(raw_verts))
    face_count = int(len(raw_faces))

    if raw_vertex_count == 0 or face_count == 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_STL_EMPTY,
                severity=Severity.ERROR,
                stage="stl_check",
                message=f"STL mesh is empty ({raw_vertex_count} vertices, {face_count} faces).",
                context={"path": str(path)},
            )
        )
        return StlCheckReport(
            path=str(path),
            units_length=units.length,
            stl_scale=units.stl_scale,
            raw_vertex_count=raw_vertex_count,
            merged_vertex_count=0,
            face_count=face_count,
            component_count=0,
            degenerate_face_count=0,
            boundary_edge_count=0,
            non_manifold_edge_count=0,
            self_intersection_count=0,
            is_watertight=False,
            is_manifold=False,
            is_winding_consistent=False,
            volume=None,
            surface_area=0.0,
            bbox_min=[0.0, 0.0, 0.0],
            bbox_max=[0.0, 0.0, 0.0],
            extents=[0.0, 0.0, 0.0],
            extents_mm=[0.0, 0.0, 0.0],
            passed=False,
            diagnostics=diagnostics,
        )

    # Weld vertices on a copy purely for topological inspection
    w_verts, w_faces = _weld_vertices_for_topology(raw_verts, raw_faces, duplicate_vertex_tol)
    merged_vertex_count = int(len(w_verts))

    # Face areas and degenerate face check
    tris = w_verts[w_faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    dup_v_face = (
        (w_faces[:, 0] == w_faces[:, 1])
        | (w_faces[:, 1] == w_faces[:, 2])
        | (w_faces[:, 2] == w_faces[:, 0])
    )
    degen_mask = (areas <= degenerate_area_tol) | dup_v_face
    degenerate_face_count = int(np.sum(degen_mask))
    surface_area = float(np.sum(areas))

    if degenerate_face_count > 0:
        sample_ids = np.nonzero(degen_mask)[0][:20].tolist()
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_STL_DEGENERATE_FACES,
                severity=Severity.ERROR,
                stage="stl_check",
                message=f"Found {degenerate_face_count} degenerate triangle(s) (area <= {degenerate_area_tol:g}).",
                context={"count": degenerate_face_count, "sample_face_ids": sample_ids},
            )
        )

    # Edge incidence & winding
    boundary_edges, non_manifold_edges, winding_consistent = _edge_incidence_stats(w_faces)
    is_manifold = non_manifold_edges == 0
    is_watertight = (boundary_edges == 0) and is_manifold and winding_consistent and (degenerate_face_count == 0)

    if non_manifold_edges > 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_STL_NON_MANIFOLD,
                severity=Severity.ERROR,
                stage="stl_check",
                message=f"Mesh has {non_manifold_edges} non-manifold edge(s) shared by >2 faces.",
                context={"non_manifold_edge_count": non_manifold_edges},
            )
        )
    if boundary_edges > 0 or not winding_consistent:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_STL_NOT_WATERTIGHT,
                severity=Severity.ERROR,
                stage="stl_check",
                message=(
                    f"Mesh is not watertight (boundary_edges={boundary_edges}, "
                    f"winding_consistent={winding_consistent})."
                ),
                context={
                    "boundary_edge_count": boundary_edges,
                    "winding_consistent": winding_consistent,
                },
            )
        )

    # Connected components via scipy.sparse.csgraph (exact, zero networkx dependency, no silent mutation)
    valid_faces_for_cc = w_faces[~degen_mask] if np.any(~degen_mask) else w_faces
    if len(valid_faces_for_cc) > 0:
        n_v = len(w_verts)
        u_idx = np.concatenate([valid_faces_for_cc[:, 0], valid_faces_for_cc[:, 1], valid_faces_for_cc[:, 2]])
        v_idx = np.concatenate([valid_faces_for_cc[:, 1], valid_faces_for_cc[:, 2], valid_faces_for_cc[:, 0]])
        adj = coo_matrix((np.ones(len(u_idx), dtype=np.int8), (u_idx, v_idx)), shape=(n_v, n_v))
        used_verts = np.unique(valid_faces_for_cc.ravel())
        n_cc_all, labels = connected_components(adj, directed=False)
        component_count = int(len(np.unique(labels[used_verts])))
    else:
        component_count = 0
    if component_count > 1:
        if allow_multiple_components:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.W_STL_MULTIPLE_COMPONENTS,
                    severity=Severity.WARNING,
                    stage="stl_check",
                    message=f"STL contains {component_count} disconnected components (allowed by spec).",
                    context={"component_count": component_count},
                )
            )
        else:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_STL_MULTIPLE_COMPONENTS,
                    severity=Severity.ERROR,
                    stage="stl_check",
                    message=f"STL contains {component_count} disconnected components (expected 1).",
                    context={"component_count": component_count},
                )
            )

    # Self-intersections
    self_intersection_count = 0
    if check_self_intersections and np.any(~degen_mask):
        valid_faces = w_faces[~degen_mask]
        self_intersection_count, sample_pairs = count_self_intersections(w_verts, valid_faces)
        if self_intersection_count > 0:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.E_STL_SELF_INTERSECTING,
                    severity=Severity.ERROR,
                    stage="stl_check",
                    message=f"Mesh has {self_intersection_count} self-intersecting triangle pair(s).",
                    context={
                        "count": self_intersection_count,
                        "sample_pairs": sample_pairs[:20],
                    },
                )
            )

    # Volume (signed volume via divergence theorem)
    volume: float | None = None
    if is_watertight:
        signed_vol = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], cross)) / 6.0)
        volume = abs(signed_vol)

    # Bounding box & unit plausibility warnings (warnings, NOT errors)
    bbox_min = w_verts.min(axis=0).tolist()
    bbox_max = w_verts.max(axis=0).tolist()
    extents = (w_verts.max(axis=0) - w_verts.min(axis=0)).tolist()
    scale_to_mm = units.length_to_mm()
    extents_mm = [e * scale_to_mm for e in extents]
    max_ext_mm = max(extents_mm)

    if max_ext_mm < bbox_warn_min_mm or max_ext_mm > bbox_warn_max_mm:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.W_STL_BBOX_PLAUSIBILITY,
                severity=Severity.WARNING,
                stage="stl_check",
                message=(
                    f"Bounding box max extent is {max_ext_mm:.4g} mm "
                    f"(outside typical [{bbox_warn_min_mm:g}, {bbox_warn_max_mm:g}] mm range). "
                    f"Verify units.length='{units.length}' and units.stl_scale={units.stl_scale}."
                ),
                context={
                    "extents_mm": extents_mm,
                    "max_extent_mm": max_ext_mm,
                    "units_length": units.length,
                    "stl_scale": units.stl_scale,
                },
            )
        )

    passed = not any(d.severity == Severity.ERROR for d in diagnostics)

    return StlCheckReport(
        path=str(path),
        units_length=units.length,
        stl_scale=units.stl_scale,
        raw_vertex_count=raw_vertex_count,
        merged_vertex_count=merged_vertex_count,
        face_count=face_count,
        component_count=component_count,
        degenerate_face_count=degenerate_face_count,
        boundary_edge_count=boundary_edges,
        non_manifold_edge_count=non_manifold_edges,
        self_intersection_count=self_intersection_count,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        is_winding_consistent=winding_consistent,
        volume=volume,
        surface_area=surface_area,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        extents=extents,
        extents_mm=extents_mm,
        passed=passed,
        diagnostics=diagnostics,
    )
