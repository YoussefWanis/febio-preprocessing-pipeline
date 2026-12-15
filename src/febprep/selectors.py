"""Extensible registry of geometric selectors resolving NodeSets, Surfaces, and Element regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from pydantic import BaseModel

from febprep.errors import ErrorCode, FebPrepError
from febprep.mesher import VolumeMesh
from febprep.spec import (
    BoxSelectorSpec,
    NormalConeSelectorSpec,
    PlaneSelectorSpec,
    RegionSpec,
    RegionTagSelectorSpec,
    SelectorSpec,
    SphereSelectorSpec,
)


class SelectorSummary(BaseModel):
    name: str
    kind: str  # "nodeset" | "surface" | "elements"
    selector_type: str
    count: int


@dataclass
class ResolvedNodeSet:
    name: str
    node_indices: np.ndarray  # sorted unique 0-based indices into mesh.nodes
    selector_type: str

    @property
    def febio_node_ids(self) -> list[int]:
        return (self.node_indices + 1).tolist()

    def summary(self) -> SelectorSummary:
        return SelectorSummary(
            name=self.name,
            kind="nodeset",
            selector_type=self.selector_type,
            count=int(len(self.node_indices)),
        )


@dataclass
class ResolvedSurface:
    name: str
    face_indices: np.ndarray  # sorted unique 0-based indices into mesh.surface_faces
    faces: np.ndarray  # (K, 3|6) 0-based node indices
    surface_type: str  # "tri3" | "tri6"
    selector_type: str

    def summary(self) -> SelectorSummary:
        return SelectorSummary(
            name=self.name,
            kind="surface",
            selector_type=self.selector_type,
            count=int(len(self.face_indices)),
        )


NodeSelectorFn = Callable[[VolumeMesh, SelectorSpec], np.ndarray]
SurfaceSelectorFn = Callable[[VolumeMesh, SelectorSpec], np.ndarray]
ElementSelectorFn = Callable[[VolumeMesh, SelectorSpec], np.ndarray]

_NODE_SELECTORS: dict[str, NodeSelectorFn] = {}
_SURFACE_SELECTORS: dict[str, SurfaceSelectorFn] = {}
_ELEMENT_SELECTORS: dict[str, ElementSelectorFn] = {}


def register_selector(
    selector_type: str,
    *,
    nodes: NodeSelectorFn,
    surface: SurfaceSelectorFn,
    elements: ElementSelectorFn | None = None,
) -> None:
    """Register a custom geometric selector type for node sets, surfaces, and optionally elements."""
    _NODE_SELECTORS[selector_type] = nodes
    _SURFACE_SELECTORS[selector_type] = surface
    if elements is not None:
        _ELEMENT_SELECTORS[selector_type] = elements


def _unit_vector(vec: tuple[float, float, float], label: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-15:
        raise FebPrepError(
            ErrorCode.E_SELECTOR_INVALID,
            f"Selector '{label}' vector has zero length: {vec}",
            stage="selectors",
            context={"vector": list(vec)},
        )
    return arr / norm


def _candidate_node_indices(mesh: VolumeMesh, boundary_only: bool) -> np.ndarray:
    if boundary_only:
        return mesh.boundary_node_indices()
    return np.arange(len(mesh.nodes), dtype=np.int64)


# --- Built-in selector implementations ---


def _plane_point_mask(points: np.ndarray, spec: PlaneSelectorSpec) -> np.ndarray:
    p0 = np.asarray(spec.point, dtype=np.float64)
    n = _unit_vector(spec.normal, "plane.normal")
    signed_dist = (points - p0) @ n
    if spec.half_space == "on":
        return np.abs(signed_dist) <= float(spec.tolerance)
    if spec.half_space == "positive":
        return signed_dist >= -float(spec.tolerance)
    return signed_dist <= float(spec.tolerance)


def _select_nodes_plane(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, PlaneSelectorSpec)
    cand = _candidate_node_indices(mesh, spec.boundary_only)
    mask = _plane_point_mask(mesh.nodes[cand], spec)
    return np.sort(cand[mask])


def _select_surface_plane(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, PlaneSelectorSpec)
    if len(mesh.surface_faces) == 0:
        return np.empty(0, dtype=np.int64)
    corners = mesh.nodes[mesh.surface_faces[:, :3]]  # (K, 3, 3)
    m0 = _plane_point_mask(corners[:, 0], spec)
    m1 = _plane_point_mask(corners[:, 1], spec)
    m2 = _plane_point_mask(corners[:, 2], spec)
    return np.nonzero(m0 & m1 & m2)[0].astype(np.int64)


def _select_elements_plane(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, PlaneSelectorSpec)
    mask = _plane_point_mask(mesh.element_centroids(), spec)
    return np.nonzero(mask)[0].astype(np.int64)


def _box_point_mask(points: np.ndarray, spec: BoxSelectorSpec) -> np.ndarray:
    lo = np.asarray(spec.min, dtype=np.float64)
    hi = np.asarray(spec.max, dtype=np.float64)
    return np.all((points >= lo) & (points <= hi), axis=1)


def _select_nodes_box(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, BoxSelectorSpec)
    cand = _candidate_node_indices(mesh, spec.boundary_only)
    mask = _box_point_mask(mesh.nodes[cand], spec)
    return np.sort(cand[mask])


def _select_surface_box(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, BoxSelectorSpec)
    if len(mesh.surface_faces) == 0:
        return np.empty(0, dtype=np.int64)
    corners = mesh.nodes[mesh.surface_faces[:, :3]]
    m0 = _box_point_mask(corners[:, 0], spec)
    m1 = _box_point_mask(corners[:, 1], spec)
    m2 = _box_point_mask(corners[:, 2], spec)
    return np.nonzero(m0 & m1 & m2)[0].astype(np.int64)


def _select_elements_box(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, BoxSelectorSpec)
    return np.nonzero(_box_point_mask(mesh.element_centroids(), spec))[0].astype(np.int64)


def _sphere_point_mask(points: np.ndarray, spec: SphereSelectorSpec) -> np.ndarray:
    c = np.asarray(spec.center, dtype=np.float64)
    dist = np.linalg.norm(points - c, axis=1)
    return dist <= float(spec.radius)


def _select_nodes_sphere(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, SphereSelectorSpec)
    cand = _candidate_node_indices(mesh, spec.boundary_only)
    mask = _sphere_point_mask(mesh.nodes[cand], spec)
    return np.sort(cand[mask])


def _select_surface_sphere(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, SphereSelectorSpec)
    if len(mesh.surface_faces) == 0:
        return np.empty(0, dtype=np.int64)
    corners = mesh.nodes[mesh.surface_faces[:, :3]]
    m0 = _sphere_point_mask(corners[:, 0], spec)
    m1 = _sphere_point_mask(corners[:, 1], spec)
    m2 = _sphere_point_mask(corners[:, 2], spec)
    return np.nonzero(m0 & m1 & m2)[0].astype(np.int64)


def _select_elements_sphere(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, SphereSelectorSpec)
    return np.nonzero(_sphere_point_mask(mesh.element_centroids(), spec))[0].astype(np.int64)


def _select_surface_normal_cone(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, NormalConeSelectorSpec)
    if len(mesh.surface_faces) == 0:
        return np.empty(0, dtype=np.int64)
    d = _unit_vector(spec.direction, "normal_cone.direction")
    normals = mesh.surface_normals()
    cos_ang = np.clip(normals @ d, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_ang))
    mask = angles_deg <= float(spec.max_angle_deg)
    if spec.origin is not None and spec.radius is not None:
        c = np.asarray(spec.origin, dtype=np.float64)
        fc = mesh.surface_centroids()
        mask &= np.linalg.norm(fc - c, axis=1) <= float(spec.radius)
    elif spec.origin is not None or spec.radius is not None:
        raise FebPrepError(
            ErrorCode.E_SELECTOR_INVALID,
            "normal_cone selector requires both 'origin' and 'radius' when spatial filtering is used.",
            stage="selectors",
        )
    return np.nonzero(mask)[0].astype(np.int64)


def _select_nodes_normal_cone(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    face_idx = _select_surface_normal_cone(mesh, spec)
    if len(face_idx) == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(mesh.surface_faces[face_idx].ravel())


def _select_elements_region_tag(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, RegionTagSelectorSpec)
    return np.nonzero(mesh.element_tags == int(spec.tag))[0].astype(np.int64)


def _select_nodes_region_tag(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, RegionTagSelectorSpec)
    elem_idx = _select_elements_region_tag(mesh, spec)
    if len(elem_idx) == 0:
        return np.empty(0, dtype=np.int64)
    reg_nodes = np.unique(mesh.elements[elem_idx].ravel())
    if spec.boundary_only:
        b_nodes = mesh.boundary_node_indices()
        return np.intersect1d(reg_nodes, b_nodes, assume_unique=True)
    return reg_nodes


def _select_surface_region_tag(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
    assert isinstance(spec, RegionTagSelectorSpec)
    if len(mesh.surface_faces) == 0:
        return np.empty(0, dtype=np.int64)
    elem_idx = _select_elements_region_tag(mesh, spec)
    if len(elem_idx) == 0:
        return np.empty(0, dtype=np.int64)
    reg_node_set = set(np.unique(mesh.elements[elem_idx, :4]).tolist())
    # Select boundary triangles whose 3 corner nodes all belong to the tagged region
    corners = mesh.surface_faces[:, :3]
    keep = [
        i
        for i in range(len(corners))
        if int(corners[i, 0]) in reg_node_set
        and int(corners[i, 1]) in reg_node_set
        and int(corners[i, 2]) in reg_node_set
    ]
    return np.asarray(keep, dtype=np.int64)


# Register all built-in selectors
register_selector("plane", nodes=_select_nodes_plane, surface=_select_surface_plane, elements=_select_elements_plane)
register_selector("box", nodes=_select_nodes_box, surface=_select_surface_box, elements=_select_elements_box)
register_selector("sphere", nodes=_select_nodes_sphere, surface=_select_surface_sphere, elements=_select_elements_sphere)
register_selector("normal_cone", nodes=_select_nodes_normal_cone, surface=_select_surface_normal_cone)
register_selector(
    "region_tag",
    nodes=_select_nodes_region_tag,
    surface=_select_surface_region_tag,
    elements=_select_elements_region_tag,
)


def resolve_nodeset(
    mesh: VolumeMesh,
    selector: SelectorSpec,
    name: str,
    *,
    allow_empty: bool = False,
) -> ResolvedNodeSet:
    """Resolve a geometric selector into a sorted unique NodeSet."""
    stype = selector.type
    fn = _NODE_SELECTORS.get(stype)
    if fn is None:
        raise FebPrepError(
            ErrorCode.E_SELECTOR_UNKNOWN_TYPE,
            f"Unknown node selector type '{stype}' for '{name}'.",
            stage="selectors",
            context={"name": name, "selector_type": stype},
        )
    node_idx = np.unique(fn(mesh, selector)).astype(np.int64)
    if len(node_idx) == 0 and not allow_empty:
        raise FebPrepError(
            ErrorCode.E_EMPTY_NODESET,
            f"NodeSet selector '{name}' (type='{stype}') matched 0 nodes.",
            stage="selectors",
            context={"name": name, "selector": selector.model_dump()},
        )
    return ResolvedNodeSet(name=name, node_indices=node_idx, selector_type=stype)


def resolve_surface(
    mesh: VolumeMesh,
    selector: SelectorSpec,
    name: str,
    *,
    allow_empty: bool = False,
) -> ResolvedSurface:
    """Resolve a geometric selector into a Surface (boundary triangles)."""
    stype = selector.type
    fn = _SURFACE_SELECTORS.get(stype)
    if fn is None:
        raise FebPrepError(
            ErrorCode.E_SELECTOR_UNKNOWN_TYPE,
            f"Unknown surface selector type '{stype}' for '{name}'.",
            stage="selectors",
            context={"name": name, "selector_type": stype},
        )
    face_idx = np.unique(fn(mesh, selector)).astype(np.int64)
    if len(face_idx) == 0 and not allow_empty:
        raise FebPrepError(
            ErrorCode.E_EMPTY_SURFACE,
            f"Surface selector '{name}' (type='{stype}') matched 0 surface faces.",
            stage="selectors",
            context={"name": name, "selector": selector.model_dump()},
        )
    return ResolvedSurface(
        name=name,
        face_indices=face_idx,
        faces=mesh.surface_faces[face_idx],
        surface_type=mesh.surface_type,
        selector_type=stype,
    )


def assign_element_regions(mesh: VolumeMesh, regions: list[RegionSpec]) -> dict[int, int]:
    """Assign element region tags on `mesh` based on RegionSpec selectors.

    If a region has no selector, it acts as the default tag for unassigned elements
    (when len(regions) == 1, all elements get regions[0].tag).
    Returns mapping of region tag -> element count.
    """
    n_elems = len(mesh.elements)
    if len(regions) == 1 and regions[0].selector is None:
        mesh.element_tags = np.full(n_elems, int(regions[0].tag), dtype=np.int64)
        return {int(regions[0].tag): n_elems}

    tags = np.zeros(n_elems, dtype=np.int64)
    default_region: RegionSpec | None = None

    for reg in regions:
        if reg.selector is None:
            default_region = reg
            continue
        fn = _ELEMENT_SELECTORS.get(reg.selector.type)
        if fn is None:
            raise FebPrepError(
                ErrorCode.E_SELECTOR_INVALID,
                f"Selector type '{reg.selector.type}' cannot partition volume elements for region '{reg.name}'.",
                stage="selectors",
                context={"region": reg.name, "selector_type": reg.selector.type},
            )
        elem_idx = fn(mesh, reg.selector)
        tags[elem_idx] = int(reg.tag)

    if default_region is not None:
        tags[tags == 0] = int(default_region.tag)

    unassigned = int(np.sum(tags == 0))
    if unassigned > 0:
        raise FebPrepError(
            ErrorCode.E_REF_MISSING_DOMAIN,
            f"{unassigned} volume element(s) were not assigned to any region.",
            stage="selectors",
            context={"unassigned_count": unassigned, "regions": [r.name for r in regions]},
        )

    mesh.element_tags = tags
    counts: dict[int, int] = {}
    for reg in regions:
        cnt = int(np.sum(tags == int(reg.tag)))
        if cnt == 0:
            raise FebPrepError(
                ErrorCode.E_REF_MISSING_DOMAIN,
                f"Region '{reg.name}' (tag={reg.tag}) matched 0 volume elements.",
                stage="selectors",
                context={"region": reg.name, "tag": reg.tag},
            )
        counts[int(reg.tag)] = cnt
    return counts
