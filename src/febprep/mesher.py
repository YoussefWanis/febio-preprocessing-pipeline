"""Deterministic Gmsh volume meshing (tet4 default, tet10 optional) and boundary extraction."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import gmsh
import meshio
import numpy as np
from pydantic import BaseModel, Field

from febprep.errors import ErrorCode, FebPrepError
from febprep.spec import MeshSpec

# Gmsh uses process-global C++ state; serialize calls across Flask worker threads.
_GMSH_LOCK = threading.Lock()

_ALGO_3D_MAP: dict[str, int] = {
    "delaunay": 1,
    "frontal": 4,
    "hxt": 10,
}

# Gmsh tet10 node ordering:
# Corners: 0, 1, 2, 3
# Mid-edges: 4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(2,3), 9=(1,3)
# NOTE: FEBio 4.x tet10 mid-edge ordering is:
# 4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(1,3), 9=(2,3) -> nodes 8 and 9 are swapped vs Gmsh!
# We store VolumeMesh in FEBio canonical node ordering and verify tet10 ordering against FEBio in tests.
_GMSH_TO_FEBIO_TET10 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]

# Outward-oriented faces of a positively oriented tet4 (0,1,2,3) and their FEBio tet10 mid-edge indices
# Face opposite v3: (0, 2, 1) -> edges (0,2)=6, (2,1)=5, (1,0)=4
# Face opposite v2: (0, 1, 3) -> edges (0,1)=4, (1,3)=8, (3,0)=7
# Face opposite v1: (0, 3, 2) -> edges (0,3)=7, (3,2)=9, (2,0)=6
# Face opposite v0: (1, 2, 3) -> edges (1,2)=5, (2,3)=9, (3,1)=8
_TET4_FACES = (
    (0, 2, 1),
    (0, 1, 3),
    (0, 3, 2),
    (1, 2, 3),
)
_TET10_FACES = (
    (0, 2, 1, 6, 5, 4),
    (0, 1, 3, 4, 8, 7),
    (0, 3, 2, 7, 9, 6),
    (1, 2, 3, 5, 9, 8),
)


class MeshSummary(BaseModel):
    element_type: Literal["tet4", "tet10"]
    surface_type: Literal["tri3", "tri6"]
    node_count: int
    element_count: int
    surface_face_count: int
    gmsh_version: str
    remeshed_surface: bool
    orientation_flips_in_mesher: int = 0
    total_volume: float
    bbox_min: list[float]
    bbox_max: list[float]
    region_element_counts: dict[int, int] = Field(default_factory=dict)


@dataclass
class VolumeMesh:
    """In-memory 3D tetrahedral mesh with 0-based node indexing (FEBio IDs = index + 1)."""

    nodes: np.ndarray  # (N, 3) float64
    elements: np.ndarray  # (M, 4) or (M, 10) int64
    element_type: Literal["tet4", "tet10"]
    surface_faces: np.ndarray  # (K, 3) or (K, 6) int64
    surface_type: Literal["tri3", "tri6"]
    element_tags: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    gmsh_version: str = ""
    remeshed_surface: bool = True
    orientation_flips_in_mesher: int = 0

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=np.float64)
        self.elements = np.asarray(self.elements, dtype=np.int64)
        self.surface_faces = np.asarray(self.surface_faces, dtype=np.int64)
        if len(self.element_tags) == 0 and len(self.elements) > 0:
            self.element_tags = np.ones(len(self.elements), dtype=np.int64)
        else:
            self.element_tags = np.asarray(self.element_tags, dtype=np.int64)

    def element_centroids(self) -> np.ndarray:
        """Centroids of all tetrahedra (mean of the 4 corner vertices)."""
        return self.nodes[self.elements[:, :4]].mean(axis=1)

    def boundary_node_indices(self) -> np.ndarray:
        """Sorted unique 0-based indices of nodes lying on the exterior surface."""
        if len(self.surface_faces) == 0:
            return np.empty(0, dtype=np.int64)
        return np.unique(self.surface_faces.ravel())

    def surface_centroids(self) -> np.ndarray:
        """Centroids of boundary triangles (mean of 3 corner vertices)."""
        return self.nodes[self.surface_faces[:, :3]].mean(axis=1)

    def surface_normals(self) -> np.ndarray:
        """Outward unit normal vectors for all boundary surface triangles."""
        tris = self.nodes[self.surface_faces[:, :3]]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        norms = np.linalg.norm(cross, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-30, norms, 1.0)
        return cross / safe_norms

    def signed_volumes(self) -> np.ndarray:
        """Signed tetrahedral volumes V = (1/6) * ((v1-v0) x (v2-v0)) . (v3-v0)."""
        c = self.nodes[self.elements[:, :4]]
        e1 = c[:, 1] - c[:, 0]
        e2 = c[:, 2] - c[:, 0]
        e3 = c[:, 3] - c[:, 0]
        return np.einsum("ij,ij->i", np.cross(e1, e2), e3) / 6.0

    def summary(self) -> MeshSummary:
        vols = self.signed_volumes()
        unique_tags, tag_counts = np.unique(self.element_tags, return_counts=True)
        return MeshSummary(
            element_type=self.element_type,
            surface_type=self.surface_type,
            node_count=int(len(self.nodes)),
            element_count=int(len(self.elements)),
            surface_face_count=int(len(self.surface_faces)),
            gmsh_version=self.gmsh_version,
            remeshed_surface=self.remeshed_surface,
            orientation_flips_in_mesher=self.orientation_flips_in_mesher,
            total_volume=float(np.sum(vols)),
            bbox_min=self.nodes.min(axis=0).tolist() if len(self.nodes) else [0.0, 0.0, 0.0],
            bbox_max=self.nodes.max(axis=0).tolist() if len(self.nodes) else [0.0, 0.0, 0.0],
            region_element_counts={int(t): int(c) for t, c in zip(unique_tags, tag_counts)},
        )

    def save_vtk(self, path: Path | str) -> None:
        """Persist mesh to a VTK/VTU file via meshio for inspection and archival."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cell_type = "tetra" if self.element_type == "tet4" else "tetra10"
        m = meshio.Mesh(
            points=self.nodes,
            cells=[(cell_type, self.elements)],
            cell_data={"region_tag": [self.element_tags]},
        )
        meshio.write(str(out), m)


def flip_tet_orientation(elements: np.ndarray, mask: np.ndarray, element_type: Literal["tet4", "tet10"]) -> np.ndarray:
    """Flip node ordering of masked tetrahedra to invert Jacobian sign.

    For tet4: swaps local nodes 1 and 2 -> (0, 2, 1, 3).
    For tet10 (FEBio ordering): swaps corners 1<->2 and corresponding mid-edges:
      4=(0,1) <-> 6=(2,0)
      5=(1,2) stays 5=(2,1)
      7=(0,3) stays 7=(0,3)
      8=(1,3) <-> 9=(2,3)
    """
    fixed = elements.copy()
    if not np.any(mask):
        return fixed
    if element_type == "tet4":
        fixed[mask, 1], fixed[mask, 2] = elements[mask, 2], elements[mask, 1]
    else:
        perm = [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]
        fixed[mask] = elements[mask][:, perm]
    return fixed


def extract_boundary_faces(
    elements: np.ndarray,
    element_type: Literal["tet4", "tet10"],
) -> np.ndarray:
    """Extract deterministically ordered, outward-oriented boundary triangles from 3D tets."""
    face_defs = _TET4_FACES if element_type == "tet4" else _TET10_FACES
    n_elems = len(elements)
    if n_elems == 0:
        cols = 3 if element_type == "tet4" else 6
        return np.empty((0, cols), dtype=np.int64)

    all_faces = np.vstack([elements[:, list(f)] for f in face_defs])  # (4*M, 3|6)
    keys = np.sort(all_faces[:, :3], axis=1)  # (4*M, 3)

    # Find faces occurring exactly once (boundary faces)
    # Lexicographic sort via structured view for speed & determinism
    dtype = np.dtype([("a", np.int64), ("b", np.int64), ("c", np.int64)])
    structured = np.ascontiguousarray(keys).view(dtype).ravel()
    order = np.argsort(structured, kind="mergesort")
    sorted_keys = structured[order]

    # Identify unique elements (count == 1)
    n_total = len(sorted_keys)
    diff_prev = np.ones(n_total, dtype=bool)
    diff_prev[1:] = sorted_keys[1:] != sorted_keys[:-1]
    diff_next = np.ones(n_total, dtype=bool)
    diff_next[:-1] = sorted_keys[:-1] != sorted_keys[1:]
    is_boundary = diff_prev & diff_next

    boundary_idx = order[is_boundary]
    boundary_faces = all_faces[boundary_idx]
    return np.ascontiguousarray(boundary_faces, dtype=np.int64)


def _canonicalize_mesh(
    nodes: np.ndarray,
    elements: np.ndarray,
    element_type: Literal["tet4", "tet10"],
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sort nodes by (x, y, z) and elements by sorted corner tuple."""
    # Round to 1e-11 solely for deterministic tie-breaking sort key
    rx = np.round(nodes[:, 0], 11)
    ry = np.round(nodes[:, 1], 11)
    rz = np.round(nodes[:, 2], 11)
    node_order = np.lexsort((rz, ry, rx))
    inv_order = np.empty_like(node_order)
    inv_order[node_order] = np.arange(len(node_order))

    sorted_nodes = nodes[node_order]
    remapped_elems = inv_order[elements]

    # Sort elements by their sorted 4 corner node indices for complete determinism
    corner_keys = np.sort(remapped_elems[:, :4], axis=1)
    elem_order = np.lexsort(
        (corner_keys[:, 3], corner_keys[:, 2], corner_keys[:, 1], corner_keys[:, 0])
    )
    sorted_elems = remapped_elems[elem_order]
    return np.ascontiguousarray(sorted_nodes, dtype=np.float64), np.ascontiguousarray(
        sorted_elems, dtype=np.int64
    )


def _build_volume_in_gmsh(stl_path: Path, mesh_spec: MeshSpec, *, remesh_surface: bool) -> None:
    gmsh.clear()
    gmsh.model.add("febprep_model")

    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("Mesh.RandomSeed", int(mesh_spec.seed))
    gmsh.option.setNumber("Mesh.RandomFactor", 1.0e-9)
    gmsh.option.setNumber("Mesh.Algorithm3D", _ALGO_3D_MAP[mesh_spec.algorithm_3d])

    min_sz = mesh_spec.min_size if mesh_spec.min_size is not None else mesh_spec.target_size * 0.5
    max_sz = mesh_spec.max_size if mesh_spec.max_size is not None else mesh_spec.target_size * 1.5
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", float(min_sz))
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", float(max_sz))
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)

    gmsh.merge(str(stl_path))

    if remesh_surface:
        gmsh.model.mesh.classifySurfaces(
            math.radians(40.0),
            boundary=True,
            forReparametrization=True,
            curveAngle=math.pi,
        )
        gmsh.model.mesh.createGeometry()

    surfaces = gmsh.model.getEntities(2)
    if not surfaces:
        raise RuntimeError("No 2D surface entities found after merging STL.")
    surf_loop = gmsh.model.geo.addSurfaceLoop([s[1] for s in surfaces])
    vol_tag = gmsh.model.geo.addVolume([surf_loop])
    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(3, [vol_tag], tag=1)

    if mesh_spec.size_field is not None:
        sf = mesh_spec.size_field
        fid = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(fid, "VIn", float(sf.vin))
        gmsh.model.mesh.field.setNumber(fid, "VOut", float(sf.vout))
        gmsh.model.mesh.field.setNumber(fid, "XMin", float(sf.xmin))
        gmsh.model.mesh.field.setNumber(fid, "XMax", float(sf.xmax))
        gmsh.model.mesh.field.setNumber(fid, "YMin", float(sf.ymin))
        gmsh.model.mesh.field.setNumber(fid, "YMax", float(sf.ymax))
        gmsh.model.mesh.field.setNumber(fid, "ZMin", float(sf.zmin))
        gmsh.model.mesh.field.setNumber(fid, "ZMax", float(sf.zmax))
        if sf.thickness > 0.0:
            gmsh.model.mesh.field.setNumber(fid, "Thickness", float(sf.thickness))
        gmsh.model.mesh.field.setAsBackgroundMesh(fid)
    else:
        # Constant target size field
        fid = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(fid, "F", f"{float(mesh_spec.target_size):.12g}")
        gmsh.model.mesh.field.setAsBackgroundMesh(fid)

    gmsh.model.mesh.generate(3)

    if mesh_spec.optimize_netgen:
        try:
            gmsh.model.mesh.optimize("Netgen")
        except Exception:
            # Netgen optimization is optional quality polish; ignore if Gmsh declines
            pass

    if mesh_spec.element_type == "tet10":
        gmsh.model.mesh.setOrder(2)


def generate_volume_mesh(stl_path: Path | str, mesh_spec: MeshSpec) -> VolumeMesh:
    """Generate a deterministic tetrahedral volume mesh from a watertight STL."""
    path = Path(stl_path)
    if not path.is_file():
        raise FebPrepError(
            ErrorCode.E_MESH_GENERATION_FAILED,
            f"Input STL for meshing not found: {path}",
            stage="mesher",
            context={"stl_path": str(path)},
        )

    gmsh_ver = getattr(gmsh, "__version__", "unknown")
    remeshed_surface = True

    with _GMSH_LOCK:
        # interruptible=False avoids signal.signal(SIGINT, ...) which raises ValueError outside main thread
        gmsh.initialize(interruptible=False)
        try:
            try:
                _build_volume_in_gmsh(path, mesh_spec, remesh_surface=True)
            except Exception:
                # Fallback for complex organic STLs where surface reparametrization fails
                remeshed_surface = False
                try:
                    _build_volume_in_gmsh(path, mesh_spec, remesh_surface=False)
                except Exception as exc:
                    raise FebPrepError(
                        ErrorCode.E_MESH_GENERATION_FAILED,
                        f"Gmsh volume meshing failed for '{path}': {exc}",
                        stage="mesher",
                        context={"stl_path": str(path), "element_type": mesh_spec.element_type},
                    ) from exc

            # Extract 3D tetrahedra (type 4 = tet4, type 11 = tet10)
            expected_gmsh_type = 4 if mesh_spec.element_type == "tet4" else 11
            nodes_per_elem = 4 if mesh_spec.element_type == "tet4" else 10

            elem_types, _elem_tags, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
            tet_node_tags: list[np.ndarray] = []
            for etype, ntags in zip(elem_types, elem_node_tags):
                if int(etype) == expected_gmsh_type:
                    tet_node_tags.append(np.asarray(ntags, dtype=np.int64).reshape(-1, nodes_per_elem))

            if not tet_node_tags:
                raise FebPrepError(
                    ErrorCode.E_MESH_EMPTY,
                    f"Gmsh produced 0 {mesh_spec.element_type} volume elements for '{path}'.",
                    stage="mesher",
                    context={"stl_path": str(path), "element_type": mesh_spec.element_type},
                )

            raw_tets = np.vstack(tet_node_tags)
            if mesh_spec.element_type == "tet10":
                raw_tets = raw_tets[:, _GMSH_TO_FEBIO_TET10]

            all_node_tags, all_coords, _ = gmsh.model.mesh.getNodes()
            all_node_tags_arr = np.asarray(all_node_tags, dtype=np.int64)
            all_coords_arr = np.asarray(all_coords, dtype=np.float64).reshape(-1, 3)

            # Keep only nodes referenced by 3D tetrahedra
            used_tags = np.unique(raw_tets.ravel())
            tag_sort = np.argsort(all_node_tags_arr)
            sorted_all_tags = all_node_tags_arr[tag_sort]
            pos_in_all = np.searchsorted(sorted_all_tags, used_tags)
            used_coords = all_coords_arr[tag_sort[pos_in_all]]

            # Map Gmsh node tags -> compact 0..N-1 indices
            remapped_tets = np.searchsorted(used_tags, raw_tets)
        finally:
            gmsh.finalize()

    # Canonical deterministic ordering
    nodes, elements = _canonicalize_mesh(used_coords, remapped_tets, mesh_spec.element_type)

    # Ensure positive Jacobian orientation (log any flips explicitly)
    vols = VolumeMesh(
        nodes=nodes,
        elements=elements,
        element_type=mesh_spec.element_type,
        surface_faces=np.empty((0, 3 if mesh_spec.element_type == "tet4" else 6), dtype=np.int64),
        surface_type="tri3" if mesh_spec.element_type == "tet4" else "tri6",
    ).signed_volumes()
    neg_mask = vols < 0.0
    n_flips = int(np.sum(neg_mask))
    if n_flips > 0:
        elements = flip_tet_orientation(elements, neg_mask, mesh_spec.element_type)

    surface_type: Literal["tri3", "tri6"] = "tri3" if mesh_spec.element_type == "tet4" else "tri6"
    surface_faces = extract_boundary_faces(elements, mesh_spec.element_type)

    return VolumeMesh(
        nodes=nodes,
        elements=elements,
        element_type=mesh_spec.element_type,
        surface_faces=surface_faces,
        surface_type=surface_type,
        element_tags=np.ones(len(elements), dtype=np.int64),
        gmsh_version=str(gmsh_ver),
        remeshed_surface=remeshed_surface,
        orientation_flips_in_mesher=n_flips,
    )
