"""Download 3 clean closed and 3 broken Thingi10K models + generate synthetic parameter maps.

Uses the optional `testdata` extra (`thingi10k` + `huggingface_hub`) and pins to
`Thingi10K/Thingi10K@v1.5.0`. To avoid downloading the full 4.08 GB archive, it
fetches `metadata/geometry_data.csv` and only the 6 selected `npz/<file_id>.npz`
files individually, loading them via `thingi10k.load_file(...)`.
Downloaded STLs are saved under `data/thingi10k/` (gitignored).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trimesh

REPO_ID = "Thingi10K/Thingi10K"
REVISION = "v1.5.0"


def _write_linear_z_field(stl_path: Path, csv_path: Path, e_min: float = 500.0, e_max: float = 2500.0) -> None:
    """Create a dense 3D synthetic Young's modulus CSV varying linearly along z across the STL bbox."""
    mesh = trimesh.load(str(stl_path), force="mesh", process=False)
    bmin = mesh.vertices.min(axis=0)
    bmax = mesh.vertices.max(axis=0)
    z0, z1 = float(bmin[2]), float(bmax[2])
    span = max(z1 - z0, 1e-6)

    xs = np.linspace(bmin[0], bmax[0], 10)
    ys = np.linspace(bmin[1], bmax[1], 10)
    zs = np.linspace(bmin[2], bmax[2], 12)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "z", "E_mpa"])
        for x in xs:
            for y in ys:
                for z in zs:
                    t = (float(z) - z0) / span
                    e_val = e_min + t * (e_max - e_min)
                    w.writerow([f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", f"{e_val:.4f}"])


def _write_out_of_mesh_field(csv_path: Path) -> None:
    """Create a synthetic CSV far outside any normalized 40mm model for negative coverage tests."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "z", "E_mpa"])
        for i in range(20):
            w.writerow([1000.0 + i, 1000.0, 1000.0, 1000.0])


def _download_and_export_npz(
    file_id: int,
    out_stl: Path,
    *,
    normalize_max_mm: float = 40.0,
) -> dict:
    import thingi10k  # type: ignore[import-not-found]
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    npz_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"npz/{file_id}.npz",
        repo_type="dataset",
        revision=REVISION,
    )
    verts, faces = thingi10k.load_file(npz_path)
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    scale = 1.0
    if normalize_max_mm > 0 and float(np.max(ext)) > 0:
        scale = normalize_max_mm / float(np.max(ext))
        verts = (verts - bmin) * scale

    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(out_stl))
    return {
        "file_id": int(file_id),
        "stl": str(out_stl),
        "num_vertices": int(len(verts)),
        "num_faces": int(len(faces)),
        "bbox_min": verts.min(axis=0).tolist(),
        "bbox_max": verts.max(axis=0).tolist(),
        "extents": (verts.max(axis=0) - verts.min(axis=0)).tolist(),
        "scale_applied": scale,
    }


def _load_geometry_metadata() -> list[dict[str, int]]:
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    meta_csv = hf_hub_download(
        repo_id=REPO_ID,
        filename="metadata/geometry_data.csv",
        repo_type="dataset",
        revision=REVISION,
    )
    rows: list[dict[str, int]] = []
    with Path(meta_csv).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            try:
                rows.append(
                    {
                        "file_id": int(r["file_id"]),
                        "num_vertices": int(r["num_vertices"]),
                        "num_faces": int(r["num_faces"]),
                        "num_components": int(r["num_connected_components"]),
                        "num_boundary_edges": int(r["num_boundary_edges"]),
                        "num_self_intersections": int(r["num_self_intersections"]),
                        "vertex_manifold": int(r["vertex_manifold"]),
                        "edge_manifold": int(r["edge_manifold"]),
                        "oriented": int(r["oriented"]),
                        "solid": int(r["solid"]),
                    }
                )
            except (KeyError, ValueError):
                continue
    rows.sort(key=lambda x: x["file_id"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 3 clean + 3 broken Thingi10K STLs.")
    parser.add_argument("--out", type=str, default="data/thingi10k", help="Output directory")
    args = parser.parse_args()

    try:
        import thingi10k  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Optional 'thingi10k' package is not installed. "
            "Install with: uv pip install --only-binary :all: thingi10k"
        ) from exc

    from febprep.mesher import generate_volume_mesh
    from febprep.quality import evaluate_mesh_quality
    from febprep.spec import MeshSpec, QualityThresholdsSpec, UnitsSpec
    from febprep.stl_check import check_stl

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mm_units = UnitsSpec(length="mm", force="N", mass="tonne", time="s")

    print(f"Downloading Thingi10K geometry metadata from {REPO_ID}@{REVISION} ...", flush=True)
    rows = _load_geometry_metadata()
    print(f"Loaded metadata for {len(rows)} models.", flush=True)

    # 1. Pick 3 clean closed single-component models with clean solid topology & good 3D extents
    clean_candidates = [
        r
        for r in rows
        if r["solid"] == 1
        and r["num_components"] == 1
        and r["num_boundary_edges"] == 0
        and r["num_self_intersections"] == 0
        and r["vertex_manifold"] == 1
        and r["edge_manifold"] == 1
        and 12 <= r["num_vertices"] <= 250
        and 20 <= r["num_faces"] <= 500
    ]

    selected_clean: list[dict] = []
    for cand in clean_candidates:
        if len(selected_clean) >= 3:
            break
        idx = len(selected_clean) + 1
        out_stl = out_dir / f"clean_{idx}.stl"
        try:
            meta = _download_and_export_npz(cand["file_id"], out_stl, normalize_max_mm=40.0)
            rep = check_stl(out_stl, mm_units)
            # Require non-flat 3D shape (min extent >= 8 mm) and clean Gmsh meshing
            if not (rep.passed and rep.is_watertight and rep.self_intersection_count == 0 and min(rep.extents) >= 8.0):
                continue
            # Ensure clean Gmsh tet4 quality and enough bottom/top boundary area for BCs/loads
            mesh_test = generate_volume_mesh(out_stl, MeshSpec(element_type="tet4", target_size=3.0, seed=42))
            qrep = evaluate_mesh_quality(mesh_test, QualityThresholdsSpec())
            if not qrep.passed:
                continue
            zmax = float(mesh_test.nodes[:, 2].max())
            bottom_nodes = mesh_test.nodes[mesh_test.nodes[:, 2] <= 0.5]
            top_nodes = mesh_test.nodes[mesh_test.nodes[:, 2] >= zmax - 0.5]
            if len(bottom_nodes) < 6 or len(top_nodes) < 6:
                continue
            # Also require at least 2 boundary triangles on the top z-plane for surface loads
            top_tris = [
                f for f in mesh_test.surface_faces[:, :3]
                if np.all(mesh_test.nodes[f, 2] >= zmax - 0.5)
            ]
            if len(top_tris) < 2:
                continue
            meta["volume_mm3"] = rep.volume
            selected_clean.append(meta)
            print(
                f"  [clean_{idx}] file_id={meta['file_id']} faces={meta['num_faces']} "
                f"extents={[round(x, 2) for x in meta['extents']]}",
                flush=True,
            )
        except Exception:
            continue

    if len(selected_clean) < 3:
        raise RuntimeError(f"Expected 3 clean Thingi10K models, found {len(selected_clean)}.")

    # Generate synthetic parameter maps
    _write_linear_z_field(out_dir / "clean_1.stl", out_dir / "clean_1_linear_z_E.csv")
    _write_out_of_mesh_field(out_dir / "out_of_mesh_E.csv")

    # 2. Pick 3 broken Thingi10K models:
    # (a) open / not watertight, (b) self-intersecting, (c) non-manifold (or second open)
    selected_broken: list[dict] = []
    used_ids: set[int] = set()

    open_cands = [r for r in rows if r["num_boundary_edges"] >= 10 and 20 <= r["num_vertices"] <= 300]
    for cand in open_cands[:20]:
        out_stl = out_dir / "broken_open.stl"
        try:
            meta = _download_and_export_npz(cand["file_id"], out_stl, normalize_max_mm=40.0)
            rep = check_stl(out_stl, mm_units, check_self_intersections=False)
            if not rep.is_watertight and rep.boundary_edge_count > 0:
                meta["expected_error"] = "E_STL_NOT_WATERTIGHT"
                meta["boundary_edge_count"] = rep.boundary_edge_count
                selected_broken.append(meta)
                used_ids.add(cand["file_id"])
                print(
                    f"  [broken_open] file_id={meta['file_id']} boundary_edges={rep.boundary_edge_count}",
                    flush=True,
                )
                break
        except Exception:
            continue

    si_cands = [
        r
        for r in rows
        if r["num_self_intersections"] >= 4
        and r["num_boundary_edges"] == 0
        and r["num_components"] == 1
        and 20 <= r["num_vertices"] <= 300
    ]
    for cand in si_cands[:30]:
        if cand["file_id"] in used_ids:
            continue
        out_stl = out_dir / "broken_self_intersecting.stl"
        try:
            meta = _download_and_export_npz(cand["file_id"], out_stl, normalize_max_mm=40.0)
            rep = check_stl(out_stl, mm_units, allow_multiple_components=True)
            if rep.self_intersection_count > 0:
                meta["expected_error"] = "E_STL_SELF_INTERSECTING"
                meta["self_intersection_count"] = rep.self_intersection_count
                selected_broken.append(meta)
                used_ids.add(cand["file_id"])
                print(
                    f"  [broken_self_intersecting] file_id={meta['file_id']} "
                    f"self_intersections={rep.self_intersection_count}",
                    flush=True,
                )
                break
        except Exception:
            continue

    nm_cands = [r for r in rows if r["edge_manifold"] == 0 and 20 <= r["num_vertices"] <= 300]
    for cand in nm_cands[:30]:
        if cand["file_id"] in used_ids:
            continue
        out_stl = out_dir / "broken_non_manifold.stl"
        try:
            meta = _download_and_export_npz(cand["file_id"], out_stl, normalize_max_mm=40.0)
            rep = check_stl(out_stl, mm_units, check_self_intersections=False)
            if not rep.is_manifold:
                meta["expected_error"] = "E_STL_NON_MANIFOLD"
                meta["non_manifold_edge_count"] = rep.non_manifold_edge_count
                selected_broken.append(meta)
                used_ids.add(cand["file_id"])
                print(
                    f"  [broken_non_manifold] file_id={meta['file_id']} "
                    f"non_manifold_edges={rep.non_manifold_edge_count}",
                    flush=True,
                )
                break
        except Exception:
            continue

    summary = {"clean": selected_clean, "broken": selected_broken}
    (out_dir / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Thingi10K selection metadata to {out_dir / 'selection.json'}", flush=True)


if __name__ == "__main__":
    main()
