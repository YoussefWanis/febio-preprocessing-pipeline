"""Command-line interface for febprep (`febprep run` + per-stage subcommands)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import meshio
import numpy as np

from febprep.config import find_repo_root, load_config
from febprep.errors import FebPrepError
from febprep.feb_validate import validate_feb
from febprep.feb_writer import write_feb
from febprep.fields import resample_field_to_mesh
from febprep.mesher import VolumeMesh, extract_boundary_faces, generate_volume_mesh
from febprep.pipeline import run_pipeline
from febprep.quality import evaluate_mesh_quality
from febprep.selectors import assign_element_regions, resolve_nodeset, resolve_surface
from febprep.smoke_run import run_febio_smoke
from febprep.spec import MeshSpec, QualityThresholdsSpec, UnitsSpec, export_spec_json_schema, load_spec
from febprep.stl_check import check_stl
from febprep.stl_repair import repair_stl


def _load_mesh_vtk(path: Path | str) -> VolumeMesh:
    m = meshio.read(str(path))
    nodes = np.asarray(m.points, dtype=np.float64)
    if "tetra" in m.cells_dict:
        elems = np.asarray(m.cells_dict["tetra"], dtype=np.int64)
        etype = "tet4"
        stype = "tri3"
    elif "tetra10" in m.cells_dict:
        elems = np.asarray(m.cells_dict["tetra10"], dtype=np.int64)
        etype = "tet10"
        stype = "tri6"
    else:
        raise ValueError(f"Unsupported mesh file '{path}': expected 'tetra' or 'tetra10' cells.")
    tags = np.ones(len(elems), dtype=np.int64)
    if "region_tag" in m.cell_data and m.cell_data["region_tag"]:
        tags = np.asarray(m.cell_data["region_tag"][0], dtype=np.int64)
    faces = extract_boundary_faces(elems, etype)  # type: ignore[arg-type]
    return VolumeMesh(
        nodes=nodes,
        elements=elems,
        element_type=etype,  # type: ignore[arg-type]
        surface_faces=faces,
        surface_type=stype,  # type: ignore[arg-type]
        element_tags=tags,
    )


def _units_from_length(length: str, stl_scale: float = 1.0) -> UnitsSpec:
    if length == "mm":
        return UnitsSpec(length="mm", force="N", mass="tonne", time="s", stl_scale=stl_scale)
    if length == "m":
        return UnitsSpec(length="m", force="N", mass="kg", time="s", stl_scale=stl_scale)
    raise ValueError(f"Specify consistent units via spec.yaml for length='{length}'.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="febprep",
        description="Deterministic preprocessing pipeline for FEBio 4.13 simulations.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run full preprocessing pipeline from spec.yaml")
    p_run.add_argument("spec", type=str, help="Path to spec.yaml")
    p_run.add_argument("--out", type=str, default=None, help="Base output directory (default: runs/<case>/)")
    p_run.add_argument("--no-smoke", action="store_true", help="Skip FEBio smoke run")
    p_run.add_argument("--smoke-steps", type=int, default=2, help="Max load steps for smoke run (default: 2)")

    # schema
    p_schema = sub.add_parser("schema", help="Export JSON Schema for spec.yaml (with tier metadata)")
    p_schema.add_argument("--out", type=str, default=None, help="Write schema to file instead of stdout")

    # check-stl
    p_cstl = sub.add_parser("check-stl", help="Inspect STL geometry without modifying it")
    p_cstl.add_argument("stl", type=str)
    p_cstl.add_argument("--units-length", required=True, choices=["mm", "m"])
    p_cstl.add_argument("--stl-scale", type=float, default=1.0)

    # repair-stl
    p_rstl = sub.add_parser("repair-stl", help="Conservatively repair STL and log changes")
    p_rstl.add_argument("input_stl", type=str)
    p_rstl.add_argument("output_stl", type=str)
    p_rstl.add_argument("--units-length", required=True, choices=["mm", "m"])
    p_rstl.add_argument("--stl-scale", type=float, default=1.0)
    p_rstl.add_argument("--policy", default="conservative", choices=["none", "conservative", "strict"])
    p_rstl.add_argument("--max-vol-change-pct", type=float, default=2.0)

    # mesh
    p_mesh = sub.add_parser("mesh", help="Generate deterministic tetrahedral volume mesh with Gmsh")
    p_mesh.add_argument("stl", type=str)
    p_mesh.add_argument("--target-size", type=float, required=True)
    p_mesh.add_argument("--element-type", default="tet4", choices=["tet4", "tet10"])
    p_mesh.add_argument("--seed", type=int, default=42)
    p_mesh.add_argument("--out", type=str, required=True, help="Output VTU/VTK mesh file")

    # quality
    p_qual = sub.add_parser("quality", help="Evaluate mesh quality thresholds")
    p_qual.add_argument("mesh", type=str, help="Path to VTU/VTK mesh file")

    # resample
    p_res = sub.add_parser("resample", help="Resample CSV fields from spec.yaml onto a mesh")
    p_res.add_argument("spec", type=str)
    p_res.add_argument("--mesh", type=str, required=True)

    # select
    p_sel = sub.add_parser("select", help="Resolve geometric selectors from spec.yaml on a mesh")
    p_sel.add_argument("spec", type=str)
    p_sel.add_argument("--mesh", type=str, required=True)

    # write
    p_wr = sub.add_parser("write", help="Write .feb from spec.yaml and mesh.vtu")
    p_wr.add_argument("spec", type=str)
    p_wr.add_argument("--mesh", type=str, required=True)
    p_wr.add_argument("--out", type=str, required=True)

    # validate
    p_val = sub.add_parser("validate", help="Run static validation on a .feb file")
    p_val.add_argument("feb", type=str)
    p_val.add_argument("--spec", type=str, default=None, help="Optional spec.yaml for unit-aware material bounds")

    # smoke
    p_smk = sub.add_parser("smoke", help="Run FEBio smoke test on a .feb file")
    p_smk.add_argument("feb", type=str)
    p_smk.add_argument("--max-steps", type=int, default=2)
    p_smk.add_argument("--timeout", type=int, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    try:
        if args.command == "run":
            manifest = run_pipeline(
                args.spec,
                out_base=args.out,
                config=cfg,
                run_smoke=not args.no_smoke,
                smoke_steps=args.smoke_steps,
            )
            print(manifest.model_dump_json(indent=2))
            return 0

        if args.command == "schema":
            text = json.dumps(export_spec_json_schema(), indent=2)
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
            else:
                print(text)
            return 0

        if args.command == "check-stl":
            rep = check_stl(args.stl, _units_from_length(args.units_length, args.stl_scale))
            print(rep.model_dump_json(indent=2))
            return 0 if rep.passed else 2

        if args.command == "repair-stl":
            rep = repair_stl(
                args.input_stl,
                args.output_stl,
                _units_from_length(args.units_length, args.stl_scale),
                policy=args.policy,
                max_volume_change_pct=args.max_vol_change_pct,
            )
            print(rep.model_dump_json(indent=2))
            return 0

        if args.command == "mesh":
            mspec = MeshSpec(element_type=args.element_type, target_size=args.target_size, seed=args.seed)
            mesh = generate_volume_mesh(args.stl, mspec)
            mesh.save_vtk(args.out)
            print(mesh.summary().model_dump_json(indent=2))
            return 0

        if args.command == "quality":
            mesh = _load_mesh_vtk(args.mesh)
            qrep = evaluate_mesh_quality(mesh, QualityThresholdsSpec())
            print(qrep.model_dump_json(indent=2))
            return 0 if qrep.passed else 2

        if args.command == "resample":
            spec = load_spec(args.spec)
            mesh = _load_mesh_vtk(args.mesh)
            reports = [
                resample_field_to_mesh(
                    f, mesh, base_dir=Path(args.spec).resolve().parent, raise_on_low_coverage=False
                ).report.model_dump()
                for f in spec.fields
            ]
            print(json.dumps(reports, indent=2))
            return 0 if all(r["passed"] for r in reports) else 2

        if args.command == "select":
            spec = load_spec(args.spec)
            mesh = _load_mesh_vtk(args.mesh)
            reg_counts = assign_element_regions(mesh, spec.regions)
            out_data = {"regions": reg_counts, "nodesets": [], "surfaces": []}
            for bc in spec.boundary_conditions:
                out_data["nodesets"].append(resolve_nodeset(mesh, bc.selector, f"ns_{bc.name}").summary().model_dump())
            for ld in spec.loads:
                if ld.type in ("pressure", "traction"):
                    out_data["surfaces"].append(resolve_surface(mesh, ld.selector, f"surf_{ld.name}").summary().model_dump())
                else:
                    out_data["nodesets"].append(resolve_nodeset(mesh, ld.selector, f"ns_{ld.name}").summary().model_dump())
            print(json.dumps(out_data, indent=2))
            return 0

        if args.command == "write":
            spec = load_spec(args.spec)
            mesh = _load_mesh_vtk(args.mesh)
            spec_dir = Path(args.spec).resolve().parent
            fields_map = {
                f.name: resample_field_to_mesh(f, mesh, base_dir=spec_dir)
                for f in spec.fields
            }
            tpl = spec.template or cfg.febio.default_template
            tpl_path = Path(tpl) if Path(tpl).is_absolute() else (find_repo_root() / tpl)
            wrep = write_feb(spec, mesh, tpl_path, args.out, resampled_fields=fields_map)
            print(wrep.model_dump_json(indent=2))
            return 0

        if args.command == "validate":
            units = load_spec(args.spec).units if args.spec else None
            vrep = validate_feb(args.feb, units=units, defaults=cfg.defaults.validation)
            print(vrep.model_dump_json(indent=2))
            return 0 if vrep.passed else 2

        if args.command == "smoke":
            sres = run_febio_smoke(
                args.feb,
                executable=cfg.febio.executable,
                pinned_version=cfg.febio.pinned_version,
                timeout_seconds=args.timeout or cfg.febio.smoke_timeout_seconds,
                max_steps=args.max_steps,
            )
            print(sres.model_dump_json(indent=2))
            return 0 if sres.normal_termination else 2

    except FebPrepError as exc:
        payload = {
            "error_code": exc.code.value,
            "stage": exc.stage,
            "message": exc.message,
            "context": exc.context,
        }
        print(json.dumps(payload, indent=2), file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
