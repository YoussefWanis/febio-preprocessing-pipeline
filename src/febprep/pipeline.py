"""End-to-end preprocessing pipeline orchestrator creating timestamped per-run artifacts."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from febprep.config import AppConfig, find_repo_root, load_config
from febprep.errors import Diagnostic, ErrorCode, FebPrepError, Severity
from febprep.feb_validate import ValidationReport, validate_feb
from febprep.feb_writer import write_feb
from febprep.fields import ResampledField, resample_field_to_mesh
from febprep.manifest import RunManifest, collect_tool_versions, sha256_file
from febprep.mesher import generate_volume_mesh
from febprep.quality import evaluate_mesh_quality
from febprep.smoke_run import run_febio_smoke
from febprep.spec import Spec, load_spec
from febprep.stl_repair import repair_stl


def _resolve_path(raw: str, base_dir: Path, repo_root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    cand_spec = (base_dir / p).resolve()
    if cand_spec.exists():
        return cand_spec
    return (repo_root / p).resolve()


def run_pipeline(
    spec_path: Path | str,
    *,
    out_base: Path | str | None = None,
    config: AppConfig | None = None,
    run_smoke: bool = True,
    smoke_steps: int | None = 2,
    timestamp: str | None = None,
) -> RunManifest:
    """Execute full preprocessing pipeline: STL + fields + spec.yaml -> validated .feb + manifest.

    Always persists `manifest.json` into the run directory, even when a stage fails.
    Raises FebPrepError with stable ErrorCode on any error stage.
    """
    cfg = config or load_config()
    repo_root = find_repo_root()
    sp = Path(spec_path).resolve()
    spec_dir = sp.parent

    spec: Spec = load_spec(sp)

    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base_dir = Path(out_base) if out_base is not None else (repo_root / "runs" / spec.case_name)
    run_dir = (base_dir / ts).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot spec.yaml immediately
    spec_snapshot = run_dir / "spec.yaml"
    shutil.copy2(sp, spec_snapshot)

    manifest = RunManifest(
        case_name=spec.case_name,
        spec_version=spec.version,
        run_dir=str(run_dir),
        status="failed",
        tool_versions=collect_tool_versions(febio_version=cfg.febio.pinned_version),
        file_hashes_sha256={"spec.yaml": sha256_file(spec_snapshot)},
        units=spec.units.model_dump(),
    )

    try:
        # Stage 1 & 2: STL check & repair
        raw_stl = _resolve_path(spec.geometry.stl_path, spec_dir, repo_root)
        if raw_stl.is_file():
            manifest.file_hashes_sha256["input_stl"] = sha256_file(raw_stl)

        repaired_stl = run_dir / "repaired.stl"
        repair_rep = repair_stl(
            raw_stl,
            repaired_stl,
            spec.units,
            policy=spec.geometry.repair_policy,
            max_volume_change_pct=spec.geometry.max_volume_change_pct,
            allow_multiple_components=spec.geometry.allow_multiple_components,
            degenerate_area_tol=cfg.defaults.stl_repair.degenerate_area_tol,
            duplicate_vertex_tol=cfg.defaults.stl_repair.duplicate_vertex_tol,
            bbox_warn_min_mm=spec.geometry.bbox_warn_min_mm,
            bbox_warn_max_mm=spec.geometry.bbox_warn_max_mm,
        )
        manifest.stl_repair = repair_rep
        manifest.diagnostics.extend(repair_rep.diagnostics)
        manifest.file_hashes_sha256["repaired.stl"] = sha256_file(repaired_stl)

        # Stage 3: Volume meshing
        mesh = generate_volume_mesh(repaired_stl, spec.mesh)
        mesh_vtk = run_dir / "mesh.vtu"
        mesh.save_vtk(mesh_vtk)
        manifest.mesh_summary = mesh.summary()
        manifest.file_hashes_sha256["mesh.vtu"] = sha256_file(mesh_vtk)

        # Stage 4: Mesh quality gate
        qrep = evaluate_mesh_quality(mesh, spec.mesh.quality_thresholds, raise_on_failure=True)
        manifest.mesh_quality = qrep
        manifest.diagnostics.extend(qrep.diagnostics)

        # Stage 5: Resample CSV fields (if any)
        resampled_fields: dict[str, ResampledField] = {}
        default_max_dist = spec.mesh.target_size * 2.5
        for fspec in spec.fields:
            f_path = _resolve_path(fspec.file, spec_dir, repo_root)
            if f_path.is_file():
                manifest.file_hashes_sha256[f"field:{fspec.name}"] = sha256_file(f_path)
            rf = resample_field_to_mesh(
                fspec,
                mesh,
                base_dir=spec_dir,
                default_max_distance=default_max_dist,
                raise_on_low_coverage=True,
            )
            resampled_fields[fspec.name] = rf
            manifest.field_reports.append(rf.report)
            manifest.diagnostics.extend(rf.report.diagnostics)

        # Stage 6: Write .feb via lxml on reference template
        tpl_raw = spec.template or cfg.febio.default_template
        tpl_path = _resolve_path(tpl_raw, spec_dir, repo_root)
        if tpl_path.is_file():
            manifest.file_hashes_sha256["template.feb"] = sha256_file(tpl_path)

        feb_path = run_dir / f"{spec.case_name}.feb"
        wrep = write_feb(
            spec,
            mesh,
            tpl_path,
            feb_path,
            resampled_fields=resampled_fields,
        )
        manifest.write_report = wrep
        manifest.diagnostics.extend(wrep.diagnostics)
        manifest.file_hashes_sha256[feb_path.name] = sha256_file(feb_path)

        # Stage 7: Static validation
        vrep: ValidationReport = validate_feb(
            feb_path,
            units=spec.units,
            defaults=cfg.defaults.validation,
            field_reports=manifest.field_reports,
        )
        manifest.validation = vrep
        manifest.diagnostics.extend(vrep.diagnostics)
        val_json = run_dir / "validation.json"
        val_json.write_text(vrep.model_dump_json(indent=2), encoding="utf-8")
        manifest.file_hashes_sha256["validation.json"] = sha256_file(val_json)

        if not vrep.passed:
            first_err = next(d for d in vrep.diagnostics if d.severity == Severity.ERROR)
            raise FebPrepError(
                first_err.code,
                f"Static validation failed ({vrep.error_count} error(s)): {first_err.message}",
                stage="feb_validate",
                context={"error_codes": [c.value for c in vrep.error_codes]},
                diagnostics=vrep.diagnostics,
            )

        # Stage 8: Optional FEBio smoke run (1-2 steps)
        if run_smoke:
            smoke_log = run_dir / f"{spec.case_name}_smoke.log"
            sres = run_febio_smoke(
                feb_path,
                executable=cfg.febio.executable,
                pinned_version=cfg.febio.pinned_version,
                timeout_seconds=cfg.febio.smoke_timeout_seconds,
                max_steps=smoke_steps,
                log_path=smoke_log,
            )
            manifest.smoke_run = sres
            if sres.febio_version_detected:
                manifest.tool_versions["febio"] = sres.febio_version_detected
            manifest.diagnostics.extend(sres.diagnostics)
            if Path(sres.log_path).is_file():
                manifest.file_hashes_sha256[Path(sres.log_path).name] = sha256_file(sres.log_path)

            if not sres.normal_termination or any(d.severity == Severity.ERROR for d in sres.diagnostics):
                first_err = next(
                    (d for d in sres.diagnostics if d.severity == Severity.ERROR),
                    Diagnostic(
                        code=ErrorCode.E_SMOKE_FAILED,
                        severity=Severity.ERROR,
                        stage="smoke_run",
                        message="FEBio smoke run did not terminate normally.",
                    ),
                )
                raise FebPrepError(
                    first_err.code,
                    first_err.message,
                    stage="smoke_run",
                    context=first_err.context,
                    diagnostics=sres.diagnostics,
                )

        manifest.status = "passed"
        manifest.save(run_dir / "manifest.json")
        return manifest

    except FebPrepError as exc:
        manifest.status = "failed"
        for d in exc.diagnostics:
            if d not in manifest.diagnostics:
                manifest.diagnostics.append(d)
        manifest.save(run_dir / "manifest.json")
        raise
