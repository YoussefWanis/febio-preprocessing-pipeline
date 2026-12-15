"""Flask REST API controlling the febprep preprocessing engine and serving the React UI."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

from api.heatmap import compute_force_heatmap, run_febio_with_reaction_log
from febprep.config import find_repo_root, load_config
from febprep.errors import ErrorCode, FebPrepError
from febprep.manifest import collect_tool_versions
from febprep.pipeline import run_pipeline
from febprep.spec import (
    Spec,
    assert_numerical_only_edit,
    diff_spec_tiers,
    export_spec_json_schema,
    load_spec,
)

REPO_ROOT = find_repo_root()
UI_DIR = REPO_ROOT / "UI"
EXAMPLES_DIR = REPO_ROOT / "examples"
RUNS_DIR = REPO_ROOT / "runs"


def _safe_child(base: Path, *parts: str) -> Path | None:
    try:
        target = (base.joinpath(*parts)).resolve()
        target.relative_to(base.resolve())
        return target
    except Exception:
        return None


def _resolve_relative_spec_paths(raw_yaml: str, base_dir: Path) -> str:
    """Resolve relative stl_path, template, and field file paths against `base_dir`."""
    data = yaml.safe_load(raw_yaml)
    if not isinstance(data, dict):
        return raw_yaml

    geom = data.get("geometry")
    if isinstance(geom, dict) and isinstance(geom.get("stl_path"), str):
        p = Path(geom["stl_path"])
        if not p.is_absolute():
            cand = (base_dir / p).resolve()
            if cand.exists():
                geom["stl_path"] = str(cand)

    if isinstance(data.get("template"), str):
        tp = Path(data["template"])
        if not tp.is_absolute():
            cand = (base_dir / tp).resolve()
            if cand.exists():
                data["template"] = str(cand)

    fields = data.get("fields")
    if isinstance(fields, list):
        for f in fields:
            if isinstance(f, dict) and isinstance(f.get("file"), str):
                fp = Path(f["file"])
                if not fp.is_absolute():
                    cand = (base_dir / fp).resolve()
                    if cand.exists():
                        f["file"] = str(cand)

    return yaml.safe_dump(data, sort_keys=False)


def create_app(*, runs_dir: Path | None = None, examples_dir: Path | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    CORS(app)

    cfg = load_config()
    active_runs_dir = (runs_dir or RUNS_DIR).resolve()
    active_examples_dir = (examples_dir or EXAMPLES_DIR).resolve()
    active_runs_dir.mkdir(parents=True, exist_ok=True)

    # --- Static React UI routes ---

    @app.get("/")
    def serve_index() -> Response:
        return send_from_directory(UI_DIR, "index.html")

    @app.get("/explainer")
    def serve_explainer() -> Response:
        return send_from_directory(UI_DIR, "explainer.html")

    @app.get("/ui/<path:asset>")
    def serve_ui_asset(asset: str) -> Response:
        return send_from_directory(UI_DIR, asset)

    # --- API routes ---

    @app.get("/api/health")
    def api_health() -> Response:
        return jsonify(
            {
                "status": "ok",
                "febio": cfg.febio.model_dump(),
                "tool_versions": collect_tool_versions(febio_version=cfg.febio.pinned_version),
            }
        )

    @app.get("/api/schema")
    def api_schema() -> Response:
        return jsonify(export_spec_json_schema())

    @app.get("/api/examples")
    def api_examples() -> Response:
        items: list[dict[str, Any]] = []
        if active_examples_dir.is_dir():
            for spec_file in sorted(active_examples_dir.glob("*/spec.yaml")):
                folder = spec_file.parent.name
                raw = spec_file.read_text(encoding="utf-8")
                parsed: dict[str, Any] | None = None
                stl_exists = False
                try:
                    spec = load_spec(spec_file)
                    parsed = spec.model_dump()
                    stl_p = Path(spec.geometry.stl_path)
                    if not stl_p.is_absolute():
                        stl_p = (spec_file.parent / stl_p).resolve()
                    stl_exists = stl_p.is_file()
                except Exception:
                    pass
                category = "good"
                if folder.startswith("broken_"):
                    category = "broken"
                elif folder.startswith("hard_"):
                    category = "hard_nonlinear"
                items.append(
                    {
                        "id": folder,
                        "category": category,
                        "spec_path": str(spec_file),
                        "stl_exists": stl_exists,
                        "spec": parsed,
                        "raw_yaml": raw,
                    }
                )
        return jsonify({"examples": items})

    @app.get("/api/examples/<case_id>")
    def api_get_example(case_id: str) -> tuple[Response, int] | Response:
        target = _safe_child(active_examples_dir, case_id, "spec.yaml")
        if target is None or not target.is_file():
            return jsonify({"error": f"Example '{case_id}' not found"}), 404
        raw = target.read_text(encoding="utf-8")
        spec = load_spec(target)
        return jsonify({"id": case_id, "raw_yaml": raw, "spec": spec.model_dump()})

    @app.post("/api/validate-spec")
    def api_validate_spec() -> Response:
        body = request.get_json(silent=True) or {}
        raw_yaml = body.get("spec_yaml", "")
        base_example = body.get("base_example")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_spec = Path(tmp) / "spec.yaml"
            tmp_spec.write_text(raw_yaml, encoding="utf-8")
            try:
                new_spec = load_spec(tmp_spec)
            except FebPrepError as exc:
                return jsonify(
                    {
                        "valid": False,
                        "error_code": exc.code.value,
                        "message": exc.message,
                        "context": exc.context,
                    }
                )

        tier_diff_payload = None
        if base_example:
            base_file = _safe_child(active_examples_dir, str(base_example), "spec.yaml")
            if base_file and base_file.is_file():
                old_spec = load_spec(base_file)
                tdiff = diff_spec_tiers(old_spec, new_spec)
                tier_diff_payload = {
                    "is_numerical_only": tdiff.is_numerical_only,
                    "changes": [c.model_dump() for c in tdiff.changes],
                }

        return jsonify(
            {
                "valid": True,
                "spec": new_spec.model_dump(),
                "tier_diff": tier_diff_payload,
            }
        )

    @app.post("/api/run")
    def api_run() -> tuple[Response, int] | Response:
        body = request.get_json(silent=True) or {}
        example_id = body.get("example")
        raw_yaml = body.get("spec_yaml")
        run_smoke = bool(body.get("run_smoke", True))
        smoke_steps = int(body.get("smoke_steps", 2))
        include_reactions = bool(body.get("include_reaction_forces", True))
        numerical_only = bool(body.get("numerical_only", False))

        base_dir = REPO_ROOT
        base_spec_obj: Spec | None = None
        if example_id:
            ex_file = _safe_child(active_examples_dir, str(example_id), "spec.yaml")
            if ex_file is None or not ex_file.is_file():
                return jsonify({"ok": False, "error": {"code": "E_SPEC_INVALID", "message": f"Example '{example_id}' not found"}}), 404
            base_dir = ex_file.parent
            if raw_yaml is None:
                raw_yaml = ex_file.read_text(encoding="utf-8")
            try:
                base_spec_obj = load_spec(ex_file)
            except Exception:
                base_spec_obj = None

        if not raw_yaml:
            return jsonify({"ok": False, "error": {"code": "E_SPEC_INVALID", "message": "Provide 'example' or 'spec_yaml'."}}), 400

        # Resolve relative paths so the temporary spec file works regardless of directory
        resolved_yaml = _resolve_relative_spec_paths(raw_yaml, base_dir)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_spec = Path(tmp) / "spec.yaml"
            tmp_spec.write_text(resolved_yaml, encoding="utf-8")

            # Optional numerical-only tier guard (demonstrating autonomous agent safety boundary)
            try:
                parsed_spec = load_spec(tmp_spec)
                if numerical_only and base_spec_obj is not None:
                    assert_numerical_only_edit(base_spec_obj, parsed_spec)
            except FebPrepError as exc:
                return jsonify(
                    {
                        "ok": False,
                        "error": {
                            "code": exc.code.value,
                            "stage": exc.stage,
                            "message": exc.message,
                            "context": exc.context,
                        },
                    }
                )

            case_out_base = active_runs_dir / parsed_spec.case_name
            run_dir = (case_out_base / ts).resolve()

            # Execute core febprep pipeline
            pipeline_error: dict[str, Any] | None = None
            manifest_dict: dict[str, Any] | None = None
            try:
                # If include_reactions and run_smoke, we run core pipeline with smoke enabled,
                # then also capture nodal Rx;Ry;Rz reactions from a separate _forces_smoke.feb copy
                manifest = run_pipeline(
                    tmp_spec,
                    out_base=case_out_base,
                    config=cfg,
                    run_smoke=run_smoke,
                    smoke_steps=smoke_steps,
                    timestamp=ts,
                )
                manifest_dict = manifest.model_dump()
            except FebPrepError as exc:
                pipeline_error = {
                    "code": exc.code.value,
                    "stage": exc.stage,
                    "message": exc.message,
                    "context": exc.context,
                }
                mf = run_dir / "manifest.json"
                if mf.is_file():
                    manifest_dict = json.loads(mf.read_text(encoding="utf-8"))

            # If a .feb file was produced, compute separate Force Distribution Heatmap!
            heatmap_data: dict[str, Any] | None = None
            feb_file = run_dir / f"{parsed_spec.case_name}.feb"
            if feb_file.is_file():
                if run_smoke and include_reactions and pipeline_error is None:
                    try:
                        run_febio_with_reaction_log(feb_file, config=cfg, max_steps=smoke_steps)
                    except Exception:
                        pass
                try:
                    heatmap_data = compute_force_heatmap(run_dir, feb_path=feb_file, save_json=True)
                except Exception:
                    heatmap_data = None

            return jsonify(
                {
                    "ok": pipeline_error is None,
                    "run_id": f"{parsed_spec.case_name}/{ts}",
                    "case_name": parsed_spec.case_name,
                    "timestamp": ts,
                    "manifest": manifest_dict,
                    "force_heatmap": heatmap_data,
                    "spec_yaml": (run_dir / "spec.yaml").read_text(encoding="utf-8")
                    if (run_dir / "spec.yaml").is_file()
                    else raw_yaml,
                    "error": pipeline_error,
                }
            )

    @app.get("/api/runs")
    def api_list_runs() -> Response:
        runs: list[dict[str, Any]] = []
        if active_runs_dir.is_dir():
            for mf in active_runs_dir.glob("*/*/manifest.json"):
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    rdir = mf.parent
                    case_name = rdir.parent.name
                    ts = rdir.name
                    febs = [p for p in rdir.glob("*.feb") if not p.name.endswith("_smoke.feb")]
                    runs.append(
                        {
                            "run_id": f"{case_name}/{ts}",
                            "case_name": data.get("case_name", case_name),
                            "timestamp": ts,
                            "timestamp_utc": data.get("timestamp_utc", ""),
                            "status": data.get("status", "unknown"),
                            "element_count": (data.get("mesh_summary") or {}).get("element_count"),
                            "node_count": (data.get("mesh_summary") or {}).get("node_count"),
                            "smoke_passed": (data.get("smoke_run") or {}).get("normal_termination"),
                            "has_feb": len(febs) > 0,
                            "has_heatmap": (rdir / "force_heatmap.json").is_file(),
                            "error_codes": [
                                d.get("code")
                                for d in data.get("diagnostics", [])
                                if d.get("severity") == "error"
                            ],
                        }
                    )
                except Exception:
                    continue
        runs.sort(key=lambda r: r.get("timestamp_utc") or r.get("timestamp") or "", reverse=True)
        return jsonify({"runs": runs})

    @app.get("/api/runs/<case_name>/<timestamp>")
    def api_get_run(case_name: str, timestamp: str) -> tuple[Response, int] | Response:
        rdir = _safe_child(active_runs_dir, case_name, timestamp)
        if rdir is None or not rdir.is_dir():
            return jsonify({"error": f"Run '{case_name}/{timestamp}' not found"}), 404

        mf = rdir / "manifest.json"
        manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else None
        spec_file = rdir / "spec.yaml"
        spec_yaml = spec_file.read_text(encoding="utf-8") if spec_file.is_file() else ""

        hm_file = rdir / "force_heatmap.json"
        heatmap = None
        if hm_file.is_file():
            heatmap = json.loads(hm_file.read_text(encoding="utf-8"))
        else:
            febs = [p for p in rdir.glob("*.feb") if not p.name.endswith("_smoke.feb")]
            if febs:
                try:
                    heatmap = compute_force_heatmap(rdir, feb_path=febs[0], save_json=True)
                except Exception:
                    heatmap = None

        artifacts = sorted(
            [p.name for p in rdir.iterdir() if p.is_file()]
        )
        return jsonify(
            {
                "run_id": f"{case_name}/{timestamp}",
                "case_name": case_name,
                "timestamp": timestamp,
                "manifest": manifest,
                "spec_yaml": spec_yaml,
                "force_heatmap": heatmap,
                "artifacts": artifacts,
            }
        )

    @app.get("/api/runs/<case_name>/<timestamp>/force-heatmap")
    def api_get_force_heatmap(case_name: str, timestamp: str) -> tuple[Response, int] | Response:
        rdir = _safe_child(active_runs_dir, case_name, timestamp)
        if rdir is None or not rdir.is_dir():
            return jsonify({"error": f"Run '{case_name}/{timestamp}' not found"}), 404

        hm_file = rdir / "force_heatmap.json"
        if hm_file.is_file() and request.args.get("refresh") != "1":
            return jsonify(json.loads(hm_file.read_text(encoding="utf-8")))

        febs = [p for p in rdir.glob("*.feb") if not p.name.endswith("_smoke.feb")]
        if not febs:
            return jsonify({"error": "No .feb file exists for this run (failed before XML writer)."}), 404

        data = compute_force_heatmap(rdir, feb_path=febs[0], save_json=True)
        return jsonify(data)

    @app.get("/api/runs/<case_name>/<timestamp>/artifacts/<filename>")
    def api_get_artifact(case_name: str, timestamp: str, filename: str) -> tuple[Response, int] | Response:
        rdir = _safe_child(active_runs_dir, case_name, timestamp)
        if rdir is None or not rdir.is_dir():
            return jsonify({"error": "Run not found"}), 404
        target = _safe_child(rdir, filename)
        if target is None or not target.is_file():
            return jsonify({"error": "Artifact not found"}), 404
        return send_from_directory(rdir, target.name, as_attachment=request.args.get("download") == "1")

    return app


def main() -> None:
    app = create_app()
    print("Starting febprep Flask API + React UI at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
