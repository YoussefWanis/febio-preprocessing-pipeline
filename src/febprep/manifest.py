"""Per-run manifest.json recording tool versions, SHA-256 hashes, repairs, mesh stats, and validation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from febprep import __version__
from febprep.errors import Diagnostic
from febprep.feb_validate import ValidationReport
from febprep.feb_writer import WriteReport
from febprep.fields import FieldResampleReport
from febprep.mesher import MeshSummary
from febprep.quality import MeshQualityReport
from febprep.smoke_run import SmokeRunResult
from febprep.stl_repair import StlRepairReport


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_tool_versions(febio_version: str | None = None) -> dict[str, str]:
    versions: dict[str, str] = {
        "febprep": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if febio_version:
        versions["febio"] = febio_version
    for pkg in ("gmsh", "meshio", "trimesh", "numpy", "scipy", "lxml", "pydantic", "pyyaml", "pymeshfix"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


class RunManifest(BaseModel):
    case_name: str
    spec_version: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    run_dir: str
    status: str  # "passed" | "failed"
    tool_versions: dict[str, str] = Field(default_factory=dict)
    file_hashes_sha256: dict[str, str] = Field(default_factory=dict)
    units: dict[str, Any] = Field(default_factory=dict)
    stl_repair: StlRepairReport | None = None
    mesh_summary: MeshSummary | None = None
    mesh_quality: MeshQualityReport | None = None
    field_reports: list[FieldResampleReport] = Field(default_factory=list)
    write_report: WriteReport | None = None
    validation: ValidationReport | None = None
    smoke_run: SmokeRunResult | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out
