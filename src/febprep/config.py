"""Global pipeline configuration loader (config.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class FebioConfig(BaseModel):
    executable: str = "C:/Program Files/FEBioStudio/bin/febio4.exe"
    pinned_version: str = "4.13.0"
    feb_format_version: str = "4.0"
    default_template: str = "templates/reference_static.feb"
    smoke_timeout_seconds: int = 120


class StlRepairDefaults(BaseModel):
    max_volume_change_pct: float = 2.0
    degenerate_area_tol: float = 1.0e-12
    duplicate_vertex_tol: float = 1.0e-9
    bbox_min_extent_mm: float = 0.1
    bbox_max_extent_mm: float = 10000.0


class MeshQualityDefaults(BaseModel):
    max_aspect_ratio: float = 20.0
    min_dihedral_deg: float = 5.0
    min_scaled_jacobian: float = 0.05
    min_volume: float = 1.0e-12


class FieldDefaults(BaseModel):
    min_coverage: float = 0.95
    idw_k: int = 4
    idw_power: float = 2.0


class ValidationDefaults(BaseModel):
    rbm_svd_tol: float = 1.0e-8
    poisson_min: float = -0.99
    poisson_max: float = 0.4999
    youngs_modulus_min_mpa: float = 1.0e-6
    youngs_modulus_max_mpa: float = 1.0e7


class PipelineDefaults(BaseModel):
    gmsh_seed: int = 42
    gmsh_threads: int = 1
    stl_repair: StlRepairDefaults = Field(default_factory=StlRepairDefaults)
    mesh_quality: MeshQualityDefaults = Field(default_factory=MeshQualityDefaults)
    fields: FieldDefaults = Field(default_factory=FieldDefaults)
    validation: ValidationDefaults = Field(default_factory=ValidationDefaults)


class AppConfig(BaseModel):
    febio: FebioConfig = Field(default_factory=FebioConfig)
    defaults: PipelineDefaults = Field(default_factory=PipelineDefaults)


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing config.yaml or pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "config.yaml").is_file() or (candidate / "pyproject.toml").is_file():
            return candidate
    return current


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load global config from config.yaml, or return defaults if absent."""
    if path is not None:
        cfg_path = Path(path)
    else:
        cfg_path = find_repo_root() / "config.yaml"
    if not cfg_path.is_file():
        return AppConfig()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(data)
