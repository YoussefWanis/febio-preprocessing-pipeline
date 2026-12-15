"""Per-element and per-point CSV field loading, mesh resampling, coverage checks, and parameter mapping."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from scipy.spatial import cKDTree

from febprep.errors import Diagnostic, ErrorCode, FebPrepError, Severity
from febprep.mesher import VolumeMesh
from febprep.spec import FieldParameterRef, FieldSpec


class FieldResampleReport(BaseModel):
    name: str
    file: str
    field_type: str
    units: str | None = None
    source_point_count: int
    target_element_count: int
    resample_method: str
    max_distance_used: float
    coverage: float
    min_coverage: float
    uncovered_count: int
    nn_distance_median: float
    nn_distance_p95: float
    nn_distance_max: float
    source_min: float
    source_median: float
    source_max: float
    resampled_min: float
    resampled_median: float
    resampled_max: float
    source_bbox_min: list[float]
    source_bbox_max: list[float]
    target_bbox_min: list[float]
    target_bbox_max: list[float]
    passed: bool
    diagnostics: list[Diagnostic] = Field(default_factory=list)


class MappedParameterReport(BaseModel):
    material_name: str
    parameter_name: str
    field_name: str
    mapping: str
    element_count: int
    pre_clamp_min: float
    pre_clamp_max: float
    post_clamp_min: float
    post_clamp_median: float
    post_clamp_max: float
    clamped_low_count: int
    clamped_high_count: int
    clamp_min: float | None = None
    clamp_max: float | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)


@dataclass
class ResampledField:
    name: str
    values: np.ndarray  # (M,) float64 aligned with mesh.elements
    nn_distances: np.ndarray  # (M,) float64
    report: FieldResampleReport


def load_csv_field(field_spec: FieldSpec, base_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load (coords [K,3], values [K]) from a CSV field file with strict validation."""
    raw_path = Path(field_spec.file)
    csv_path = raw_path if raw_path.is_absolute() or base_dir is None else (base_dir / raw_path)
    if not csv_path.is_file():
        raise FebPrepError(
            ErrorCode.E_FIELD_FILE_NOT_FOUND,
            f"Field '{field_spec.name}' CSV file not found: {csv_path}",
            stage="fields",
            context={"field": field_spec.name, "path": str(csv_path)},
        )

    cols = field_spec.columns
    required_cols = [cols.x, cols.y, cols.z, cols.value]

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    vals: list[float] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=field_spec.delimiter)
        if reader.fieldnames is None:
            raise FebPrepError(
                ErrorCode.E_FIELD_EMPTY,
                f"Field '{field_spec.name}' CSV has no header row: {csv_path}",
                stage="fields",
                context={"field": field_spec.name, "path": str(csv_path)},
            )
        # Strip surrounding whitespace in header names for matching
        clean_headers = {h.strip(): h for h in reader.fieldnames if h is not None}
        missing = [c for c in required_cols if c not in clean_headers]
        if missing:
            raise FebPrepError(
                ErrorCode.E_FIELD_COLUMN_MISSING,
                f"Field '{field_spec.name}' CSV missing required column(s) {missing}. "
                f"Found: {sorted(clean_headers.keys())}",
                stage="fields",
                context={
                    "field": field_spec.name,
                    "missing_columns": missing,
                    "available_columns": sorted(clean_headers.keys()),
                },
            )
        kx, ky, kz, kv = (
            clean_headers[cols.x],
            clean_headers[cols.y],
            clean_headers[cols.z],
            clean_headers[cols.value],
        )
        for row_idx, row in enumerate(reader, start=2):
            try:
                xs.append(float(row[kx]))
                ys.append(float(row[ky]))
                zs.append(float(row[kz]))
                vals.append(float(row[kv]))
            except (TypeError, ValueError) as exc:
                raise FebPrepError(
                    ErrorCode.E_FIELD_NAN_OR_INF,
                    f"Non-numeric entry in field '{field_spec.name}' at CSV line {row_idx}: {exc}",
                    stage="fields",
                    context={"field": field_spec.name, "line": row_idx},
                ) from exc

    if len(vals) == 0:
        raise FebPrepError(
            ErrorCode.E_FIELD_EMPTY,
            f"Field '{field_spec.name}' CSV contains 0 data rows: {csv_path}",
            stage="fields",
            context={"field": field_spec.name, "path": str(csv_path)},
        )

    coords = np.column_stack([xs, ys, zs]).astype(np.float64) * float(field_spec.coord_scale)
    values = np.asarray(vals, dtype=np.float64) * float(field_spec.value_scale)

    if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(values)):
        bad_rows = np.nonzero(~np.all(np.isfinite(coords), axis=1) | ~np.isfinite(values))[0][:20].tolist()
        raise FebPrepError(
            ErrorCode.E_FIELD_NAN_OR_INF,
            f"Field '{field_spec.name}' contains NaN or Inf values.",
            stage="fields",
            context={"field": field_spec.name, "sample_row_indices": bad_rows},
        )

    return coords, values


def resample_field_to_mesh(
    field_spec: FieldSpec,
    mesh: VolumeMesh,
    *,
    base_dir: Path | None = None,
    default_max_distance: float | None = None,
    raise_on_low_coverage: bool = True,
) -> ResampledField:
    """Load a CSV field and resample it onto target mesh element centroids."""
    src_coords, src_values = load_csv_field(field_spec, base_dir=base_dir)
    target_pts = mesh.element_centroids()

    if len(target_pts) == 0:
        raise FebPrepError(
            ErrorCode.E_MESH_EMPTY,
            f"Cannot resample field '{field_spec.name}' onto an empty mesh.",
            stage="fields",
        )

    tree = cKDTree(src_coords)
    if field_spec.resample_method == "nearest":
        dists, indices = tree.query(target_pts, k=1)
        nn_dists = np.asarray(dists, dtype=np.float64)
        resampled = src_values[np.asarray(indices, dtype=np.int64)].astype(np.float64)
    else:
        k = min(int(field_spec.idw_k), len(src_coords))
        dists, indices = tree.query(target_pts, k=k)
        if k == 1:
            dists = dists[:, None]
            indices = indices[:, None]
        nn_dists = dists[:, 0].astype(np.float64)
        exact_mask = dists[:, 0] <= 1e-12
        weights = np.where(dists > 1e-12, 1.0 / np.power(np.maximum(dists, 1e-12), field_spec.idw_power), 0.0)
        w_sum = np.sum(weights, axis=1)
        safe_w_sum = np.where(w_sum > 0.0, w_sum, 1.0)
        idw_vals = np.sum(weights * src_values[indices], axis=1) / safe_w_sum
        resampled = np.where(exact_mask, src_values[indices[:, 0]], idw_vals).astype(np.float64)

    # Determine coverage distance threshold
    if field_spec.max_distance is not None:
        max_dist = float(field_spec.max_distance)
    elif default_max_distance is not None:
        max_dist = float(default_max_distance)
    else:
        ext = float(np.max(target_pts.max(axis=0) - target_pts.min(axis=0)))
        max_dist = max(ext * 0.15, 1e-6)

    covered_mask = nn_dists <= max_dist
    coverage = float(np.mean(covered_mask))
    uncovered_count = int(np.sum(~covered_mask))

    diagnostics: list[Diagnostic] = []
    if coverage < field_spec.min_coverage:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_FIELD_COVERAGE_LOW,
                severity=Severity.ERROR,
                stage="fields",
                message=(
                    f"Field '{field_spec.name}' coverage is {coverage:.2%} "
                    f"(below minimum {field_spec.min_coverage:.2%}; "
                    f"{uncovered_count}/{len(target_pts)} elements farther than {max_dist:.4g})."
                ),
                context={
                    "field": field_spec.name,
                    "coverage": coverage,
                    "min_coverage": field_spec.min_coverage,
                    "max_distance": max_dist,
                    "uncovered_count": uncovered_count,
                    "nn_distance_max": float(np.max(nn_dists)),
                },
            )
        )

    passed = not any(d.severity == Severity.ERROR for d in diagnostics)
    report = FieldResampleReport(
        name=field_spec.name,
        file=field_spec.file,
        field_type=field_spec.type,
        units=field_spec.units,
        source_point_count=int(len(src_values)),
        target_element_count=int(len(target_pts)),
        resample_method=field_spec.resample_method,
        max_distance_used=max_dist,
        coverage=coverage,
        min_coverage=field_spec.min_coverage,
        uncovered_count=uncovered_count,
        nn_distance_median=float(np.median(nn_dists)),
        nn_distance_p95=float(np.percentile(nn_dists, 95)),
        nn_distance_max=float(np.max(nn_dists)),
        source_min=float(np.min(src_values)),
        source_median=float(np.median(src_values)),
        source_max=float(np.max(src_values)),
        resampled_min=float(np.min(resampled)),
        resampled_median=float(np.median(resampled)),
        resampled_max=float(np.max(resampled)),
        source_bbox_min=src_coords.min(axis=0).tolist(),
        source_bbox_max=src_coords.max(axis=0).tolist(),
        target_bbox_min=target_pts.min(axis=0).tolist(),
        target_bbox_max=target_pts.max(axis=0).tolist(),
        passed=passed,
        diagnostics=diagnostics,
    )

    if raise_on_low_coverage and not passed:
        err = diagnostics[0]
        raise FebPrepError(
            err.code,
            err.message,
            stage="fields",
            context=err.context,
            diagnostics=diagnostics,
        )

    return ResampledField(
        name=field_spec.name,
        values=resampled,
        nn_distances=nn_dists,
        report=report,
    )


def apply_parameter_mapping(
    field_values: np.ndarray,
    ref: FieldParameterRef,
    *,
    material_name: str,
    parameter_name: str,
) -> tuple[np.ndarray, MappedParameterReport]:
    """Apply constitutive mapping (identity, linear, power_law) and clamping, logging all clamps."""
    raw = np.asarray(field_values, dtype=np.float64)
    if ref.mapping == "identity":
        mapped = raw.copy()
    elif ref.mapping == "linear":
        mapped = ref.scale * raw + ref.offset
    elif ref.mapping == "power_law":
        if np.any(raw < 0.0) and float(ref.exponent) != int(ref.exponent):
            raise FebPrepError(
                ErrorCode.E_FIELD_MAPPING_INVALID,
                f"Cannot apply non-integer power_law exponent ({ref.exponent}) to negative values "
                f"in field '{ref.field}' (min={float(np.min(raw)):.6g}).",
                stage="fields",
                context={"field": ref.field, "min_value": float(np.min(raw)), "exponent": ref.exponent},
            )
        mapped = ref.scale * np.power(raw, ref.exponent) + ref.offset
    else:
        raise FebPrepError(
            ErrorCode.E_FIELD_MAPPING_INVALID,
            f"Unsupported mapping '{ref.mapping}'.",
            stage="fields",
        )

    if not np.all(np.isfinite(mapped)):
        raise FebPrepError(
            ErrorCode.E_FIELD_NAN_OR_INF,
            f"Mapped parameter '{material_name}.{parameter_name}' produced NaN/Inf values.",
            stage="fields",
            context={"material": material_name, "parameter": parameter_name, "field": ref.field},
        )

    pre_min = float(np.min(mapped))
    pre_max = float(np.max(mapped))
    clamped_low = 0
    clamped_high = 0
    out = mapped.copy()
    diagnostics: list[Diagnostic] = []

    if ref.clamp_min is not None:
        low_mask = out < ref.clamp_min
        clamped_low = int(np.sum(low_mask))
        if clamped_low > 0:
            out[low_mask] = float(ref.clamp_min)

    if ref.clamp_max is not None:
        high_mask = out > ref.clamp_max
        clamped_high = int(np.sum(high_mask))
        if clamped_high > 0:
            out[high_mask] = float(ref.clamp_max)

    if clamped_low > 0 or clamped_high > 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.W_FIELD_CLAMPED,
                severity=Severity.WARNING,
                stage="fields",
                message=(
                    f"Clamped '{material_name}.{parameter_name}' from field '{ref.field}': "
                    f"{clamped_low} element(s) below {ref.clamp_min}, "
                    f"{clamped_high} element(s) above {ref.clamp_max} "
                    f"(pre=[{pre_min:.4g}, {pre_max:.4g}] -> post=[{float(np.min(out)):.4g}, {float(np.max(out)):.4g}])."
                ),
                context={
                    "material": material_name,
                    "parameter": parameter_name,
                    "field": ref.field,
                    "clamped_low_count": clamped_low,
                    "clamped_high_count": clamped_high,
                    "pre_clamp_min": pre_min,
                    "pre_clamp_max": pre_max,
                    "post_clamp_min": float(np.min(out)),
                    "post_clamp_max": float(np.max(out)),
                },
            )
        )

    report = MappedParameterReport(
        material_name=material_name,
        parameter_name=parameter_name,
        field_name=ref.field,
        mapping=ref.mapping,
        element_count=int(len(out)),
        pre_clamp_min=pre_min,
        pre_clamp_max=pre_max,
        post_clamp_min=float(np.min(out)),
        post_clamp_median=float(np.median(out)),
        post_clamp_max=float(np.max(out)),
        clamped_low_count=clamped_low,
        clamped_high_count=clamped_high,
        clamp_min=ref.clamp_min,
        clamp_max=ref.clamp_max,
        diagnostics=diagnostics,
    )
    return out, report
