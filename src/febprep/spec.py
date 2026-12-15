"""Versioned Pydantic specification schema with numerical/physics tier metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from febprep.errors import ErrorCode, FebPrepError

Tier = Literal["numerical", "physics"]

SUPPORTED_SPEC_VERSIONS = {"1.0"}

# Conversion factors to SI base units (meters, newtons, kilograms, seconds)
_LENGTH_TO_M: dict[str, float] = {"m": 1.0, "cm": 1.0e-2, "mm": 1.0e-3}
_FORCE_TO_N: dict[str, float] = {"N": 1.0, "kN": 1.0e3, "mN": 1.0e-3}
_MASS_TO_KG: dict[str, float] = {"kg": 1.0, "tonne": 1.0e3, "g": 1.0e-3}
_TIME_TO_S: dict[str, float] = {"s": 1.0, "ms": 1.0e-3}


def _tier(t: Tier) -> dict[str, Any]:
    return {"tier": t}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UnitsSpec(StrictModel):
    """Explicit consistent physical unit system. Never guessed."""

    length: Literal["mm", "m", "cm"] = Field(
        ...,
        description="Length unit of the geometry (STL coordinates after stl_scale).",
        json_schema_extra=_tier("physics"),
    )
    force: Literal["N", "kN", "mN"] = Field(
        ...,
        description="Force unit.",
        json_schema_extra=_tier("physics"),
    )
    mass: Literal["tonne", "kg", "g"] = Field(
        ...,
        description="Mass unit consistent with force = mass * length / time^2.",
        json_schema_extra=_tier("physics"),
    )
    time: Literal["s", "ms"] = Field(
        ...,
        description="Time unit.",
        json_schema_extra=_tier("physics"),
    )
    stl_scale: float = Field(
        default=1.0,
        gt=0.0,
        description="Optional positive scale factor applied to raw STL coordinates to convert to units.length.",
        json_schema_extra=_tier("physics"),
    )

    @model_validator(mode="after")
    def _validate_newtonian_consistency(self) -> UnitsSpec:
        f_si = _FORCE_TO_N[self.force]
        expected_f_si = (
            _MASS_TO_KG[self.mass] * _LENGTH_TO_M[self.length] / (_TIME_TO_S[self.time] ** 2)
        )
        rel_err = abs(f_si - expected_f_si) / max(abs(f_si), 1e-30)
        if rel_err > 1e-9:
            raise ValueError(
                f"Inconsistent unit system ({self.length}, {self.force}, {self.mass}, {self.time}): "
                f"1 {self.mass}*{self.length}/{self.time}^2 = {expected_f_si:g} N != 1 {self.force} ({f_si:g} N). "
                f"Recommended consistent system: length=mm, force=N, mass=tonne, time=s (stress=MPa)."
            )
        return self

    def length_to_mm(self) -> float:
        return _LENGTH_TO_M[self.length] * 1.0e3

    def stress_to_mpa(self) -> float:
        """Factor to multiply a stress/modulus in model units to obtain MPa."""
        pa_per_model_stress = _FORCE_TO_N[self.force] / (_LENGTH_TO_M[self.length] ** 2)
        return pa_per_model_stress * 1.0e-6

    def stress_unit_name(self) -> str:
        if self.force == "N" and self.length == "mm":
            return "MPa"
        if self.force == "N" and self.length == "m":
            return "Pa"
        return f"{self.force}/{self.length}^2"


class GeometrySpec(StrictModel):
    stl_path: str = Field(
        ...,
        min_length=1,
        description="Path to input STL surface mesh (relative to spec file or absolute).",
        json_schema_extra=_tier("physics"),
    )
    repair_policy: Literal["none", "conservative", "strict"] = Field(
        default="conservative",
        description="STL repair mode: none (fail on any defect), conservative (repair within volume limit), strict (require clean input).",
        json_schema_extra=_tier("numerical"),
    )
    max_volume_change_pct: float = Field(
        default=2.0,
        ge=0.0,
        le=50.0,
        description="Maximum allowed percentage volume change during STL repair.",
        json_schema_extra=_tier("numerical"),
    )
    allow_multiple_components: bool = Field(
        default=False,
        description="Whether disconnected surface components are permitted.",
        json_schema_extra=_tier("physics"),
    )
    bbox_warn_min_mm: float = Field(
        default=0.1,
        gt=0.0,
        description="Lower bound (mm) on max bounding-box extent before issuing a plausibility warning.",
        json_schema_extra=_tier("numerical"),
    )
    bbox_warn_max_mm: float = Field(
        default=10000.0,
        gt=0.0,
        description="Upper bound (mm) on max bounding-box extent before issuing a plausibility warning.",
        json_schema_extra=_tier("numerical"),
    )


class QualityThresholdsSpec(StrictModel):
    max_aspect_ratio: float = Field(
        default=20.0,
        gt=1.0,
        description="Maximum allowable tetrahedral aspect ratio.",
        json_schema_extra=_tier("numerical"),
    )
    min_dihedral_deg: float = Field(
        default=5.0,
        gt=0.0,
        lt=70.5,
        description="Minimum allowable dihedral angle in degrees.",
        json_schema_extra=_tier("numerical"),
    )
    min_scaled_jacobian: float = Field(
        default=0.05,
        gt=0.0,
        le=1.0,
        description="Minimum allowable scaled Jacobian / shape quality metric.",
        json_schema_extra=_tier("numerical"),
    )
    min_volume: float = Field(
        default=1.0e-12,
        gt=0.0,
        description="Minimum allowable positive element volume in model length^3 units.",
        json_schema_extra=_tier("numerical"),
    )


class MeshSizeBoxSpec(StrictModel):
    type: Literal["box"] = Field(default="box", json_schema_extra=_tier("numerical"))
    xmin: float = Field(..., json_schema_extra=_tier("numerical"))
    xmax: float = Field(..., json_schema_extra=_tier("numerical"))
    ymin: float = Field(..., json_schema_extra=_tier("numerical"))
    ymax: float = Field(..., json_schema_extra=_tier("numerical"))
    zmin: float = Field(..., json_schema_extra=_tier("numerical"))
    zmax: float = Field(..., json_schema_extra=_tier("numerical"))
    vin: float = Field(..., gt=0.0, json_schema_extra=_tier("numerical"))
    vout: float = Field(..., gt=0.0, json_schema_extra=_tier("numerical"))
    thickness: float = Field(default=0.0, ge=0.0, json_schema_extra=_tier("numerical"))


class MeshSpec(StrictModel):
    element_type: Literal["tet4", "tet10"] = Field(
        default="tet4",
        description="3D volume element type (tet4 default, tet10 optional).",
        json_schema_extra=_tier("numerical"),
    )
    target_size: float = Field(
        ...,
        gt=0.0,
        description="Target characteristic mesh size in units.length.",
        json_schema_extra=_tier("numerical"),
    )
    min_size: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional minimum element size in units.length.",
        json_schema_extra=_tier("numerical"),
    )
    max_size: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional maximum element size in units.length.",
        json_schema_extra=_tier("numerical"),
    )
    size_field: MeshSizeBoxSpec | None = Field(
        default=None,
        description="Optional local mesh refinement size field.",
        json_schema_extra=_tier("numerical"),
    )
    algorithm_3d: Literal["delaunay", "hxt", "frontal"] = Field(
        default="delaunay",
        description="Gmsh 3D meshing algorithm.",
        json_schema_extra=_tier("numerical"),
    )
    optimize_netgen: bool = Field(
        default=True,
        description="Whether to run Netgen tetrahedral optimization in Gmsh.",
        json_schema_extra=_tier("numerical"),
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Random seed passed to Gmsh for deterministic meshing.",
        json_schema_extra=_tier("numerical"),
    )
    quality_thresholds: QualityThresholdsSpec = Field(
        default_factory=QualityThresholdsSpec,
        description="Quality gates checked after meshing.",
        json_schema_extra=_tier("numerical"),
    )


class FieldColumnMapping(StrictModel):
    x: str = Field(..., json_schema_extra=_tier("physics"))
    y: str = Field(..., json_schema_extra=_tier("physics"))
    z: str = Field(..., json_schema_extra=_tier("physics"))
    value: str = Field(..., json_schema_extra=_tier("physics"))
    id: str | None = Field(default=None, json_schema_extra=_tier("physics"))


class FieldSpec(StrictModel):
    name: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    file: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    type: Literal["per-element", "per-point"] = Field(..., json_schema_extra=_tier("physics"))
    columns: FieldColumnMapping = Field(..., json_schema_extra=_tier("physics"))
    delimiter: str = Field(default=",", json_schema_extra=_tier("physics"))
    units: str | None = Field(
        default=None,
        description="Documented physical unit of raw CSV values (for auditability).",
        json_schema_extra=_tier("physics"),
    )
    value_scale: float = Field(
        default=1.0,
        gt=0.0,
        description="Multiplicative factor converting CSV values into model units.",
        json_schema_extra=_tier("physics"),
    )
    coord_scale: float = Field(
        default=1.0,
        gt=0.0,
        description="Multiplicative factor converting CSV coordinates into units.length.",
        json_schema_extra=_tier("physics"),
    )
    resample_method: Literal["nearest", "idw"] = Field(
        default="nearest",
        json_schema_extra=_tier("numerical"),
    )
    idw_k: int = Field(default=4, ge=1, le=64, json_schema_extra=_tier("numerical"))
    idw_power: float = Field(default=2.0, gt=0.0, json_schema_extra=_tier("numerical"))
    max_distance: float | None = Field(
        default=None,
        gt=0.0,
        description="Maximum distance (units.length) to count an element as covered.",
        json_schema_extra=_tier("numerical"),
    )
    min_coverage: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Minimum fraction of target elements that must be covered.",
        json_schema_extra=_tier("numerical"),
    )


class FieldParameterRef(StrictModel):
    """Material parameter populated from a resampled field via mapping + clamp."""

    field: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    mapping: Literal["identity", "linear", "power_law"] = Field(
        default="identity",
        description="Mapping function: identity (x), linear (scale*x + offset), power_law (scale * x^exponent + offset).",
        json_schema_extra=_tier("physics"),
    )
    scale: float = Field(default=1.0, json_schema_extra=_tier("physics"))
    exponent: float = Field(default=1.0, json_schema_extra=_tier("physics"))
    offset: float = Field(default=0.0, json_schema_extra=_tier("physics"))
    clamp_min: float | None = Field(
        default=None,
        description="Minimum allowed mapped value (clamped and logged if triggered).",
        json_schema_extra=_tier("physics"),
    )
    clamp_max: float | None = Field(
        default=None,
        description="Maximum allowed mapped value (clamped and logged if triggered).",
        json_schema_extra=_tier("physics"),
    )

    @model_validator(mode="after")
    def _validate_clamps(self) -> FieldParameterRef:
        if self.clamp_min is not None and self.clamp_max is not None:
            if self.clamp_min > self.clamp_max:
                raise ValueError(
                    f"clamp_min ({self.clamp_min}) cannot exceed clamp_max ({self.clamp_max})."
                )
        return self


MaterialParamValue = Union[float, FieldParameterRef]


class MaterialSpec(StrictModel):
    name: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    type: Literal["isotropic elastic", "neo-Hookean"] = Field(
        ...,
        description="FEBio 4 constitutive model type.",
        json_schema_extra=_tier("physics"),
    )
    parameters: dict[str, MaterialParamValue] = Field(
        ...,
        description="Material parameters (e.g., E, v, density) as constants or FieldParameterRef.",
        json_schema_extra=_tier("physics"),
    )

    @model_validator(mode="after")
    def _validate_required_params(self) -> MaterialSpec:
        required = {"E", "v"}
        missing = required - set(self.parameters.keys())
        if missing:
            raise ValueError(
                f"Material '{self.name}' ({self.type}) missing required parameters: {sorted(missing)}"
            )
        return self


# --- Geometric selectors (discriminated union) ---


class PlaneSelectorSpec(StrictModel):
    type: Literal["plane"] = Field(default="plane", json_schema_extra=_tier("physics"))
    point: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
    normal: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
    tolerance: float = Field(..., gt=0.0, json_schema_extra=_tier("numerical"))
    half_space: Literal["on", "positive", "negative"] = Field(
        default="on",
        description="'on' selects within |signed_dist| <= tolerance; 'positive'/'negative' selects half-space.",
        json_schema_extra=_tier("physics"),
    )
    boundary_only: bool = Field(
        default=True,
        description="If True, restrict selection to boundary nodes/faces.",
        json_schema_extra=_tier("physics"),
    )


class BoxSelectorSpec(StrictModel):
    type: Literal["box"] = Field(default="box", json_schema_extra=_tier("physics"))
    min: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
    max: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
    boundary_only: bool = Field(default=True, json_schema_extra=_tier("physics"))

    @model_validator(mode="after")
    def _validate_bounds(self) -> BoxSelectorSpec:
        for i, axis in enumerate(("x", "y", "z")):
            if self.min[i] > self.max[i]:
                raise ValueError(f"Box selector min.{axis} ({self.min[i]}) > max.{axis} ({self.max[i]}).")
        return self


class SphereSelectorSpec(StrictModel):
    type: Literal["sphere"] = Field(default="sphere", json_schema_extra=_tier("physics"))
    center: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
    radius: float = Field(..., gt=0.0, json_schema_extra=_tier("physics"))
    boundary_only: bool = Field(default=True, json_schema_extra=_tier("physics"))


class NormalConeSelectorSpec(StrictModel):
    type: Literal["normal_cone"] = Field(default="normal_cone", json_schema_extra=_tier("physics"))
    direction: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
    max_angle_deg: float = Field(..., gt=0.0, le=180.0, json_schema_extra=_tier("physics"))
    origin: tuple[float, float, float] | None = Field(
        default=None,
        description="Optional spatial filter center combined with radius.",
        json_schema_extra=_tier("physics"),
    )
    radius: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional spatial radius around origin.",
        json_schema_extra=_tier("physics"),
    )


class RegionTagSelectorSpec(StrictModel):
    type: Literal["region_tag"] = Field(default="region_tag", json_schema_extra=_tier("physics"))
    tag: int = Field(..., json_schema_extra=_tier("physics"))
    boundary_only: bool = Field(default=True, json_schema_extra=_tier("physics"))


SelectorSpec = Union[
    PlaneSelectorSpec,
    BoxSelectorSpec,
    SphereSelectorSpec,
    NormalConeSelectorSpec,
    RegionTagSelectorSpec,
]


class RegionSpec(StrictModel):
    name: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    tag: int = Field(default=1, ge=1, json_schema_extra=_tier("physics"))
    material: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    selector: SelectorSpec | None = Field(
        default=None,
        description="Optional element-centroid selector to partition a single STL into regions (e.g., plane half-space).",
        json_schema_extra=_tier("physics"),
    )


class BoundaryConditionSpec(StrictModel):
    name: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    type: Literal["zero_displacement", "prescribed_displacement"] = Field(
        ...,
        json_schema_extra=_tier("physics"),
    )
    selector: SelectorSpec = Field(..., discriminator="type", json_schema_extra=_tier("physics"))
    dofs: list[Literal["x", "y", "z"]] = Field(
        ...,
        min_length=1,
        json_schema_extra=_tier("physics"),
    )
    value: float | None = Field(default=None, json_schema_extra=_tier("physics"))
    load_curve: int | None = Field(default=None, ge=1, json_schema_extra=_tier("physics"))
    relative: bool = Field(default=False, json_schema_extra=_tier("physics"))

    @model_validator(mode="after")
    def _validate_bc(self) -> BoundaryConditionSpec:
        if len(set(self.dofs)) != len(self.dofs):
            raise ValueError(f"Duplicate DOFs in boundary condition '{self.name}': {self.dofs}")
        if self.type == "prescribed_displacement":
            if self.value is None:
                raise ValueError(f"prescribed_displacement '{self.name}' requires 'value'.")
            if self.load_curve is None:
                raise ValueError(f"prescribed_displacement '{self.name}' requires 'load_curve'.")
        return self


class LoadSpec(StrictModel):
    name: str = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    type: Literal["pressure", "traction", "nodal_load"] = Field(
        ...,
        json_schema_extra=_tier("physics"),
    )
    selector: SelectorSpec = Field(..., discriminator="type", json_schema_extra=_tier("physics"))
    magnitude: float | None = Field(default=None, json_schema_extra=_tier("physics"))
    vector: tuple[float, float, float] | None = Field(default=None, json_schema_extra=_tier("physics"))
    dof: Literal["x", "y", "z"] | None = Field(default=None, json_schema_extra=_tier("physics"))
    load_curve: int = Field(..., ge=1, json_schema_extra=_tier("physics"))
    symmetric_stiffness: bool = Field(default=False, json_schema_extra=_tier("numerical"))
    linear: bool = Field(default=False, json_schema_extra=_tier("physics"))

    @model_validator(mode="after")
    def _validate_load(self) -> LoadSpec:
        if self.type == "pressure":
            if self.magnitude is None:
                raise ValueError(f"Pressure load '{self.name}' requires 'magnitude'.")
        elif self.type == "traction":
            if self.vector is None:
                raise ValueError(f"Traction load '{self.name}' requires 'vector' (tx, ty, tz).")
        elif self.type == "nodal_load":
            if self.magnitude is None or self.dof is None:
                raise ValueError(f"Nodal load '{self.name}' requires 'dof' and 'magnitude'.")
        return self


class LoadCurveSpec(StrictModel):
    id: int = Field(..., ge=1, json_schema_extra=_tier("physics"))
    interpolate: Literal["LINEAR", "STEP", "SMOOTH"] = Field(
        default="LINEAR",
        json_schema_extra=_tier("physics"),
    )
    extend: Literal["CONSTANT", "EXTRAPOLATE", "REPEAT", "REPEAT OFFSET"] = Field(
        default="CONSTANT",
        json_schema_extra=_tier("physics"),
    )
    points: list[tuple[float, float]] = Field(
        ...,
        min_length=2,
        json_schema_extra=_tier("physics"),
    )

    @model_validator(mode="after")
    def _validate_points(self) -> LoadCurveSpec:
        times = [p[0] for p in self.points]
        if any(times[i] > times[i + 1] for i in range(len(times) - 1)):
            raise ValueError(f"Load curve {self.id} times must be non-decreasing: {times}")
        return self


class TimeStepperSpec(StrictModel):
    dtmin: float = Field(default=0.001, gt=0.0, json_schema_extra=_tier("numerical"))
    dtmax: float = Field(default=0.1, gt=0.0, json_schema_extra=_tier("numerical"))
    max_retries: int = Field(default=5, ge=0, json_schema_extra=_tier("numerical"))
    opt_iter: int = Field(default=10, ge=1, json_schema_extra=_tier("numerical"))
    aggressiveness: float = Field(default=0.0, ge=0.0, json_schema_extra=_tier("numerical"))

    @model_validator(mode="after")
    def _validate_dt(self) -> TimeStepperSpec:
        if self.dtmin > self.dtmax:
            raise ValueError(f"time_stepper.dtmin ({self.dtmin}) > dtmax ({self.dtmax}).")
        return self


class SolverSpec(StrictModel):
    analysis: Literal["STATIC"] = Field(default="STATIC", json_schema_extra=_tier("physics"))
    time_steps: int = Field(default=10, ge=1, json_schema_extra=_tier("numerical"))
    step_size: float = Field(default=0.1, gt=0.0, json_schema_extra=_tier("numerical"))
    max_refs: int = Field(default=15, ge=1, json_schema_extra=_tier("numerical"))
    max_ups: int = Field(default=10, ge=0, json_schema_extra=_tier("numerical"))
    diverge_reform: bool = Field(default=True, json_schema_extra=_tier("numerical"))
    reform_each_time_step: bool = Field(default=True, json_schema_extra=_tier("numerical"))
    dtol: float = Field(default=0.001, gt=0.0, json_schema_extra=_tier("numerical"))
    etol: float = Field(default=0.01, gt=0.0, json_schema_extra=_tier("numerical"))
    rtol: float = Field(default=0.0, ge=0.0, json_schema_extra=_tier("numerical"))
    lstol: float = Field(default=0.9, gt=0.0, le=1.0, json_schema_extra=_tier("numerical"))
    min_residual: float = Field(default=1.0e-20, ge=0.0, json_schema_extra=_tier("numerical"))
    qn_method: Literal["BFGS", "BROYDEN", "FULL_NEWTON"] = Field(
        default="BFGS",
        json_schema_extra=_tier("numerical"),
    )
    time_stepper: TimeStepperSpec = Field(
        default_factory=TimeStepperSpec,
        json_schema_extra=_tier("numerical"),
    )


class LogDataSpec(StrictModel):
    data: str = Field(..., min_length=1, json_schema_extra=_tier("numerical"))
    file: str | None = Field(default=None, json_schema_extra=_tier("numerical"))
    delim: str = Field(default=",", json_schema_extra=_tier("numerical"))


class OutputSpec(StrictModel):
    plot_variables: list[str] = Field(
        default_factory=lambda: ["displacement", "stress", "relative volume"],
        json_schema_extra=_tier("numerical"),
    )
    log_node_data: list[LogDataSpec] = Field(
        default_factory=list,
        json_schema_extra=_tier("numerical"),
    )
    log_element_data: list[LogDataSpec] = Field(
        default_factory=list,
        json_schema_extra=_tier("numerical"),
    )


class Spec(StrictModel):
    """Top-level simulation preprocessing specification (spec.yaml)."""

    version: str = Field(..., json_schema_extra=_tier("physics"))
    case_name: str = Field(..., min_length=1, pattern=r"^[A-Za-z0-9._-]+$", json_schema_extra=_tier("physics"))
    template: str | None = Field(
        default=None,
        description="Optional override path to reference .feb template.",
        json_schema_extra=_tier("numerical"),
    )
    units: UnitsSpec = Field(..., json_schema_extra=_tier("physics"))
    geometry: GeometrySpec = Field(..., json_schema_extra=_tier("physics"))
    mesh: MeshSpec = Field(..., json_schema_extra=_tier("numerical"))
    fields: list[FieldSpec] = Field(default_factory=list, json_schema_extra=_tier("physics"))
    materials: list[MaterialSpec] = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    regions: list[RegionSpec] = Field(..., min_length=1, json_schema_extra=_tier("physics"))
    boundary_conditions: list[BoundaryConditionSpec] = Field(
        default_factory=list,
        json_schema_extra=_tier("physics"),
    )
    loads: list[LoadSpec] = Field(default_factory=list, json_schema_extra=_tier("physics"))
    load_curves: list[LoadCurveSpec] = Field(default_factory=list, json_schema_extra=_tier("physics"))
    solver: SolverSpec = Field(default_factory=SolverSpec, json_schema_extra=_tier("numerical"))
    output: OutputSpec = Field(default_factory=OutputSpec, json_schema_extra=_tier("numerical"))

    @model_validator(mode="after")
    def _validate_cross_refs(self) -> Spec:
        if self.version not in SUPPORTED_SPEC_VERSIONS:
            raise ValueError(
                f"Unsupported spec version '{self.version}'. Supported: {sorted(SUPPORTED_SPEC_VERSIONS)}"
            )
        # Unique names
        field_names = [f.name for f in self.fields]
        if len(set(field_names)) != len(field_names):
            raise ValueError(f"Duplicate field names: {field_names}")

        mat_names = [m.name for m in self.materials]
        if len(set(mat_names)) != len(mat_names):
            raise ValueError(f"Duplicate material names: {mat_names}")

        lc_ids = [lc.id for lc in self.load_curves]
        if len(set(lc_ids)) != len(lc_ids):
            raise ValueError(f"Duplicate load_curve ids: {lc_ids}")

        # Material field references
        field_set = set(field_names)
        for mat in self.materials:
            for pname, pval in mat.parameters.items():
                if isinstance(pval, FieldParameterRef) and pval.field not in field_set:
                    raise ValueError(
                        f"Material '{mat.name}' parameter '{pname}' references unknown field '{pval.field}'."
                    )

        # Region material references
        mat_set = set(mat_names)
        for reg in self.regions:
            if reg.material not in mat_set:
                raise ValueError(
                    f"Region '{reg.name}' references unknown material '{reg.material}'."
                )

        # Load curve references
        lc_set = set(lc_ids)
        for bc in self.boundary_conditions:
            if bc.load_curve is not None and bc.load_curve not in lc_set:
                raise ValueError(
                    f"Boundary condition '{bc.name}' references unknown load_curve {bc.load_curve}."
                )
        for ld in self.loads:
            if ld.load_curve not in lc_set:
                raise ValueError(
                    f"Load '{ld.name}' references unknown load_curve {ld.load_curve}."
                )
        return self


def load_spec(path: Path | str) -> Spec:
    """Load and validate a spec.yaml file, raising FebPrepError with stable error codes."""
    spec_path = Path(path)
    if not spec_path.is_file():
        raise FebPrepError(
            ErrorCode.E_SPEC_INVALID,
            f"Spec file not found: {spec_path}",
            stage="spec",
            context={"path": str(spec_path)},
        )
    try:
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise FebPrepError(
            ErrorCode.E_SPEC_INVALID,
            f"Malformed YAML in {spec_path}: {exc}",
            stage="spec",
            context={"path": str(spec_path)},
        ) from exc

    if not isinstance(raw, dict):
        raise FebPrepError(
            ErrorCode.E_SPEC_INVALID,
            f"Spec root must be a YAML mapping, got {type(raw).__name__}",
            stage="spec",
            context={"path": str(spec_path)},
        )

    if "units" not in raw or not isinstance(raw.get("units"), dict) or "length" not in raw["units"]:
        raise FebPrepError(
            ErrorCode.E_UNITS_MISSING,
            "Explicit 'units' block with 'length', 'force', 'mass', 'time' is required; febprep never guesses units.",
            stage="spec",
            context={"path": str(spec_path)},
        )

    try:
        return Spec.model_validate(raw)
    except ValidationError as exc:
        err_str = str(exc)
        code = ErrorCode.E_SPEC_INVALID
        if "Inconsistent unit system" in err_str:
            code = ErrorCode.E_UNITS_INCONSISTENT
        elif any(e["loc"][0] == "units" for e in exc.errors() if e.get("loc")):
            code = ErrorCode.E_UNITS_INVALID
        raise FebPrepError(
            code,
            f"Spec validation failed: {exc}",
            stage="spec",
            context={"path": str(spec_path), "errors": exc.errors()},
        ) from exc


def export_spec_json_schema() -> dict[str, Any]:
    """Export JSON Schema for Spec, including per-field `tier` metadata."""
    return Spec.model_json_schema()


# --- Tier introspection & diffing for downstream autonomous agents ---


class TierChange(BaseModel):
    path: str
    tier: Tier
    old: Any
    new: Any


class SpecTierDiff(BaseModel):
    changes: list[TierChange] = Field(default_factory=list)

    @property
    def physics_changes(self) -> list[TierChange]:
        return [c for c in self.changes if c.tier == "physics"]

    @property
    def numerical_changes(self) -> list[TierChange]:
        return [c for c in self.changes if c.tier == "numerical"]

    @property
    def is_numerical_only(self) -> bool:
        return len(self.physics_changes) == 0


def _resolve_field_tier(model_cls: type[BaseModel], field_name: str, default: Tier = "physics") -> Tier:
    info = model_cls.model_fields.get(field_name)
    if info is None:
        return default
    extra = info.json_schema_extra
    if isinstance(extra, dict) and extra.get("tier") in ("numerical", "physics"):
        return extra["tier"]  # type: ignore[return-value]
    return default


def _diff_models(old: Any, new: Any, prefix: str, inherited_tier: Tier, out: list[TierChange]) -> None:
    if isinstance(old, BaseModel) and isinstance(new, BaseModel) and type(old) is type(new):
        for fname in type(old).model_fields:
            ftier = _resolve_field_tier(type(old), fname, inherited_tier)
            child_path = f"{prefix}.{fname}" if prefix else fname
            _diff_models(getattr(old, fname), getattr(new, fname), child_path, ftier, out)
        return

    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            out.append(TierChange(path=prefix, tier=inherited_tier, old=old, new=new))
            return
        for idx, (o_item, n_item) in enumerate(zip(old, new)):
            _diff_models(o_item, n_item, f"{prefix}[{idx}]", inherited_tier, out)
        return

    if isinstance(old, dict) and isinstance(new, dict):
        keys = sorted(set(old.keys()) | set(new.keys()))
        for k in keys:
            child_path = f"{prefix}.{k}" if prefix else str(k)
            if k not in old or k not in new:
                out.append(TierChange(path=child_path, tier=inherited_tier, old=old.get(k), new=new.get(k)))
            else:
                _diff_models(old[k], new[k], child_path, inherited_tier, out)
        return

    if old != new:
        out.append(TierChange(path=prefix, tier=inherited_tier, old=old, new=new))


def diff_spec_tiers(old: Spec, new: Spec) -> SpecTierDiff:
    """Compare two specs and classify every changed field as numerical or physics."""
    changes: list[TierChange] = []
    _diff_models(old, new, "", "physics", changes)
    return SpecTierDiff(changes=changes)


def assert_numerical_only_edit(old: Spec, new: Spec) -> SpecTierDiff:
    """Raise E_SPEC_TIER_VIOLATION if any physics-tier parameter changed."""
    diff = diff_spec_tiers(old, new)
    if not diff.is_numerical_only:
        violating = [c.path for c in diff.physics_changes]
        raise FebPrepError(
            ErrorCode.E_SPEC_TIER_VIOLATION,
            f"Automated edit modified physics-tier parameters requiring human approval: {violating}",
            stage="spec",
            context={"physics_changes": [c.model_dump() for c in diff.physics_changes]},
        )
    return diff
