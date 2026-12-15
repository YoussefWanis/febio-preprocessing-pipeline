"""Stable machine-readable error codes and diagnostic models for febprep."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class ErrorCode(str, Enum):
    # Spec, config, units, environment
    E_SPEC_INVALID = "E_SPEC_INVALID"
    E_SPEC_TIER_VIOLATION = "E_SPEC_TIER_VIOLATION"
    E_UNITS_MISSING = "E_UNITS_MISSING"
    E_UNITS_INVALID = "E_UNITS_INVALID"
    E_UNITS_INCONSISTENT = "E_UNITS_INCONSISTENT"
    E_FEBIO_NOT_FOUND = "E_FEBIO_NOT_FOUND"
    E_FEBIO_VERSION_MISMATCH = "E_FEBIO_VERSION_MISMATCH"

    # STL check & repair
    E_STL_LOAD_FAILED = "E_STL_LOAD_FAILED"
    E_STL_EMPTY = "E_STL_EMPTY"
    E_STL_NOT_WATERTIGHT = "E_STL_NOT_WATERTIGHT"
    E_STL_NON_MANIFOLD = "E_STL_NON_MANIFOLD"
    E_STL_SELF_INTERSECTING = "E_STL_SELF_INTERSECTING"
    E_STL_MULTIPLE_COMPONENTS = "E_STL_MULTIPLE_COMPONENTS"
    E_STL_DEGENERATE_FACES = "E_STL_DEGENERATE_FACES"
    E_STL_REPAIR_FAILED = "E_STL_REPAIR_FAILED"
    E_STL_REPAIR_VOL_DRIFT = "E_STL_REPAIR_VOL_DRIFT"
    W_STL_BBOX_PLAUSIBILITY = "W_STL_BBOX_PLAUSIBILITY"
    W_STL_MULTIPLE_COMPONENTS = "W_STL_MULTIPLE_COMPONENTS"

    # Meshing & quality
    E_MESH_GENERATION_FAILED = "E_MESH_GENERATION_FAILED"
    E_MESH_EMPTY = "E_MESH_EMPTY"
    E_MESH_NEG_JACOBIAN = "E_MESH_NEG_JACOBIAN"
    E_MESH_DEGENERATE_ELEMENT = "E_MESH_DEGENERATE_ELEMENT"
    E_MESH_QUALITY_ASPECT_RATIO = "E_MESH_QUALITY_ASPECT_RATIO"
    E_MESH_QUALITY_DIHEDRAL = "E_MESH_QUALITY_DIHEDRAL"
    E_MESH_QUALITY_JACOBIAN = "E_MESH_QUALITY_JACOBIAN"
    E_MESH_QUALITY_VOLUME = "E_MESH_QUALITY_VOLUME"
    E_ELEM_SURF_MISMATCH = "E_ELEM_SURF_MISMATCH"

    # Fields & parameter maps
    E_FIELD_FILE_NOT_FOUND = "E_FIELD_FILE_NOT_FOUND"
    E_FIELD_COLUMN_MISSING = "E_FIELD_COLUMN_MISSING"
    E_FIELD_NAN_OR_INF = "E_FIELD_NAN_OR_INF"
    E_FIELD_COVERAGE_LOW = "E_FIELD_COVERAGE_LOW"
    E_FIELD_EMPTY = "E_FIELD_EMPTY"
    E_FIELD_MAPPING_INVALID = "E_FIELD_MAPPING_INVALID"
    W_FIELD_CLAMPED = "W_FIELD_CLAMPED"

    # Geometric selectors
    E_SELECTOR_UNKNOWN_TYPE = "E_SELECTOR_UNKNOWN_TYPE"
    E_SELECTOR_INVALID = "E_SELECTOR_INVALID"
    E_EMPTY_NODESET = "E_EMPTY_NODESET"
    E_EMPTY_SURFACE = "E_EMPTY_SURFACE"

    # FEBio XML & static validation
    E_XML_MALFORMED = "E_XML_MALFORMED"
    E_TEMPLATE_NOT_FOUND = "E_TEMPLATE_NOT_FOUND"
    E_REF_MISSING_MATERIAL = "E_REF_MISSING_MATERIAL"
    E_REF_MISSING_NODESET = "E_REF_MISSING_NODESET"
    E_REF_MISSING_SURFACE = "E_REF_MISSING_SURFACE"
    E_REF_MISSING_LOADCURVE = "E_REF_MISSING_LOADCURVE"
    E_REF_MISSING_DOMAIN = "E_REF_MISSING_DOMAIN"
    E_REF_MISSING_ELEMENTDATA = "E_REF_MISSING_ELEMENTDATA"
    E_NO_CONSTRAINTS = "E_NO_CONSTRAINTS"
    E_RIGID_BODY_MOTION = "E_RIGID_BODY_MOTION"
    E_MATERIAL_PARAM_OUT_OF_RANGE = "E_MATERIAL_PARAM_OUT_OF_RANGE"

    # Smoke run
    E_SMOKE_TIMEOUT = "E_SMOKE_TIMEOUT"
    E_SMOKE_FAILED = "E_SMOKE_FAILED"


class Diagnostic(BaseModel):
    """Structured error, warning, or informational finding."""

    code: ErrorCode
    severity: Severity = Severity.ERROR
    message: str
    stage: str = "general"
    context: dict[str, Any] = Field(default_factory=dict)


class FebPrepError(Exception):
    """Pipeline exception carrying a stable ErrorCode and structured context."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        stage: str = "general",
        context: dict[str, Any] | None = None,
        diagnostics: list[Diagnostic] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.stage = stage
        self.context = context or {}
        self.diagnostics = diagnostics or [
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                message=message,
                stage=stage,
                context=self.context,
            )
        ]
        super().__init__(f"[{code.value}] {message}")
