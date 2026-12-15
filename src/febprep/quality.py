"""Per-element tetrahedral mesh quality evaluation and threshold gating."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from febprep.errors import Diagnostic, ErrorCode, FebPrepError, Severity
from febprep.mesher import VolumeMesh
from febprep.spec import QualityThresholdsSpec


class MetricSummary(BaseModel):
    min: float
    p05: float
    median: float
    p95: float
    max: float


class MeshQualityReport(BaseModel):
    element_type: str
    element_count: int
    negative_jacobian_count: int
    negative_jacobian_ids: list[int] = Field(default_factory=list)
    degenerate_volume_count: int
    total_volume: float
    volume: MetricSummary
    scaled_jacobian: MetricSummary
    aspect_ratio: MetricSummary
    min_dihedral_deg: MetricSummary
    passed: bool
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def _summarize(arr: np.ndarray) -> MetricSummary:
    if len(arr) == 0:
        return MetricSummary(min=0.0, p05=0.0, median=0.0, p95=0.0, max=0.0)
    return MetricSummary(
        min=float(np.min(arr)),
        p05=float(np.percentile(arr, 5)),
        median=float(np.median(arr)),
        p95=float(np.percentile(arr, 95)),
        max=float(np.max(arr)),
    )


def compute_tet_metrics(mesh: VolumeMesh) -> dict[str, np.ndarray]:
    """Compute signed volume, scaled Jacobian, aspect ratio, and min dihedral angle (deg) per tet."""
    c = mesh.nodes[mesh.elements[:, :4]]  # (M, 4, 3)
    v0, v1, v2, v3 = c[:, 0], c[:, 1], c[:, 2], c[:, 3]

    # 6 edges
    e01 = v1 - v0
    e02 = v2 - v0
    e03 = v3 - v0
    e12 = v2 - v1
    e13 = v3 - v1
    e23 = v3 - v2

    # Signed volume: J = ((v1-v0) x (v2-v0)) . (v3-v0) = 6 * V
    det_j = np.einsum("ij,ij->i", np.cross(e01, e02), e03)
    signed_vol = det_j / 6.0

    # Edge lengths
    l01 = np.linalg.norm(e01, axis=1)
    l02 = np.linalg.norm(e02, axis=1)
    l03 = np.linalg.norm(e03, axis=1)
    l12 = np.linalg.norm(e12, axis=1)
    l13 = np.linalg.norm(e13, axis=1)
    l23 = np.linalg.norm(e23, axis=1)
    edge_lengths = np.stack([l01, l02, l03, l12, l13, l23], axis=1)
    max_edge = np.max(edge_lengths, axis=1)

    # Scaled Jacobian: min over 4 corners of det_j / (prod of 3 incident edge lengths) * sqrt(2)
    # Regular tet has det_j = l^3 / sqrt(2) -> scaled_jacobian = 1.0
    p0 = l01 * l02 * l03
    p1 = l01 * l12 * l13
    p2 = l02 * l12 * l23
    p3 = l03 * l13 * l23
    max_prod = np.maximum.reduce([p0, p1, p2, p3])
    scaled_jac = np.where(max_prod > 1e-30, (det_j * np.sqrt(2.0)) / max_prod, 0.0)
    scaled_jac = np.clip(scaled_jac, -1.0, 1.0)

    # Outward face normals (for positively oriented tet) and face areas
    # Face 0 opposite v3: (v0, v2, v1) -> (v2-v0) x (v1-v0) = e02 x e01
    # Face 1 opposite v2: (v0, v1, v3) -> e01 x e03
    # Face 2 opposite v1: (v0, v3, v2) -> e03 x e02
    # Face 3 opposite v0: (v1, v2, v3) -> e12 x e13
    n0 = np.cross(e02, e01)
    n1 = np.cross(e01, e03)
    n2 = np.cross(e03, e02)
    n3 = np.cross(e12, e13)

    a0 = 0.5 * np.linalg.norm(n0, axis=1)
    a1 = 0.5 * np.linalg.norm(n1, axis=1)
    a2 = 0.5 * np.linalg.norm(n2, axis=1)
    a3 = 0.5 * np.linalg.norm(n3, axis=1)
    total_area = a0 + a1 + a2 + a3

    # Aspect ratio = l_max / (2 * sqrt(6) * r_in), r_in = 3*|V| / sum(A_i)
    # Regular tet has AR = 1.0
    r_in = np.where(total_area > 1e-30, 3.0 * np.abs(signed_vol) / total_area, 0.0)
    aspect_ratio = np.where(r_in > 1e-30, max_edge / (2.0 * np.sqrt(6.0) * r_in), np.inf)

    # Unit normals (flip sign for inverted tets so dihedral stays geometric in [0, 180])
    sign = np.where(det_j >= 0.0, 1.0, -1.0)[:, None]
    u0 = sign * n0 / np.maximum(2.0 * a0[:, None], 1e-30)
    u1 = sign * n1 / np.maximum(2.0 * a1[:, None], 1e-30)
    u2 = sign * n2 / np.maximum(2.0 * a2[:, None], 1e-30)
    u3 = sign * n3 / np.maximum(2.0 * a3[:, None], 1e-30)

    face_pairs = ((u0, u1), (u0, u2), (u0, u3), (u1, u2), (u1, u3), (u2, u3))
    dihedrals = []
    for ua, ub in face_pairs:
        cos_theta = np.clip(-np.einsum("ij,ij->i", ua, ub), -1.0, 1.0)
        dihedrals.append(np.degrees(np.arccos(cos_theta)))
    min_dihedral_deg = np.min(np.stack(dihedrals, axis=1), axis=1)

    return {
        "signed_volume": signed_vol,
        "scaled_jacobian": scaled_jac,
        "aspect_ratio": aspect_ratio,
        "min_dihedral_deg": min_dihedral_deg,
    }


def evaluate_mesh_quality(
    mesh: VolumeMesh,
    thresholds: QualityThresholdsSpec,
    *,
    raise_on_failure: bool = False,
) -> MeshQualityReport:
    """Evaluate mesh quality metrics and gate against configured thresholds."""
    if len(mesh.elements) == 0:
        diag = Diagnostic(
            code=ErrorCode.E_MESH_EMPTY,
            severity=Severity.ERROR,
            stage="quality",
            message="Mesh contains 0 elements.",
        )
        if raise_on_failure:
            raise FebPrepError(ErrorCode.E_MESH_EMPTY, diag.message, stage="quality", diagnostics=[diag])
        empty = _summarize(np.empty(0))
        return MeshQualityReport(
            element_type=mesh.element_type,
            element_count=0,
            negative_jacobian_count=0,
            degenerate_volume_count=0,
            total_volume=0.0,
            volume=empty,
            scaled_jacobian=empty,
            aspect_ratio=empty,
            min_dihedral_deg=empty,
            passed=False,
            diagnostics=[diag],
        )

    metrics = compute_tet_metrics(mesh)
    svol = metrics["signed_volume"]
    sjac = metrics["scaled_jacobian"]
    ar = metrics["aspect_ratio"]
    mdih = metrics["min_dihedral_deg"]

    diagnostics: list[Diagnostic] = []

    neg_mask = svol < 0.0
    neg_count = int(np.sum(neg_mask))
    neg_ids = (np.nonzero(neg_mask)[0][:25] + 1).tolist()  # 1-based FEBio IDs
    if neg_count > 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_NEG_JACOBIAN,
                severity=Severity.ERROR,
                stage="quality",
                message=f"Found {neg_count} element(s) with negative Jacobian / inverted orientation.",
                context={
                    "count": neg_count,
                    "sample_element_ids": neg_ids,
                    "min_signed_volume": float(np.min(svol)),
                },
            )
        )

    degen_mask = np.abs(svol) <= thresholds.min_volume
    degen_count = int(np.sum(degen_mask))
    if degen_count > 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_QUALITY_VOLUME,
                severity=Severity.ERROR,
                stage="quality",
                message=(
                    f"Found {degen_count} element(s) with |volume| <= {thresholds.min_volume:g}."
                ),
                context={
                    "count": degen_count,
                    "sample_element_ids": (np.nonzero(degen_mask)[0][:25] + 1).tolist(),
                    "min_abs_volume": float(np.min(np.abs(svol))),
                },
            )
        )

    bad_ar_mask = ar > thresholds.max_aspect_ratio
    if np.any(bad_ar_mask):
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_QUALITY_ASPECT_RATIO,
                severity=Severity.ERROR,
                stage="quality",
                message=(
                    f"{int(np.sum(bad_ar_mask))} element(s) exceed max aspect ratio "
                    f"{thresholds.max_aspect_ratio:g} (worst={float(np.max(ar)):.3f})."
                ),
                context={
                    "count": int(np.sum(bad_ar_mask)),
                    "worst_aspect_ratio": float(np.max(ar)),
                    "threshold": thresholds.max_aspect_ratio,
                    "sample_element_ids": (np.nonzero(bad_ar_mask)[0][:25] + 1).tolist(),
                },
            )
        )

    bad_dih_mask = mdih < thresholds.min_dihedral_deg
    if np.any(bad_dih_mask):
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_QUALITY_DIHEDRAL,
                severity=Severity.ERROR,
                stage="quality",
                message=(
                    f"{int(np.sum(bad_dih_mask))} element(s) below min dihedral angle "
                    f"{thresholds.min_dihedral_deg:g} deg (worst={float(np.min(mdih)):.3f} deg)."
                ),
                context={
                    "count": int(np.sum(bad_dih_mask)),
                    "worst_dihedral_deg": float(np.min(mdih)),
                    "threshold": thresholds.min_dihedral_deg,
                    "sample_element_ids": (np.nonzero(bad_dih_mask)[0][:25] + 1).tolist(),
                },
            )
        )

    bad_jac_mask = (~neg_mask) & (sjac < thresholds.min_scaled_jacobian)
    if np.any(bad_jac_mask):
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_MESH_QUALITY_JACOBIAN,
                severity=Severity.ERROR,
                stage="quality",
                message=(
                    f"{int(np.sum(bad_jac_mask))} element(s) below min scaled Jacobian "
                    f"{thresholds.min_scaled_jacobian:g} (worst={float(np.min(sjac[~neg_mask])):.4f})."
                ),
                context={
                    "count": int(np.sum(bad_jac_mask)),
                    "worst_scaled_jacobian": float(np.min(sjac[~neg_mask])),
                    "threshold": thresholds.min_scaled_jacobian,
                    "sample_element_ids": (np.nonzero(bad_jac_mask)[0][:25] + 1).tolist(),
                },
            )
        )

    passed = not any(d.severity == Severity.ERROR for d in diagnostics)
    report = MeshQualityReport(
        element_type=mesh.element_type,
        element_count=int(len(mesh.elements)),
        negative_jacobian_count=neg_count,
        negative_jacobian_ids=neg_ids,
        degenerate_volume_count=degen_count,
        total_volume=float(np.sum(svol)),
        volume=_summarize(svol),
        scaled_jacobian=_summarize(sjac),
        aspect_ratio=_summarize(ar),
        min_dihedral_deg=_summarize(mdih),
        passed=passed,
        diagnostics=diagnostics,
    )

    if raise_on_failure and not passed:
        first = next(d for d in diagnostics if d.severity == Severity.ERROR)
        raise FebPrepError(
            first.code,
            first.message,
            stage="quality",
            context=first.context,
            diagnostics=diagnostics,
        )
    return report
