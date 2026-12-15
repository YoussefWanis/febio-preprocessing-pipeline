"""Integration tests running real examples (3 Thingi10K + Bologna femur + broken + hard nonlinear)."""

from __future__ import annotations

from pathlib import Path

import pytest

from febprep.errors import ErrorCode, FebPrepError
from febprep.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
THINGI_DIR = REPO_ROOT / "data" / "thingi10k"
FEMUR_DIR = REPO_ROOT / "data" / "bologna_femur"
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"


@pytest.mark.integration
@pytest.mark.parametrize(
    "case_name",
    [
        "thingi10k_linear_z",
        "thingi10k_two_region",
        "thingi10k_prescribed",
    ],
)
def test_thingi10k_good_cases_pass_validation_and_smoke(case_name: str, tmp_path: Path) -> None:
    if not (THINGI_DIR / "clean_1.stl").is_file():
        pytest.skip("Thingi10K dataset not downloaded (run scripts/download_thingi10k.py)")

    spec_path = REPO_ROOT / "examples" / case_name / "spec.yaml"
    manifest = run_pipeline(
        spec_path,
        out_base=tmp_path / case_name,
        run_smoke=True,
        smoke_steps=2,
        timestamp="test_run",
    )
    assert manifest.status == "passed"
    assert manifest.validation is not None and manifest.validation.passed
    assert manifest.smoke_run is not None and manifest.smoke_run.normal_termination
    assert manifest.smoke_run.febio_version_detected == "4.13.0"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("case_name", "expected_code"),
    [
        ("broken_open_stl", ErrorCode.E_STL_NOT_WATERTIGHT),
        ("broken_self_intersecting", ErrorCode.E_STL_SELF_INTERSECTING),
        ("broken_non_manifold", ErrorCode.E_STL_NON_MANIFOLD),
        ("broken_low_coverage", ErrorCode.E_FIELD_COVERAGE_LOW),
    ],
)
def test_broken_cases_fail_with_expected_error_code(
    case_name: str, expected_code: ErrorCode, tmp_path: Path
) -> None:
    if not (THINGI_DIR / "broken_open.stl").is_file():
        pytest.skip("Thingi10K dataset not downloaded (run scripts/download_thingi10k.py)")

    spec_path = REPO_ROOT / "examples" / case_name / "spec.yaml"
    with pytest.raises(FebPrepError) as exc_info:
        run_pipeline(
            spec_path,
            out_base=tmp_path / case_name,
            run_smoke=False,
            timestamp="test_run",
        )
    all_codes = {exc_info.value.code} | {d.code for d in exc_info.value.diagnostics}
    assert expected_code in all_codes, f"Expected {expected_code}, got {all_codes}"


@pytest.mark.integration
def test_hard_nonlinear_block_validates_and_reproduces_solver_failure(tmp_path: Path) -> None:
    if not (SYNTH_DIR / "hard_nonlinear_block.stl").is_file():
        pytest.skip("Run scripts/generate_hard_nonlinear_block.py first")

    spec_path = REPO_ROOT / "examples" / "hard_nonlinear_block" / "spec.yaml"
    # Static preprocessing + validation must pass
    manifest = run_pipeline(
        spec_path,
        out_base=tmp_path / "hard_no_smoke",
        run_smoke=False,
        timestamp="prep_only",
    )
    assert manifest.status == "passed"
    assert manifest.validation is not None and manifest.validation.passed

    # Aggressive near-incompressible large-compression smoke step reproduces solver failure
    with pytest.raises(FebPrepError) as exc_info:
        run_pipeline(
            spec_path,
            out_base=tmp_path / "hard_smoke",
            run_smoke=True,
            smoke_steps=2,
            timestamp="smoke_fail",
        )
    assert exc_info.value.code == ErrorCode.E_SMOKE_FAILED


@pytest.mark.integration
@pytest.mark.slow
def test_bologna_femur_resampling_validation_and_smoke(tmp_path: Path) -> None:
    if not (FEMUR_DIR / "femur_left_P80_E_centroids.csv").is_file():
        pytest.skip("Bologna femur dataset not downloaded (run scripts/download_bologna_femur.py)")

    spec_path = REPO_ROOT / "examples" / "bologna_femur" / "spec.yaml"
    manifest = run_pipeline(
        spec_path,
        out_base=tmp_path / "bologna_femur",
        run_smoke=True,
        smoke_steps=2,
        timestamp="test_run",
    )
    assert manifest.status == "passed"
    assert manifest.validation is not None and manifest.validation.passed
    assert len(manifest.field_reports) == 1
    assert manifest.field_reports[0].coverage >= 0.95
    assert manifest.smoke_run is not None and manifest.smoke_run.normal_termination
    assert manifest.smoke_run.febio_version_detected == "4.13.0"
