"""FEBio 4.13 smoke runner: executes febio4 with timeout, captures stdout + .log, parses structured result."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from lxml import etree
from pydantic import BaseModel, Field

from febprep.errors import Diagnostic, ErrorCode, FebPrepError, Severity


class SmokeRunResult(BaseModel):
    feb_path: str
    log_path: str
    executable: str
    febio_version_detected: str | None = None
    pinned_version: str | None = None
    exit_code: int | None = None
    timed_out: bool = False
    normal_termination: bool = False
    steps_completed: int = 0
    elapsed_seconds: float = 0.0
    error_lines: list[str] = Field(default_factory=list)
    stdout_tail: str = ""
    diagnostics: list[Diagnostic] = Field(default_factory=list)


_VERSION_RE = re.compile(r"version\s+(\d+\.\d+\.\d+)", re.IGNORECASE)
_NORMAL_TERM_RE = re.compile(r"N\s*O\s*R\s*M\s*A\s*L\s+T\s*E\s*R\s*M\s*I\s*N\s*A\s*T\s*I\s*O\s*N")
_ERROR_TERM_RE = re.compile(r"E\s*R\s*R\s*O\s*R\s+T\s*E\s*R\s*M\s*I\s*N\s*A\s*T\s*I\s*O\s*N")
_CONVERGED_RE = re.compile(r"converged\s+at\s+time", re.IGNORECASE)


def _create_step_limited_feb(src_feb: Path, dst_feb: Path, max_steps: int) -> None:
    """Create a smoke-test copy of `src_feb` capped to `max_steps` using lxml."""
    parser = etree.XMLParser(remove_blank_text=True)
    tree = etree.parse(str(src_feb), parser)
    root = tree.getroot()
    ts = root.find("Control/time_steps")
    if ts is not None and ts.text is not None:
        try:
            orig = int(ts.text.strip())
            if orig > max_steps:
                ts.text = str(max_steps)
        except ValueError:
            pass
    etree.indent(root, space="\t")
    xml_bytes = etree.tostring(tree, xml_declaration=True, encoding="UTF-8", pretty_print=True)
    dst_feb.write_bytes(xml_bytes.replace(b"\r\n", b"\n"))


def run_febio_smoke(
    feb_path: Path | str,
    *,
    executable: str | Path = "C:/Program Files/FEBioStudio/bin/febio4.exe",
    pinned_version: str | None = "4.13.0",
    timeout_seconds: int = 120,
    max_steps: int | None = None,
    log_path: Path | str | None = None,
) -> SmokeRunResult:
    """Run FEBio on `feb_path` (optionally capped to `max_steps`) and return structured outcome."""
    src_feb = Path(feb_path).resolve()
    exe_path = Path(executable)

    if not exe_path.is_file():
        raise FebPrepError(
            ErrorCode.E_FEBIO_NOT_FOUND,
            f"FEBio executable not found: {exe_path}",
            stage="smoke_run",
            context={"executable": str(exe_path)},
        )

    if not src_feb.is_file():
        raise FebPrepError(
            ErrorCode.E_SMOKE_FAILED,
            f"Input .feb file not found: {src_feb}",
            stage="smoke_run",
            context={"feb_path": str(src_feb)},
        )

    run_feb = src_feb
    if max_steps is not None:
        run_feb = src_feb.with_name(f"{src_feb.stem}_smoke.feb")
        _create_step_limited_feb(src_feb, run_feb, max_steps)

    out_log = Path(log_path).resolve() if log_path is not None else run_feb.with_suffix(".log")
    out_log.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(exe_path), "-i", str(run_feb), "-o", str(out_log)]
    t0 = time.perf_counter()
    timed_out = False
    stdout_text = ""
    stderr_text = ""
    exit_code: int | None = None

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(run_feb.parent),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        stdout_text = proc.stdout or ""
        stderr_text = proc.stderr or ""
        exit_code = int(proc.returncode)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr_text = (exc.stderr or "") if isinstance(exc.stderr, str) else ""

    elapsed = time.perf_counter() - t0
    log_text = out_log.read_text(encoding="utf-8", errors="replace") if out_log.is_file() else ""
    combined = stdout_text + "\n" + stderr_text + "\n" + log_text

    ver_match = _VERSION_RE.search(combined)
    detected_version = ver_match.group(1) if ver_match else None

    normal_term = bool(_NORMAL_TERM_RE.search(combined)) and not bool(_ERROR_TERM_RE.search(combined))
    steps_completed = len(_CONVERGED_RE.findall(log_text or stdout_text))

    error_lines = [
        line.strip()
        for line in combined.splitlines()
        if any(tok in line.upper() for tok in ("FATAL ERROR", "ERROR TERMINATION", "NEGATIVE JACOBIAN", "UNKNOWN"))
    ][:30]

    diagnostics: list[Diagnostic] = []
    if pinned_version and detected_version and detected_version != pinned_version:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_FEBIO_VERSION_MISMATCH,
                severity=Severity.ERROR,
                stage="smoke_run",
                message=f"FEBio version {detected_version} does not match pinned version {pinned_version}.",
                context={"detected": detected_version, "pinned": pinned_version},
            )
        )

    if timed_out:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_SMOKE_TIMEOUT,
                severity=Severity.ERROR,
                stage="smoke_run",
                message=f"FEBio smoke run timed out after {timeout_seconds}s.",
                context={"timeout_seconds": timeout_seconds, "feb_path": str(run_feb)},
            )
        )
    elif not normal_term or exit_code != 0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.E_SMOKE_FAILED,
                severity=Severity.ERROR,
                stage="smoke_run",
                message=f"FEBio did not terminate normally (exit_code={exit_code}, normal_termination={normal_term}).",
                context={
                    "exit_code": exit_code,
                    "normal_termination": normal_term,
                    "error_lines": error_lines[:10],
                },
            )
        )

    return SmokeRunResult(
        feb_path=str(run_feb),
        log_path=str(out_log),
        executable=str(exe_path),
        febio_version_detected=detected_version,
        pinned_version=pinned_version,
        exit_code=exit_code,
        timed_out=timed_out,
        normal_termination=normal_term,
        steps_completed=steps_completed,
        elapsed_seconds=round(elapsed, 4),
        error_lines=error_lines,
        stdout_tail="\n".join(stdout_text.splitlines()[-40:]),
        diagnostics=diagnostics,
    )
