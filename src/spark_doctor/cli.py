from __future__ import annotations

import os
from collections.abc import Callable
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import IO, Any, NoReturn, Optional, TypeVar

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console

from . import __version__
from .collectors import (
    collect_cuda_env,
    collect_docker,
    collect_firmware,
    collect_gpu,
    collect_logs,
    collect_memory,
    collect_network,
    collect_os,
    collect_processes,
)
from .models import CollectorStatus, MetricSample, ScanReport
from .privacy import redact_report, redact_text
from .recipes.validator import load_recipe, validate_recipe
from .reports import render_console, render_forum, render_github, render_markdown
from .reports.console import SEVERITY_COLOR
from .rules import ALL_RULES, run_rules

app = typer.Typer(add_completion=False, help="Spark Doctor: local diagnostic CLI for DGX Spark.")
recipe_app = typer.Typer(add_completion=False, help="Recipe validation commands.")
app.add_typer(recipe_app, name="recipe")

console = Console()
Collected = TypeVar("Collected")

SPARK_DIR = Path(".spark-doctor")
REPORTS_DIR = SPARK_DIR / "reports"


class ReportFormat(str, Enum):
    markdown = "markdown"
    forum = "forum"
    github = "github"


_RENDERERS: dict[ReportFormat, Callable[[ScanReport], str]] = {
    ReportFormat.markdown: render_markdown,
    ReportFormat.forum: render_forum,
    ReportFormat.github: render_github,
}


def _exit_code_for(report: ScanReport) -> int:
    if report.incomplete:
        return 3
    sev = {f.severity for f in report.findings}
    if "critical" in sev:
        return 2
    if "warning" in sev:
        return 1
    return 0


def _input_error(kind: str, error: Exception, code: int) -> NoReturn:
    if isinstance(error, ValidationError):
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'document'}: {e['msg']}"
            for e in error.errors(include_input=False, include_url=False)
        )
    elif isinstance(error, OSError):
        details = "Cannot read the input file; check its path and permissions."
    else:
        details = "Expected a valid JSON scan." if kind == "scan" else "Expected a valid YAML recipe mapping."
    typer.echo(redact_text(f"Invalid {kind}: {details}"), err=True)
    raise typer.Exit(code=code)


def _load_report(path: Path) -> ScanReport:
    try:
        return ScanReport.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as error:
        _input_error("scan", error, 3)


def _collect(
    report: ScanReport,
    name: str,
    collector: Callable[[], tuple[Collected, CollectorStatus]],
    fallback: Collected,
) -> Collected:
    try:
        data, status = collector()
    except Exception as error:  # noqa: BLE001
        data = fallback
        status = CollectorStatus(name=name, ok=False, errors=[f"{type(error).__name__}: {error}"])
    report.collector_statuses.append(status)
    return data


def _output_error(path: Path, error: OSError) -> NoReturn:
    # Exit 3, not Python's default 1, which would read as a "warning" diagnosis.
    typer.echo(redact_text(f"Cannot write {path}: {error.strerror or error}"), err=True)
    raise typer.Exit(code=3)


def _open_private(path: Path, *, exclusive: bool = False) -> IO[str]:
    # Reports can quote log lines and process arguments; keep new files owner-only.
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    return os.fdopen(os.open(path, flags, 0o600), "w", encoding="utf-8")


def _write_output(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _open_private(path) as fh:
            fh.write(text)
    except OSError as error:
        _output_error(path, error)


def _save_default(report: ScanReport) -> Path:
    stamp = report.created_at.strftime("%Y-%m-%dT%H%M%S")
    text = report.model_dump_json(indent=2)
    try:
        for directory in (SPARK_DIR, REPORTS_DIR):
            directory.mkdir(mode=0o700, exist_ok=True)
        suffix = 0
        while True:
            path = REPORTS_DIR / (f"{stamp}-{suffix}.json" if suffix else f"{stamp}.json")
            try:
                fh = _open_private(path, exclusive=True)
            except FileExistsError:
                suffix += 1
                continue
            with fh:
                fh.write(text)
            return path
    except OSError as error:
        _output_error(REPORTS_DIR, error)


def _build_report(
    *,
    sample_seconds: int,
    read_logs: bool,
    include_logs: bool,
    use_sudo: bool,
    anonymize: bool,
    include_network_identifiers: bool,
    python_executable: str,
) -> ScanReport:
    report = ScanReport(anonymized=anonymize)

    def gpu_snapshot() -> tuple[tuple[dict[str, Any], list[MetricSample]], CollectorStatus]:
        data, samples, status = collect_gpu(sample_seconds=sample_seconds)
        return (data, samples), status

    report.os = _collect(report, "os", collect_os, {})
    report.firmware = _collect(report, "firmware", lambda: collect_firmware(use_sudo=use_sudo), {})
    report.gpu, report.gpu_samples = _collect(report, "gpu", gpu_snapshot, ({}, []))
    report.memory = _collect(report, "memory", collect_memory, None)
    report.cuda_env = _collect(report, "cuda_env", lambda: collect_cuda_env(python_executable=python_executable), {})
    report.docker = _collect(report, "docker", collect_docker, {})
    report.processes = _collect(report, "processes", collect_processes, [])
    report.network = _collect(report, "network", collect_network, {})

    if read_logs:
        logs = _collect(report, "logs", collect_logs, {})
        report.log_evidence = logs.pop("evidence", [])
        report.logs = logs
        if not include_logs:
            report.collector_statuses[-1].optional = True

    report.findings = run_rules(report)
    # Raw log text leaves the machine only on explicit opt-in. The matched lines in
    # log_evidence are kept so `doctor --from` reproduces the log-based findings.
    if not include_logs:
        report.logs = {}

    if anonymize:
        report = redact_report(report, include_network_identifiers=include_network_identifiers)

    return report


@app.command()
def version() -> None:
    """Print Spark Doctor version."""
    console.print(f"spark-doctor {__version__}")


@app.command()
def scan(
    sample_seconds: int = typer.Option(5, "--sample-seconds", min=1, help="GPU sampling duration."),
    python_executable: str = typer.Option("python3", "--python", help="Python interpreter for the workload's CUDA/package checks (default: python3 on PATH)."),
    # readable=False on scan paths: Typer would reject an unreadable one with exit 2, which means "critical".
    json_out: Optional[Path] = typer.Option(None, "--json", readable=False, help="Write JSON report to this path."),
    markdown_out: Optional[Path] = typer.Option(None, "--markdown", readable=False, help="Write markdown report."),
    no_logs: bool = typer.Option(False, "--no-logs", help="Do not read dmesg/journalctl at all."),
    include_logs: bool = typer.Option(False, "--include-logs", help="Include raw dmesg/journalctl tails in saved reports (matched lines are always kept)."),
    use_sudo: bool = typer.Option(False, "--sudo", help="Allow sudo for firmware collection."),
    include_sensitive_data: bool = typer.Option(False, "--include-sensitive-data", help="Keep raw identifiers and credentials in outputs."),
    include_network_identifiers: bool = typer.Option(
        False, "--include-network-identifiers", help="Keep IP and MAC addresses in outputs; hardware identifiers stay redacted."
    ),
    save: bool = typer.Option(True, "--save/--no-save", help="Save scan under .spark-doctor/reports/."),
) -> None:
    """Run collectors, evaluate rules, print findings."""
    report = _build_report(
        sample_seconds=sample_seconds,
        read_logs=not no_logs,
        include_logs=include_logs,
        use_sudo=use_sudo,
        anonymize=not include_sensitive_data,
        include_network_identifiers=include_network_identifiers,
        python_executable=python_executable,
    )

    render_console(report, console=console)

    def save_default() -> None:
        saved = _save_default(report)
        console.print(redact_text(f"\nReport saved: {saved}"), markup=False, soft_wrap=True)

    outputs: list[Callable[[], None]] = []
    if save:
        outputs.append(save_default)
    if json_out is not None:
        outputs.append(lambda: _write_output(json_out, report.model_dump_json(indent=2)))
    if markdown_out is not None:
        outputs.append(lambda: _write_output(markdown_out, render_markdown(report)))

    exit_code = _exit_code_for(report)
    for write in outputs:
        # One failed output must not cost the user the others.
        try:
            write()
        except typer.Exit as failure:
            exit_code = failure.exit_code
    raise typer.Exit(code=exit_code)


@app.command()
def doctor(
    from_file: Path = typer.Option(..., "--from", readable=False, help="Load a scan JSON fixture and re-run rules."),
    include_sensitive_data: bool = typer.Option(False, "--include-sensitive-data", help="Keep raw identifiers and credentials in output."),
    include_network_identifiers: bool = typer.Option(False, "--include-network-identifiers", help="Keep IP and MAC addresses in output; hardware identifiers stay redacted."),
) -> None:
    """Re-run diagnosis rules against an existing scan JSON."""
    report = _load_report(from_file)
    report.findings = run_rules(report)
    if not include_sensitive_data:
        report = redact_report(report, include_network_identifiers=include_network_identifiers)
    render_console(report, console=console)
    raise typer.Exit(code=_exit_code_for(report))


@app.command()
def report(
    from_file: Path = typer.Option(..., "--from", readable=False, help="Path to scan JSON."),
    format: ReportFormat = typer.Option(ReportFormat.markdown, "--format", case_sensitive=False, help="Output format."),
    out: Optional[Path] = typer.Option(None, "--out", readable=False, help="Write to path instead of stdout."),
    include_sensitive_data: bool = typer.Option(False, "--include-sensitive-data", help="Keep raw identifiers and credentials in output."),
    include_network_identifiers: bool = typer.Option(False, "--include-network-identifiers", help="Keep IP and MAC addresses in output; hardware identifiers stay redacted."),
) -> None:
    """Render a report from a saved scan JSON."""
    rep = _load_report(from_file)
    if not rep.findings:
        rep.findings = run_rules(rep)
    if not include_sensitive_data:
        rep = redact_report(rep, include_network_identifiers=include_network_identifiers)
    text = _RENDERERS[format](rep)
    if out is not None:
        _write_output(out, text)
        console.print(redact_text(f"Wrote {out}"), markup=False, soft_wrap=True)
    else:
        typer.echo(text)


@app.command()
def anonymize(
    scan_file: Path = typer.Argument(..., readable=False, help="Path to scan JSON to anonymize."),
    out: Path = typer.Option(..., "--out", readable=False, help="Path to write redacted JSON."),
    include_network_identifiers: bool = typer.Option(False, "--include-network-identifiers", help="Keep IP and MAC addresses in output; hardware identifiers stay redacted."),
) -> None:
    """Produce a redacted copy of an existing scan JSON."""
    rep = _load_report(scan_file)
    redacted = redact_report(rep, include_network_identifiers=include_network_identifiers)
    _write_output(out, redacted.model_dump_json(indent=2))
    console.print(redact_text(f"Wrote redacted report: {out}"), markup=False, soft_wrap=True)


@app.command("self-test")
def self_test() -> None:
    """Run a minimal self-test that does not require GPU hardware."""
    report = ScanReport()
    report.findings = run_rules(report)
    if report.incomplete:
        render_console(redact_report(report), console=console)
        raise typer.Exit(code=3)
    console.print("[green]self-test ok[/]")
    console.print(f"rules registered: {len(ALL_RULES)}")


@recipe_app.command("check")
def recipe_check(
    recipe_file: Path = typer.Argument(..., help="Path to a YAML recipe file."),
    gpus: int = typer.Option(1, "--gpus", min=1, help="GPU count to validate against."),
    arch: Optional[str] = typer.Option(None, "--arch", help="Architecture (e.g. aarch64)."),
    mem_available_gb: Optional[float] = typer.Option(None, "--mem-available-gb", min=0),
) -> None:
    """Validate a recipe YAML for DGX Spark compatibility."""
    if mem_available_gb is not None and not isfinite(mem_available_gb):
        raise typer.BadParameter("must be a finite number", param_hint="--mem-available-gb")
    try:
        recipe = load_recipe(recipe_file)
        result = validate_recipe(
            recipe,
            detected_gpu_count=gpus,
            detected_arch=arch,
            mem_available_gb=mem_available_gb,
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        _input_error("recipe", error, 2)
    status_color = {"pass": "green", "warn": "yellow", "fail": "red"}[result.status]
    console.print(redact_text(f"\nRecipe Check: {recipe_file.name}\n"), markup=False)
    console.print(f"Status: [{status_color}]{result.status.upper()}[/]\n")
    for i, issue in enumerate(result.issues, start=1):
        console.print(redact_text(f"{i}. {issue.severity} {issue.title}  ({issue.id})"), style=SEVERITY_COLOR[issue.severity], markup=False)
        console.print(redact_text(f"   {issue.detail}"), markup=False)
        console.print(redact_text(f"   Suggested fix: {issue.suggested_fix}"), markup=False)
        console.print()
    exit_code = {"pass": 0, "warn": 1, "fail": 2}[result.status]
    raise typer.Exit(code=exit_code)


if __name__ == "__main__":
    app()
