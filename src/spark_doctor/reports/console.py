from __future__ import annotations

import re

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from ..models import ScanReport

SEVERITY_COLOR = {"info": "cyan", "warning": "yellow", "critical": "red"}
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """Drop control characters: an imported scan could otherwise send escape codes to the terminal."""
    return _CONTROL_CHARS.sub("", text)


def reading(value: float | None) -> str:
    return "n/a" if value is None else str(value)


def overall_status(report: ScanReport) -> str:
    sev = {f.severity for f in report.findings}
    if "critical" in sev:
        return "Critical (Incomplete)" if report.incomplete else "Critical"
    if "warning" in sev:
        return "Warning (Incomplete)" if report.incomplete else "Warning"
    if report.incomplete:
        return "Incomplete"
    if "info" in sev:
        return "Info"
    return "OK"


def render_console(report: ScanReport, console: Console) -> None:
    status = overall_status(report)
    color = {"OK": "green", "Info": "cyan", "Warning": "yellow", "Critical": "red", "Incomplete": "yellow"}[status.split()[0]]
    console.print()
    console.print(Panel.fit(Text(f"Spark Doctor Scan — Overall: {status}", style=color)))
    if report.incomplete:
        console.print("Some checks could not finish. See collector notes and rule errors; system health is not fully assessed.")

    python_info = report.cuda_env.get("python")
    interpreter = (python_info.get("executable") if isinstance(python_info, dict) else None) or report.cuda_env.get("python_executable")
    if interpreter:
        console.print(Text(printable(f"Selected Python environment: {interpreter}")))
        if not isinstance(python_info, dict):
            console.print("The Python probe did not complete; this environment was not assessed.")
        elif python_info.get("torch_import_ok") is False:
            console.print("PyTorch could not be imported in this environment; its CUDA compatibility was not assessed.")

    peak = report.gpu.get("peak")
    if peak:
        util = reading(peak.get("gpu_utilization_percent"))
        pwr = reading(peak.get("gpu_power_draw_watts"))
        clk = reading(peak.get("gpu_clock_mhz"))
        tmp = reading(peak.get("gpu_temperature_c"))
        console.print(Text(
            printable(
                f"GPU peak during scan: util={util}%, power={pwr} W, "
                f"clock={clk} MHz, temp={tmp} C  "
                f"(samples={len(report.gpu_samples)}, sampler={report.gpu.get('sampler')})"
            ),
            style="dim",
        ))

    if not report.findings:
        if report.incomplete:
            console.print("No findings from the checks that completed.")
        else:
            console.print("[green]No issues detected.[/]")
    else:
        console.print("\n[bold]Findings:[/]")
        for i, f in enumerate(report.findings, start=1):
            heading = Text(printable(f"\n{i}. {f.title}"), style="bold")
            heading.append(f"  [{f.severity}]", style=SEVERITY_COLOR[f.severity])
            heading.append(printable(f"  ({f.rule_id})"), style="not bold")
            console.print(heading)
            if f.evidence:
                console.print("   Evidence:")
                for e in f.evidence:
                    console.print(Text(printable(f"     - {e}")))
            if f.explanation:
                console.print(Text(printable(f"   {f.explanation}")))
            if f.recommended_actions:
                console.print("   Next steps:")
                for a in f.recommended_actions:
                    console.print(Text(printable(f"     - {a}")))
            if f.fix_commands:
                console.print("   Suggested commands (review before running):")
                for cmd in f.fix_commands:
                    console.print(Text(printable(f"     {cmd}"), style="bold cyan"))
            if f.escalation_actions:
                console.print("   Escalation:")
                for a in f.escalation_actions:
                    console.print(Text(printable(f"     - {a}")))

    errs = [s for s in report.collector_statuses if not s.ok or s.errors]
    if errs:
        console.print("\n[dim]Collector notes:[/]")
        for s in errs:
            console.print(Text(printable(f"  - {s.name}: ok={s.ok}; {', '.join(s.errors)}"), style="dim"))
