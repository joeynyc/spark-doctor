from io import StringIO
from typing import Callable

import pytest
from rich.console import Console

from spark_doctor.models import CollectorStatus, Finding, MetricSample, ScanReport
from spark_doctor.reports import render_console, render_forum, render_github, render_markdown
from spark_doctor.rules import run_rules

from .helpers import load


@pytest.mark.parametrize("render", [render_markdown, render_forum, render_github])
def test_incomplete_reports_never_claim_clean(render):
    report = ScanReport(collector_statuses=[CollectorStatus(name="gpu", ok=False, errors=["timeout"])])
    text = render(report)
    assert "Incomplete" in text
    assert "No issues detected" not in text
    assert "no issues detected" not in text


def test_forum_does_not_claim_raw_report_is_redacted():
    text = render_forum(ScanReport(anonymized=False))
    assert "Personal identifiers have been redacted" not in text
    assert "not been redacted" in text


def test_markdown_shows_diagnosed_python():
    report = ScanReport(cuda_env={"python": {"executable": "/opt/workload/python", "torch_import_ok": False}})
    assert "/opt/workload/python" in render_markdown(report)
    assert "Selected Python environment" in render_markdown(report)


def _load(name: str) -> ScanReport:
    r = load(name)
    r.findings = run_rules(r)
    return r


def test_markdown_contains_finding_title():
    r = _load("power_limited_14w.json")
    md = render_markdown(r)
    assert "Spark Doctor Report" in md
    assert "Possible GPU low-power state" in md
    assert "Next steps" in md


@pytest.mark.parametrize("render", [render_markdown, render_forum, render_github])
def test_reports_explain_cpu_only_torch_scope(render: Callable[[ScanReport], str]) -> None:
    text = render(_load("cuda_torch_cpu_only.json"))
    assert "Selected Python has a CPU-only PyTorch build" in text
    assert "cuda.torch_cpu_only" in text
    assert "selected Python environment" in text
    assert "separate GPU container" in text
    assert "--python /path/to/workload/python" in text


def test_forum_contains_title_and_tldr():
    r = _load("power_limited_14w.json")
    txt = render_forum(r)
    assert "Title suggestion" in txt
    assert "TL;DR" in txt
    assert "CRITICAL" in txt


def test_github_has_env_section():
    r = _load("power_limited_14w.json")
    txt = render_github(r)
    assert "Environment" in txt
    assert "Steps to reproduce" in txt


@pytest.mark.parametrize("render", [render_markdown, render_forum, render_github])
def test_reports_include_suggested_commands(render):
    report = _load("docker_no_runtime_no_hook_no_cdi.json")
    text = render(report)
    assert "Suggested commands (review before running):" in text
    assert (
        "```bash\nsudo nvidia-ctk runtime configure --runtime=docker\n"
        "sudo systemctl restart docker\n```"
    ) in text


def test_console_includes_suggested_commands_literally():
    report = _load("docker_no_runtime_no_hook_no_cdi.json")
    report.findings[0].fix_commands.append("printf '[bold]literal[/bold]'")
    output = StringIO()
    render_console(report, Console(file=output, width=120, color_system=None))
    text = output.getvalue()
    assert "Suggested commands (review before running):" in text
    assert "sudo nvidia-ctk runtime configure --runtime=docker" in text
    assert "sudo systemctl restart docker" in text
    assert "printf '[bold]literal[/bold]'" in text


def test_console_renders_all_dynamic_text_literally():
    literal = "[/bogus]"
    report = ScanReport(
        gpu={"peak": {"gpu_power_draw_watts": 20}, "sampler": literal},
        collector_statuses=[CollectorStatus(name=literal, ok=False, errors=[literal])],
        findings=[Finding(
            rule_id=literal, title=literal, severity="warning", evidence=[literal],
            explanation=literal, recommended_actions=[literal], escalation_actions=[literal],
        )],
    )
    output = StringIO()
    render_console(report, Console(file=output, width=160, color_system=None))
    assert output.getvalue().count(literal) == 9


def test_existing_findings_need_no_fix_commands():
    report = _load("power_limited_14w.json")
    assert all(f.fix_commands == [] for f in report.findings)
    assert "Suggested commands" not in render_markdown(report)


def test_fix_commands_round_trip_and_redaction():
    from spark_doctor.privacy import redact_report

    report = _load("docker_no_runtime_no_hook_no_cdi.json")
    command = "tool --token hf_abcdefghijklmnopqrstuvwxyz123456"
    report.findings[0].fix_commands = [command]
    loaded = ScanReport.model_validate_json(report.model_dump_json())
    assert loaded.findings[0].fix_commands == [command]
    redacted = redact_report(loaded)
    assert "hf_abcdefghijklmnopqrstuvwxyz123456" not in redacted.model_dump_json()
    assert "<redacted:" in redacted.findings[0].fix_commands[0]


def test_markdown_evidence_keeps_angle_brackets_and_stays_one_bullet() -> None:
    finding = Finding(rule_id="x", title="x", severity="info", evidence=["ImportError: \n\n# name=<unknown>"])
    assert "- ImportError: # name=\\<unknown>\n" in render_markdown(ScanReport(findings=[finding]))


def test_terminal_escape_codes_in_a_scan_are_dropped() -> None:
    finding = Finding(rule_id="x", title="a\x1b[31mb", severity="warning", evidence=["c\x9b2Jd"], recommended_actions=["e\x07f"])
    report = ScanReport(findings=[finding], os={"os_release": {"PRETTY_NAME": "g\x1b]0;h"}})
    out = StringIO()
    render_console(report, Console(file=out))
    for text in (out.getvalue(), render_markdown(report), render_forum(report), render_github(report)):
        assert "a[31mb" in text
        assert not {"\x1b", "\x9b", "\x07"} & set(text)


def test_missing_gpu_readings_are_not_printed_as_none() -> None:
    report = ScanReport(gpu={"peak": {"gpu_utilization_percent": 50}}, gpu_samples=[MetricSample(gpu_utilization_percent=50)])
    out = StringIO()
    render_console(report, Console(file=out, width=200))
    assert "power=n/a W" in out.getvalue()
    assert "power=n/a W" in render_markdown(report)
