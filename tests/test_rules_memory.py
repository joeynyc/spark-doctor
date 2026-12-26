import pytest

from spark_doctor.models import MemorySnapshot, ScanReport

from .helpers import load, rule_findings


def test_memory_pressure_critical():
    mem = rule_findings(load("memory_pressure.json"), "memory.uma_pressure")
    assert mem
    assert mem[0].severity == "critical"


def _psi_report(some: float, full: float) -> ScanReport:
    # 100 GB of 128 GB free: only PSI can trigger the rule.
    return ScanReport(
        memory=MemorySnapshot(
            mem_total_kb=128 * 1024 * 1024,
            mem_available_kb=100 * 1024 * 1024,
            swap_total_kb=0,
            swap_free_kb=0,
            psi_memory={"some": {"avg10": some}, "full": {"avg10": full}},
        )
    )


@pytest.mark.parametrize(
    ("some", "full", "severity"),
    [
        (0.6, 0.3, None),
        (9.9, 0.99, None),
        (12.0, 0.0, "warning"),
        (2.0, 1.5, "warning"),
        (8.0, 6.0, "critical"),
    ],
)
def test_psi_thresholds_treat_avg10_as_percent(some: float, full: float, severity: str | None) -> None:
    findings = rule_findings(_psi_report(some, full), "memory.uma_pressure")
    assert (findings[0].severity if findings else None) == severity


def test_psi_some_scope_reported_when_it_triggers() -> None:
    finding = rule_findings(_psi_report(12.0, 0.0), "memory.uma_pressure")[0]
    assert any("some" in line and "12.0%" in line for line in finding.evidence)
