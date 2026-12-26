from __future__ import annotations

from pathlib import Path

from spark_doctor.models import Finding, ScanReport
from spark_doctor.rules import run_rules

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> ScanReport:
    return ScanReport.model_validate_json((FIXTURES / name).read_text())


def rule_findings(report: ScanReport, prefix: str = "") -> list[Finding]:
    found = run_rules(report)
    # run_rules turns a crash into a rule.error finding, which "no finding" checks would miss.
    assert not [f for f in found if f.rule_id.startswith("rule.error.")], found
    return [f for f in found if f.rule_id.startswith(prefix)]
