import pytest

from spark_doctor.models import ScanReport

from .helpers import load, rule_findings


def _nic_findings(report: ScanReport) -> list:
    return rule_findings(report, "network.nic_link_below_1g")


def test_realtek_below_1g_flags_with_defect_note():
    findings = _nic_findings(load("nic_link_below_1g_realtek.json"))
    # Only the operstate=up interface is flagged, not the down one.
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == "warning"
    assert "enp1s0" in f.evidence[0]
    assert "autonegotiation defect" in f.source_note
    assert "r8169" in f.source_note


def test_generic_below_1g_flags_without_defect_note():
    findings = _nic_findings(load("nic_link_below_1g_generic.json"))
    # Only the 100 Mb/s interface is flagged; the 2500 Mb/s one is not.
    assert len(findings) == 1
    f = findings[0]
    assert "eth0" in f.evidence[0]
    assert "autonegotiation defect" not in f.source_note


@pytest.mark.parametrize("speed", [-1, 0, None, True, False, "100", float("nan"), float("inf")])
def test_unknown_or_invalid_speed_does_not_warn(speed) -> None:
    report = load("nic_link_below_1g_generic.json")
    report.network["interfaces"] = [{"name": "eth0", "operstate": "up", "speed_mbps": speed}]
    assert _nic_findings(report) == []


def test_network_advice_checks_supported_modes_before_changes() -> None:
    finding = _nic_findings(load("nic_link_below_1g_realtek.json"))[0]
    advice = " ".join(finding.recommended_actions)
    assert "ethtool <iface>" in advice
    assert "ethtool -s" not in advice
    assert "driver name alone" in finding.source_note
