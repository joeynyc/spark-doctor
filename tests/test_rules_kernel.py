import pytest

from spark_doctor.log_evidence import kernel_evidence
from spark_doctor.models import ScanReport
from spark_doctor.rules.kernel import rule_gpu_xid_error, rule_memory_oom_killer

from .helpers import load


def _logs(text: str) -> ScanReport:
    return ScanReport(log_evidence=kernel_evidence([text]))


def test_host_oom_kill_is_critical_and_deduplicated_across_sources() -> None:
    finding = rule_memory_oom_killer.fn(load("kernel_oom_and_xid.json"))[0]
    assert finding.severity == "critical"
    assert finding.evidence == ["Kernel OOM killer killed python3 (pid 4242)"]


def test_cgroup_oom_kill_is_a_container_limit_warning() -> None:
    report = _logs("kernel: Memory cgroup out of memory: Killed process 77 (vllm) total-vm:1kB")
    finding = rule_memory_oom_killer.fn(report)[0]
    assert finding.severity == "warning"
    assert "limit" in finding.explanation


def test_hardware_xid_is_critical_with_reboot_advice() -> None:
    finding = rule_gpu_xid_error.fn(load("kernel_oom_and_xid.json"))[0]
    assert finding.severity == "critical"
    assert len(finding.evidence) == 1
    assert finding.evidence[0].startswith("Xid 79")
    assert any("reboot" in a.lower() for a in finding.recommended_actions)


def test_application_xid_is_warning_without_reboot_advice() -> None:
    report = _logs("kernel: NVRM: Xid (PCI:000f:01:00): 13, pid=4242, name=python3, Graphics Exception")
    finding = rule_gpu_xid_error.fn(report)[0]
    assert finding.severity == "warning"
    assert not any("reboot" in a.lower() for a in finding.recommended_actions)
    assert not finding.escalation_actions


@pytest.mark.parametrize("message,severity", [
    ("154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)", "critical"),
    ("154, GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)", "critical"),
    ("154, GPU recovery action changed from 0x1 (GPU Reset Required) to 0x0 (None)", "warning"),
    ("140, pid=1, unrecovered ECC error", "critical"),
    ("31, pid=1, MMU fault", "warning"),
])
def test_xid_severity_follows_the_recovery_nvidia_asks_for(message: str, severity: str) -> None:
    finding = rule_gpu_xid_error.fn(_logs(f"kernel: NVRM: Xid (PCI:000f:01:00): {message}"))[0]
    assert finding.severity == severity
    assert any("reboot" in a.lower() for a in finding.recommended_actions) is (severity == "critical")


def test_contained_memory_errors_warn_without_telling_the_user_to_reboot_now() -> None:
    for code in (92, 94):
        finding = rule_gpu_xid_error.fn(_logs(f"kernel: NVRM: Xid (PCI:000f:01:00): {code}, pid=1, x"))[0]
        assert finding.severity == "warning"
        assert "application error" not in finding.explanation
        assert "Save your work and reboot the Spark." not in finding.recommended_actions
        assert "NVIDIA support" in finding.escalation_actions[0]


def test_killed_process_name_may_contain_parentheses() -> None:
    finding = rule_memory_oom_killer.fn(_logs("kernel: Out of memory: Killed process 12 ((sd-pam)) total-vm:1kB"))[0]
    assert finding.evidence == ["Kernel OOM killer killed (sd-pam) (pid 12)"]
