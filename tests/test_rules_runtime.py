import pytest

from spark_doctor.models import ScanReport

from .helpers import load, rule_findings


def test_skipped_remote_daemon_does_not_claim_local_socket_failure():
    report = ScanReport(docker={
        "docker_installed": True, "daemon_reachable": False,
        "socket_accessible": False, "daemon_check_skipped": True,
    })
    assert rule_findings(report, "runtime.docker_unhealthy") == []


def test_nothing_present_triggers_warning():
    runtime = rule_findings(load("docker_no_runtime_no_hook_no_cdi.json"), "runtime.docker_unhealthy")
    assert runtime, "expected runtime.docker_unhealthy finding"
    assert runtime[0].severity == "warning"
    assert "NVIDIA runtime is not registered with Docker." in runtime[0].evidence
    assert runtime[0].fix_commands == [
        "sudo nvidia-ctk runtime configure --runtime=docker",
        "sudo systemctl restart docker",
    ]
    assert any("interrupt workloads" in action for action in runtime[0].recommended_actions)


@pytest.mark.parametrize(
    "overrides",
    [
        {"nvidia_ctk_installed": False},
        {"daemon_reachable": False, "socket_accessible": False},
        {"docker_installed": False, "daemon_reachable": False},
    ],
)
def test_missing_prerequisites_do_not_suggest_commands(overrides):
    report = load("docker_no_runtime_no_hook_no_cdi.json")
    report.docker.update(overrides)
    runtime = rule_findings(report, "runtime.docker_unhealthy")
    assert runtime
    assert runtime[0].fix_commands == []


@pytest.mark.parametrize(
    "gpu_path", ["nvidia_runtime_available", "nvidia_hook_installed", "cdi_specs_present"]
)
def test_working_gpu_path_does_not_suggest_registration(gpu_path):
    report = load("docker_no_runtime_no_hook_no_cdi.json")
    report.docker[gpu_path] = True
    assert rule_findings(report, "runtime.docker_unhealthy") == []


_READY = {"docker_installed": True, "daemon_reachable": True, "nvidia_ctk_installed": True}


def test_unread_runtimes_are_not_reported_as_unregistered():
    assert not rule_findings(ScanReport(docker={**_READY, "nvidia_runtime_available": None}), "runtime.")


def test_stopped_daemon_is_not_reported_as_a_permission_problem():
    docker = {**_READY, "daemon_reachable": False, "socket_accessible": False}
    evidence = rule_findings(ScanReport(docker=docker), "runtime.")[0].evidence
    assert evidence == ["Docker daemon is not reachable (socket or permissions)."]


@pytest.mark.parametrize(("path", "warns"), [
    ("nvidia_hook_installed", False), ("cdi_specs_present", False), ("nvidia_runtime_available", True),
])
def test_missing_toolkit_binaries_matter_only_without_a_working_gpu_path(path, warns):
    docker = {**_READY, "nvidia_ctk_installed": False, "nvidia_runtime_available": False, path: True}
    assert bool(rule_findings(ScanReport(docker=docker), "runtime.")) is warns
