from __future__ import annotations

from ..models import Finding, ScanReport
from .engine import Rule


def _evaluate(report: ScanReport) -> list[Finding]:
    d = report.docker
    if not d or d.get("daemon_check_skipped"):
        return []

    problems: list[str] = []
    fix_commands: list[str] = []
    if not d.get("docker_installed"):
        problems.append("Docker is not installed or not on PATH.")
    if d.get("docker_installed") and not d.get("daemon_reachable"):
        problems.append("Docker daemon is not reachable (socket or permissions).")
    if d.get("docker_installed") and d.get("daemon_reachable") is False and d.get("socket_accessible") is False:
        problems.append("Current user cannot access the Docker socket.")
    if not (d.get("nvidia_container_runtime_installed") or d.get("nvidia_ctk_installed")):
        problems.append("nvidia-container-runtime / nvidia-ctk not found.")
    if (
        d.get("daemon_reachable")
        and not d.get("nvidia_runtime_available")
        and not d.get("nvidia_hook_installed")
        and not d.get("cdi_specs_present")
    ):
        problems.append("NVIDIA runtime is not registered with Docker.")
        if d.get("nvidia_ctk_installed"):
            fix_commands.extend(
                [
                    "sudo nvidia-ctk runtime configure --runtime=docker",
                    "sudo systemctl restart docker",
                ]
            )

    if not problems:
        return []

    return [
        Finding(
            rule_id="runtime.docker_unhealthy",
            title="Docker or NVIDIA container runtime not ready",
            severity="warning",
            confidence="high",
            evidence=problems,
            explanation=(
                "One or more Docker or NVIDIA container runtime pieces are missing or "
                "misconfigured. Recipes that depend on GPU containers will not run until "
                "this is fixed."
            ),
            recommended_actions=[
                "Install Docker if missing and start the daemon.",
                "Add your user to the `docker` group and re-login if socket access is denied.",
                "Install `nvidia-container-toolkit` and register the NVIDIA runtime.",
                "Schedule any Docker restart around running containers; it may interrupt workloads.",
                "Re-run `spark-doctor scan` once the runtime is installed.",
            ],
            fix_commands=fix_commands,
            source_note="Standard NVIDIA container runtime setup.",
        )
    ]


rule_runtime_docker_unhealthy = Rule(
    id="runtime.docker_unhealthy",
    fn=_evaluate,
)
