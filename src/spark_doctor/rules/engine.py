from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..models import Finding, ScanReport

RuleFn = Callable[[ScanReport], list[Finding]]

_SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


@dataclass(frozen=True)
class Rule:
    id: str
    fn: RuleFn


def run_rules(report: ScanReport, rules: list[Rule] | None = None) -> list[Finding]:
    rules = rules if rules is not None else ALL_RULES
    findings: list[Finding] = []
    for r in rules:
        try:
            findings.extend(r.fn(report))
        except Exception as e:  # noqa: BLE001
            findings.append(
                Finding(
                    rule_id=f"rule.error.{r.id}",
                    title=f"Rule {r.id} errored",
                    severity="info",
                    confidence="low",
                    evidence=[f"{type(e).__name__}: {e}"],
                    explanation="Rule raised an exception during evaluation.",
                )
            )
    return sorted(findings, key=lambda f: _SEVERITY_ORDER[f.severity])


def _lazy_rules() -> list[Rule]:
    from .power import rule_power_low_draw_under_load
    from .thermal import rule_thermal_shutdown_risk
    from .memory import rule_memory_uma_pressure
    from .runtime import rule_runtime_docker_unhealthy
    from .backend import rule_backend_multiple_heavy_models
    from .cuda_env import rule_cuda_env_mismatch, rule_torch_cpu_only
    from .kv_cache import rule_backend_kv_cache_oom
    from .kernel import rule_gpu_xid_error, rule_memory_oom_killer
    from .network import rule_network_nic_link_below_1g
    from .gb10_local_inference import (
        rule_gb10_aarch64_wheel_gap,
        rule_gb10_nemotron_v3_parser,
    )

    return [
        rule_power_low_draw_under_load,
        rule_thermal_shutdown_risk,
        rule_memory_uma_pressure,
        rule_runtime_docker_unhealthy,
        rule_backend_multiple_heavy_models,
        rule_cuda_env_mismatch,
        rule_torch_cpu_only,
        rule_backend_kv_cache_oom,
        rule_memory_oom_killer,
        rule_gpu_xid_error,
        rule_network_nic_link_below_1g,
        rule_gb10_nemotron_v3_parser,
        rule_gb10_aarch64_wheel_gap,
    ]


ALL_RULES: list[Rule] = _lazy_rules()
