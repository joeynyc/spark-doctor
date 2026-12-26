from __future__ import annotations

import posixpath
import re
import shlex

from ..models import Finding, ScanReport
from .cuda_env import _is_gb10, _python_info
from .engine import Rule


def _vllm_version(report: ScanReport) -> str | None:
    py = _python_info(report)
    pkgs = py.get("packages")
    if isinstance(pkgs, dict):
        v = pkgs.get("vllm")
        if isinstance(v, str):
            return v
    return None


def _probed_bin_dir(report: ScanReport) -> str | None:
    exe = _python_info(report).get("executable")
    if not isinstance(exe, str) or not exe:
        exe = report.cuda_env.get("python_executable")
    # A bare name like "python3" names no directory, so nothing can be linked to it. Saved
    # reports turn /home/<user> into a placeholder, so a path need not stay absolute.
    if not isinstance(exe, str) or "/" not in exe:
        return None
    return posixpath.dirname(posixpath.normpath(exe))


def _argv0(args: str) -> str | None:
    try:
        parts = shlex.split(args)
    except ValueError:
        parts = args.split()
    return parts[0] if parts else None


def _eval_nemotron_v3_parser(report: ScanReport) -> list[Finding]:
    bin_dir = _probed_bin_dir(report)
    if bin_dir is None:
        return []

    # The vLLM version comes from the probed interpreter, so only a process launched
    # from that interpreter's bin directory is known to run that version.
    linked: list[tuple[int, str]] = []
    for p in report.processes:
        args = p.args
        if not re.search(r"--reasoning-parser[=\s]+nemotron_v3", args):
            continue
        argv0 = _argv0(args)
        if argv0 and "/" in argv0 and posixpath.dirname(posixpath.normpath(argv0)) == bin_dir:
            linked.append((p.pid, argv0))
    if not linked:
        return []

    version = _vllm_version(report)
    # Prefix-match on the release before any local/build suffix so that a wheel
    # like "0.22.1+cu128" still matches.
    base_version = version.split("+", 1)[0] if version else None
    if base_version != "0.22.1":
        # Heuristic is only known to apply to 0.22.1; skip otherwise.
        return []

    evidence = [f"vLLM version {version} detected in the inspected environment ({bin_dir})"]
    for pid, argv0 in linked[:3]:
        evidence.append(
            f"pid {pid}: {argv0} runs from the inspected environment with --reasoning-parser nemotron_v3"
        )

    return [
        Finding(
            rule_id="backend.nemotron_v3_discards_primed_reasoning",
            title="vLLM nemotron_v3 reasoning-parser silently discards primed reasoning",
            severity="warning",
            confidence="medium",
            evidence=evidence,
            explanation=(
                "vLLM 0.22.1's `--reasoning-parser nemotron_v3` discards reasoning that was "
                "primed in the prompt (an opening `<think>` in the template/prompt). If your "
                "chat template opens a reasoning block, that content is dropped from the "
                "parsed output. This is a heuristic: the template-priming half is not "
                "observable from the scan."
            ),
            recommended_actions=[
                "Verify whether your chat template primes an opening `<think>` tag.",
                "If it does, avoid nemotron_v3 on 0.22.1 or upgrade vLLM once fixed.",
            ],
            source_note="Observed on vLLM 0.22.1; heuristic (prompt-priming not directly observable).",
        )
    ]


def _eval_aarch64_wheel_gap(report: ScanReport) -> list[Finding]:
    arch = str(report.os.get("arch", "")).lower()
    if arch not in ("aarch64", "arm64") or not _is_gb10(report):
        return []

    py = _python_info(report)
    optional = py.get("optional_gpu_packages")
    if not isinstance(optional, dict):
        return []

    evidence: list[str] = []
    for name, entry in optional.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("import_ok") is False:
            err = str(entry.get("import_error", "")).strip()
            evidence.append(f"{name}: not importable ({err[:120]})")
        elif entry.get("import_ok") is True and entry.get("cuda_build") is False:
            evidence.append(
                f"{name}: imported but reports no CUDA build (CPU-only) "
                f"[{entry.get('version', '?')}]"
            )
    if not evidence:
        return []

    return [
        Finding(
            rule_id="cuda.aarch64_prebuilt_wheel_gap",
            title="GPU acceleration packages missing or CPU-only on aarch64 + GB10",
            severity="info",
            confidence="low",
            evidence=evidence,
            explanation=(
                "flash-attn has no prebuilt aarch64 wheel on PyPI, so it must be built from source. "
                "bitsandbytes has a wheel with GB10 (sm_121) support from version 0.49.0. This is "
                "informational: many local-inference workflows (vLLM, Ollama, llama.cpp) do not "
                "need these packages."
            ),
            recommended_actions=[
                "If a workload needs bitsandbytes, install version 0.49.0 or newer: "
                "pip install -U bitsandbytes",
                "If a workload needs flash-attn, build it from source against CUDA 13 / sm_121, "
                "or use an NGC container that bundles it.",
                "Otherwise ignore this; most serving setups need neither.",
            ],
            source_note="PyPI: flash-attn ships source only; bitsandbytes 0.49.0+ aarch64 wheels include CUDA 13 / sm_121.",
        )
    ]


# One registered rule per check: an exception in one raises a single
# rule.error.<id> without silently skipping the others.
rule_gb10_nemotron_v3_parser = Rule(
    id="gb10.nemotron_v3_parser",
    fn=_eval_nemotron_v3_parser,
)

rule_gb10_aarch64_wheel_gap = Rule(
    id="gb10.aarch64_wheel_gap",
    fn=_eval_aarch64_wheel_gap,
)
