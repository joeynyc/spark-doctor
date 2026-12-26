import pytest

from spark_doctor.models import ScanReport

from .helpers import load, rule_findings


def _ids(report: ScanReport) -> dict:
    return {f.rule_id: f for f in rule_findings(report)}


# --- nemotron_v3 reasoning-parser --------------------------------------------

@pytest.mark.parametrize(("version", "flagged"), [("0.22.1", True), ("0.22.1+cu128", True), ("0.23.0", False)])
def test_nemotron_v3_flags_only_vllm_0221_builds(version: str, flagged: bool) -> None:
    report = load("nemotron_v3_0221.json")
    report.cuda_env["python"]["packages"]["vllm"] = version
    finding = _ids(report).get("backend.nemotron_v3_discards_primed_reasoning")
    assert (finding.severity if finding else None) == ("warning" if flagged else None)


@pytest.mark.parametrize(
    "args",
    [
        "/other/venv/bin/vllm serve nvidia/model --reasoning-parser nemotron_v3",
        "vllm serve nvidia/model --reasoning-parser nemotron_v3",
    ],
)
def test_nemotron_v3_process_outside_inspected_env_no_finding(args: str) -> None:
    report = load("nemotron_v3_0221.json")
    report.processes[0].args = args
    f = _ids(report)
    assert "backend.nemotron_v3_discards_primed_reasoning" not in f


def test_nemotron_v3_links_via_selected_python_executable() -> None:
    report = load("nemotron_v3_0221.json")
    del report.cuda_env["python"]["executable"]
    report.cuda_env["python_executable"] = "/opt/venv/bin/python3"
    report.processes[0].args = (
        "/opt/venv/bin/python3 -m vllm.entrypoints.openai.api_server --reasoning-parser nemotron_v3"
    )
    f = _ids(report)
    assert "backend.nemotron_v3_discards_primed_reasoning" in f


# --- aarch64 + GB10 prebuilt-wheel gap ---------------------------------------

def test_aarch64_wheel_missing_flags():
    f = _ids(load("aarch64_wheel_gap_missing.json"))
    assert "cuda.aarch64_prebuilt_wheel_gap" in f
    finding = f["cuda.aarch64_prebuilt_wheel_gap"]
    assert finding.severity == "info"
    assert any("flash_attn" in e for e in finding.evidence)


def test_aarch64_wheel_cpu_only_flags():
    f = _ids(load("aarch64_wheel_gap_cpu_only.json"))
    assert "cuda.aarch64_prebuilt_wheel_gap" in f
    finding = f["cuda.aarch64_prebuilt_wheel_gap"]
    assert any("CPU-only" in e for e in finding.evidence)


def test_aarch64_wheel_gap_non_gb10_silent():
    # Same optional-package signals but not a GB10 GPU → no finding.
    report = load("aarch64_wheel_gap_missing.json")
    report.gpu = {"available": True, "gpu_count": 1, "name": "NVIDIA RTX 4090"}
    assert "cuda.aarch64_prebuilt_wheel_gap" not in _ids(report)


# --- split preserves isolation ------------------------------------------------

def test_split_into_separate_rules():
    from spark_doctor.rules.engine import ALL_RULES

    ids = {r.id for r in ALL_RULES}
    assert {"gb10.nemotron_v3_parser", "gb10.aarch64_wheel_gap"} <= ids
