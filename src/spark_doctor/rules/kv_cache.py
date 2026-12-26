from __future__ import annotations

from .. import log_evidence
from ..models import Finding, ScanReport
from .engine import Rule


def _evaluate(report: ScanReport) -> list[Finding]:
    hits = [f"System journal: {e.line[:200]}" for e in log_evidence.lines_for(report, "kv_cache_oom")]
    if not hits:
        return log_evidence.carried_over(report, "backend.kv_cache_oom")

    return [
        Finding(
            rule_id="backend.kv_cache_oom",
            title="vLLM had no memory left for a KV cache",
            severity="critical",
            confidence="high",
            evidence=hits[:5],
            explanation=(
                "vLLM reported 'No available memory for the cache blocks'. The model weights, "
                "activation memory and, from vLLM 0.20 on, CUDA graphs used the whole memory "
                "budget that vLLM was given, so the engine cannot serve any request. This log line "
                "does not say which of them was too large. Some models capture surprisingly large "
                "graphs (e.g. a multi-resolution vision model can reserve 10+ GB for a ~3B model). "
                "Unlike host memory pressure, lowering gpu_memory_utilization makes this worse."
            ),
            recommended_actions=[
                "Read the vLLM startup log lines about model weights, 'Available KV cache memory' and "
                "'Estimated CUDA graph memory' to see what used the budget.",
                "If the graphs are large, add --enforce-eager, which turns off CUDA-graph capture "
                "(typical cost ~10% slower decode), or lower --max-num-seqs to capture smaller graphs.",
                "If the weights are large, use a smaller or more quantized model.",
                "Or raise --gpu-memory-utilization to give this model a larger slice of the 128 GB "
                "unified pool, if other resident models leave room.",
            ],
            source_note="vLLM 'No available memory for the cache blocks' reported on GB10.",
        )
    ]


rule_backend_kv_cache_oom = Rule(
    id="backend.kv_cache_oom",
    fn=_evaluate,
)
