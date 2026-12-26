from .helpers import load, rule_findings


def test_kv_cache_oom_detected_critical():
    kv = rule_findings(load("kv_cache_oom.json"), "backend.kv_cache_oom")
    assert kv
    assert kv[0].severity == "critical"
    assert any("enforce-eager" in a for a in kv[0].recommended_actions)


def test_kv_cache_oom_is_not_reported_as_host_memory_pressure():
    # The fixture has ample MemAvailable and zero PSI, so the host-memory rule must
    # stay silent — this failure is GPU KV/graph memory, a different diagnosis.
    assert rule_findings(load("kv_cache_oom.json"), "memory.uma_pressure") == []
