from __future__ import annotations

import re
from collections.abc import Iterable

from .models import Finding, LogEvidence, LogSignal as Signal, LogSource as Source, ScanReport

OOM_KILL = re.compile(
    # The name itself can hold parentheses, as in `((sd-pam))`.
    r"(?P<cgroup>Memory cgroup )?[Oo]ut of memory: Killed process (?P<pid>\d+) \((?P<name>.*?)\)(?=[\s,]|$)"
)
XID = re.compile(r"NVRM: Xid \([^)]*\): (?P<code>\d+)(?P<rest>[^\n]*)")
THERMAL_KEYWORDS = ("thermal shutdown", "over temperature", "overheat", "thermal event", "critical temperature")
# vLLM raises this when nothing is left for the KV cache after weights, activations and
# CUDA graphs. It is an application message, so it can only come from the general journal.
KV_CACHE_OOM = re.compile(r"no available memory for (?:the )?cache blocks", re.IGNORECASE)
_VLLM = re.compile(r"vllm", re.IGNORECASE)

# journalctl prints month names in the user's locale.
_SYSLOG_KERNEL = re.compile(r"^\S+ [ \d]?\d \d{2}:\d{2}:\d{2} \S+ kernel: ")
_DMESG_PREFIX = re.compile(r"^\[[^\]]*\]\s*")

# A flapping fault can log thousands of identical-shape lines; the rules only quote a few.
MAX_LINES_PER_KIND = 100
_MAX_LINE_CHARS = 1024

CARRIED_OVER_NOTE = (
    "Carried over from the original scan: its raw logs were not saved, so this was not re-checked."
)


def _kernel_signals(line: str) -> list[Signal]:
    signals: list[Signal] = []
    if OOM_KILL.search(line):
        signals.append("oom_kill")
    if XID.search(line):
        signals.append("xid")
    low = line.lower()
    if any(kw in low for kw in THERMAL_KEYWORDS):
        signals.append("thermal")
    return signals


def _journal_signals(line: str) -> list[Signal]:
    return ["kv_cache_oom"] if KV_CACHE_OOM.search(line) and _VLLM.search(line) else []


def _signals(line: str, source: Source) -> list[Signal]:
    return _kernel_signals(line) if source == "kernel" else _journal_signals(line)


def _kind(line: str, signal: Signal) -> str:
    """The Xid code, or whether an OOM kill was a container limit. Each kind is capped on its
    own, so a flood of harmless events cannot crowd out a later fatal one."""
    if signal == "xid":
        return XID.search(line)["code"]
    if signal == "oom_kill":
        return OOM_KILL.search(line)["cgroup"] or ""
    return ""


def _kernel_message(line: str) -> str:
    """Strip the dmesg or journal prefix so one event read from both sources dedups."""
    syslog = _SYSLOG_KERNEL.match(line)
    if syslog:
        return line[syslog.end():]
    return _DMESG_PREFIX.sub("", line, count=1)


def _extract(lines: Iterable[tuple[Source, str]]) -> list[LogEvidence]:
    out: list[LogEvidence] = []
    seen: set[tuple[Signal, str]] = set()
    counts: dict[tuple[Signal, str], int] = {}
    for source, raw in lines:
        line = raw.strip()[:_MAX_LINE_CHARS]
        key_text = _kernel_message(line) if source == "kernel" else line
        for signal in _signals(line, source):
            key = (signal, key_text)
            kind = (signal, _kind(line, signal))
            if key in seen or counts.get(kind, 0) >= MAX_LINES_PER_KIND:
                continue
            seen.add(key)
            counts[kind] = counts.get(kind, 0) + 1
            out.append(LogEvidence(source=source, signal=signal, line=line))
    return out


def kernel_evidence(texts: Iterable[str]) -> list[LogEvidence]:
    """Evidence from kernel-provenance text only: `dmesg` or `journalctl -k` output."""
    return _extract(("kernel", line) for text in texts for line in text.splitlines())


def journal_evidence(text: str) -> list[LogEvidence]:
    """Evidence from the general journal. Any process can write there, so only the
    application-level kv-cache signature is accepted from it."""
    return _extract(("journal", line) for line in text.splitlines())


def _legacy_evidence(logs: dict[str, str]) -> list[LogEvidence]:
    lines: list[tuple[Source, str]] = [("kernel", line) for line in logs.get("dmesg_tail", "").splitlines()]
    for line in logs.get("journal_tail", "").splitlines():
        lines.append(("kernel" if _SYSLOG_KERNEL.match(line.strip()) else "journal", line))
    return _extract(lines)


def lines_for(report: ScanReport, signal: Signal) -> list[LogEvidence]:
    """Evidence for one signal, re-checked against its source so a hand-edited or
    mislabelled entry (e.g. an Xid tagged as journal) cannot produce a finding."""
    evidence = _legacy_evidence(report.logs) if report.log_evidence is None else report.log_evidence
    return [
        e for e in evidence
        if e.signal == signal and signal in _signals(e.line, e.source)
    ]


def carried_over(report: ScanReport, rule_id: str) -> list[Finding]:
    """Stored findings for a log rule from a scan saved before evidence was persisted
    and without raw logs: re-running the rule would otherwise silently drop them."""
    if report.log_evidence is not None or any(report.logs.values()):
        return []
    return [
        f.model_copy(update={"evidence": [*f.evidence, CARRIED_OVER_NOTE]})
        for f in report.findings if f.rule_id == rule_id
    ]
