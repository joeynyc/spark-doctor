from __future__ import annotations

import math

from ..models import CollectorStatus, MemorySnapshot
from ..shell import read_text


def _parse_meminfo(text: str) -> dict[str, int]:
    data: dict[str, int] = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        parts = v.split()
        if not parts:
            continue
        try:
            value = int(parts[0])
            if value >= 0:
                data[k.strip()] = value
        except ValueError:
            continue
    return data


def _parse_psi(text: str, errors: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        scope = parts[0]
        values: dict[str, float] = {}
        for p in parts[1:]:
            if "=" in p:
                k, _, v = p.partition("=")
                try:
                    value = float(v)
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("invalid pressure value")
                    values[k] = value
                except ValueError:
                    errors.append(f"PSI {scope}.{k}: invalid value")
        if values:
            out[scope] = values
    return out


def _read_psi(path: str, errors: list[str]) -> dict[str, dict[str, float]]:
    psi = _parse_psi(read_text(path) or "", errors)
    if any("avg10" not in psi.get(scope, {}) for scope in ("some", "full")):
        errors.append(f"missing or invalid:{path}")
    return psi


def collect_memory() -> tuple[MemorySnapshot, CollectorStatus]:
    status = CollectorStatus(name="memory", ok=True)
    snap = MemorySnapshot()

    mi = read_text("/proc/meminfo")
    if mi:
        d = _parse_meminfo(mi)
        snap.mem_total_kb = d.get("MemTotal")
        snap.mem_available_kb = d.get("MemAvailable")
        snap.swap_total_kb = d.get("SwapTotal")
        snap.swap_free_kb = d.get("SwapFree")
        for field in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            if field not in d:
                status.errors.append(f"/proc/meminfo: missing or invalid {field}")
    else:
        status.errors.append("missing:/proc/meminfo")

    snap.psi_memory = _read_psi("/proc/pressure/memory", status.errors)
    snap.psi_io = _read_psi("/proc/pressure/io", status.errors)

    status.ok = snap.mem_total_kb is not None
    return snap, status
