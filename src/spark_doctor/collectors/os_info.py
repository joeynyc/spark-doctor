from __future__ import annotations

import platform
from typing import Any

from ..models import CollectorStatus
from ..shell import read_text, run


def collect_os() -> tuple[dict[str, Any], CollectorStatus]:
    status = CollectorStatus(name="os", ok=True)
    out: dict[str, Any] = {}

    try:
        out["os_release"] = platform.freedesktop_os_release()
    except (OSError, ValueError):
        status.errors.append("missing:/etc/os-release")

    uname = run(["uname", "-a"])
    if uname.ok:
        out["uname"] = uname.stdout.strip()
    else:
        status.errors.append(f"uname -a: {uname.error}")

    out["arch"] = platform.machine()

    uptime = read_text("/proc/uptime")
    if uptime:
        try:
            out["uptime_seconds"] = float(uptime.split()[0])
        except (ValueError, IndexError):
            status.errors.append("/proc/uptime: invalid value")
    else:
        status.errors.append("missing:/proc/uptime")

    loadavg = read_text("/proc/loadavg")
    if loadavg:
        parts = loadavg.split()
        try:
            out["loadavg"] = [float(parts[0]), float(parts[1]), float(parts[2])]
        except (ValueError, IndexError):
            status.errors.append("/proc/loadavg: invalid values")
    else:
        status.errors.append("missing:/proc/loadavg")

    pkg = run(
        ["dpkg-query", "-W", "-f=${Package} ${Version}\n",
         "*nvidia*", "*cuda*", "*dgx*", "docker*"],
        timeout=8,
    )
    if pkg.stdout:
        packages: dict[str, str] = {}
        for line in pkg.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[1]:
                packages[parts[0]] = parts[1]
        out["packages"] = packages
    # A non-Debian host has no dpkg; that is not a gap in the diagnosis. Neither is exit 1,
    # which only means that one of the patterns matched no package.
    if not pkg.ok and pkg.error != "command_not_found" and pkg.returncode != 1:
        status.errors.append(f"dpkg-query: {pkg.error}")

    status.ok = bool(out)
    return out, status
