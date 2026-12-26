from __future__ import annotations

import glob
import os
from typing import Any

from ..models import CollectorStatus
from ..shell import read_text, run


def collect_network() -> tuple[dict[str, Any], CollectorStatus]:
    status = CollectorStatus(name="network", ok=True)
    interfaces: list[dict[str, Any]] = []
    paths = sorted(glob.glob("/sys/class/net/*"))
    if not paths:
        status.errors.append("/sys/class/net: no network interfaces listed")
    for path in paths:
        name = os.path.basename(path)
        # bonding_masters is the bonding driver's control file, not an interface.
        if name in ("lo", "bonding_masters"):
            continue
        entry: dict[str, Any] = {"name": name}
        speed = (read_text(os.path.join(path, "speed")) or "").strip()
        if speed and speed != "-1":
            try:
                entry["speed_mbps"] = int(speed)
            except ValueError:
                status.errors.append(f"{name}: invalid link speed")
        operstate = read_text(os.path.join(path, "operstate"))
        if operstate:
            entry["operstate"] = operstate.strip()
        else:
            status.errors.append(f"{name}: cannot read operstate")
        driver_link = os.path.join(path, "device", "driver")
        try:
            driver = os.path.basename(os.readlink(driver_link))
            entry["driver"] = driver
            if "mlx" in driver.lower():
                entry["connectx_like"] = True
        except OSError:
            pass
        # Wireless drivers need not implement the wired ethtool speed attribute.
        if (
            entry.get("operstate") == "up" and entry.get("driver")
            and "speed_mbps" not in entry
            and not os.path.isdir(os.path.join(path, "wireless"))
        ):
            status.errors.append(f"{name}: link speed unavailable for active physical interface")
        interfaces.append(entry)
    out: dict[str, Any] = {"interfaces": interfaces}

    rdma = run(["rdma", "link"], timeout=5)
    if rdma.ok:
        out["rdma_link"] = rdma.stdout
    elif rdma.error != "command_not_found" or any(i.get("connectx_like") for i in interfaces):
        status.errors.append(rdma.failure("rdma link"))
    ib = run(["ibstat"], timeout=5)
    if ib.ok:
        out["ibstat"] = ib.stdout
    # ibstat (infiniband-diags) is not installed on DGX OS by default, and `rdma link` already
    # reports ConnectX port state, so a missing ibstat only matters when rdma failed too.
    elif ib.error != "command_not_found" or (
        not rdma.ok and any(i.get("connectx_like") for i in interfaces)
    ):
        status.errors.append(ib.failure("ibstat"))

    status.ok = bool(interfaces) or not status.errors
    return out, status
