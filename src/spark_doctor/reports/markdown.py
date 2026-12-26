from __future__ import annotations

from ..models import ScanReport
from .console import overall_status, printable, reading


def _section(title: str, body: str) -> str:
    return f"## {title}\n\n{body.strip()}\n" if body.strip() else ""


def _list(items: list[str]) -> str:
    # A blank line inside an item, as in some import errors, would end the list.
    return "\n".join(f"- {' '.join(x.split())}" for x in items)


def render_markdown(report: ScanReport) -> str:
    lines: list[str] = []
    status = overall_status(report)
    lines.append("# Spark Doctor Report\n")
    lines.append(f"**Overall: {status}**  ")
    lines.append(f"Schema version: {report.schema_version}  ")
    lines.append(f"Spark Doctor version: {report.spark_doctor_version}  ")
    lines.append(f"Created at: {report.created_at.isoformat()}  ")
    lines.append(f"Anonymized: {report.anonymized}\n")
    if report.incomplete:
        lines.append("Some checks could not finish. See collector notes and rule errors; system health is not fully assessed.\n")

    if report.findings:
        lines.append("## Findings\n")
        for i, f in enumerate(report.findings, start=1):
            lines.append(f"### {i}. {f.title} — `{f.severity}` ({f.rule_id})\n")
            if f.explanation:
                lines.append(f.explanation + "\n")
            if f.evidence:
                lines.append("**Evidence:**\n")
                # GitHub drops unescaped <text> as an unknown HTML tag.
                lines.append(_list([e.replace("<", r"\<") for e in f.evidence]) + "\n")
            if f.recommended_actions:
                lines.append("**Next steps:**\n")
                lines.append(_list(f.recommended_actions) + "\n")
            if f.fix_commands:
                lines.append("**Suggested commands (review before running):**\n")
                lines.append("```bash\n" + "\n".join(f.fix_commands) + "\n```\n")
            if f.escalation_actions:
                lines.append("**Escalation:**\n")
                lines.append(_list(f.escalation_actions) + "\n")
    else:
        summary = "No findings from the checks that completed." if report.incomplete else "No issues detected."
        lines.append(f"## Findings\n\n{summary}\n")

    python_info = report.cuda_env.get("python")
    interpreter = (python_info.get("executable") if isinstance(python_info, dict) else None) or report.cuda_env.get("python_executable")
    if interpreter:
        body = [f"- Interpreter: `{interpreter}`"]
        if not isinstance(python_info, dict):
            body.append("- The Python probe did not complete; this environment was not assessed.")
        elif python_info.get("torch_import_ok") is False:
            body.append("- PyTorch could not be imported here; its CUDA compatibility was not assessed.")
        lines.append(_section("Selected Python environment", "\n".join(body)))

    os_body = []
    osr = report.os.get("os_release")
    if osr:
        for k in ("PRETTY_NAME", "NAME", "VERSION", "ID"):
            if osr.get(k):
                os_body.append(f"- {k}: {osr[k]}")
    if report.os.get("uname"):
        os_body.append(f"- uname: `{report.os['uname']}`")
    if report.os.get("arch"):
        os_body.append(f"- arch: `{report.os['arch']}`")
    if os_body:
        lines.append(_section("Hardware and OS", "\n".join(os_body)))

    gpu_body = []
    if report.gpu:
        gpu_body.append(f"- available: {report.gpu.get('available')}")
        if report.gpu.get("gpu_count") is not None:
            gpu_body.append(f"- gpu_count: {report.gpu.get('gpu_count')}")
        if report.gpu.get("name"):
            gpu_body.append(f"- name: {report.gpu['name']}")
        if report.gpu.get("driver_version"):
            gpu_body.append(f"- driver_version: {report.gpu['driver_version']}")
    if report.gpu_samples:
        gpu_body.append("\n**GPU samples:**")
        for s in report.gpu_samples:
            gpu_body.append(
                f"- util={reading(s.gpu_utilization_percent)} %, "
                f"power={reading(s.gpu_power_draw_watts)} W, "
                f"clock={reading(s.gpu_clock_mhz)} MHz, "
                f"temp={reading(s.gpu_temperature_c)} C"
            )
    if gpu_body:
        lines.append(_section("GPU telemetry", "\n".join(gpu_body)))

    if report.memory:
        m = report.memory
        mem_body = []
        if m.mem_total_kb:
            mem_body.append(f"- MemTotal: {m.mem_total_kb / 1024 / 1024:.1f} GB")
        if m.mem_available_kb is not None:
            mem_body.append(f"- MemAvailable: {m.mem_available_kb / 1024 / 1024:.1f} GB")
        if m.swap_total_kb is not None and m.swap_free_kb is not None:
            used = (m.swap_total_kb - m.swap_free_kb) / 1024 / 1024
            mem_body.append(f"- Swap used: {used:.1f} GB")
        if m.psi_memory:
            mem_body.append(f"- memory PSI: `{m.psi_memory}`")
        if m.psi_io:
            mem_body.append(f"- io PSI: `{m.psi_io}`")
        if mem_body:
            lines.append(_section("Memory pressure", "\n".join(mem_body)))

    if report.docker:
        d = report.docker
        dk = [
            f"- docker_installed: {d.get('docker_installed')}",
            f"- daemon_reachable: {d.get('daemon_reachable')}",
            f"- nvidia_runtime_available: {d.get('nvidia_runtime_available')}",
            f"- runtimes: {d.get('runtimes')}",
        ]
        if d.get("containers"):
            dk.append(f"- running containers: {len(d['containers'])}")
        lines.append(_section("Docker / runtime state", "\n".join(dk)))

    model_procs = [p for p in report.processes if p.detected_backend]
    if model_procs:
        body = []
        for p in model_procs[:20]:
            rss_gb = (p.rss_kb or 0) / 1024 / 1024
            body.append(f"- pid={p.pid} backend={p.detected_backend} rss={rss_gb:.1f} GB cmd=`{p.command}`")
        lines.append(_section("Running model processes", "\n".join(body)))

    if report.network.get("interfaces"):
        body = []
        for iface in report.network["interfaces"]:
            entry = f"- {iface.get('name')}: state={iface.get('operstate')}"
            if iface.get("speed_mbps"):
                entry += f", speed={iface['speed_mbps']} Mbps"
            if iface.get("driver"):
                entry += f", driver={iface['driver']}"
            if iface.get("connectx_like"):
                entry += " (ConnectX-like)"
            body.append(entry)
        lines.append(_section("Network", "\n".join(body)))

    # Logs (only if present, already redacted if anonymized)
    if report.logs:
        body = []
        for k, v in report.logs.items():
            if not v:
                continue
            body.append(f"### {k}\n\n```\n{v[-2000:]}\n```")
        if body:
            title = "Recent logs (redacted)" if report.anonymized else "Recent logs (not redacted)"
            lines.append(_section(title, "\n\n".join(body)))

    errs = [s for s in report.collector_statuses if not s.ok or s.errors]
    if errs:
        body = []
        for s in errs:
            body.append(f"- {s.name}: ok={s.ok}; errors={s.errors}")
        lines.append(_section("Collector notes", "\n".join(body)))

    return printable("\n".join(lines).rstrip() + "\n")
