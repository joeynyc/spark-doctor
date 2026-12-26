from __future__ import annotations

import os
import re
import shlex

import psutil

from ..models import CollectorStatus, ProcessInfo

# Keys are normalized by _norm(): basename, lowercase, ".py" stripped, "-" -> "_".
# Matched against `-m` module roots and python script path components.
_PYTHON_PACKAGES: dict[str, str] = {
    "vllm": "vllm",
    "sglang": "sglang",
    "llama_cpp": "llama.cpp",
    "litellm": "litellm",
    "open_webui": "open-webui",
    "comfyui": "comfyui",
}
_EXECUTABLES = _PYTHON_PACKAGES | {
    "ollama": "ollama",
    "ollama_llama_server": "ollama",
    "llama_server": "llama.cpp",
    "llama_cli": "llama.cpp",
}
_ASGI_RUNNERS = {"uvicorn", "gunicorn", "hypercorn"}
_PYTHON_RE = re.compile(r"python(\d+(\.\d+)*)?")
_PY_OPTS_WITH_VALUE = {"-W", "-X", "--check-hash-based-pycs"}
# -m and -c end the options and may follow other short flags, as in `python3 -um vllm`.
_PY_RUN_RE = re.compile(r"-[^-WX]*?([mc])(.*)", re.DOTALL)
_APP_SPEC_RE = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")
_SERVE_WORDS = {"serve", "server", "serving"}


def _norm(token: str) -> str:
    base = token.rsplit("/", 1)[-1].lower()
    if base.endswith(".py"):
        base = base[:-3]
    return base.replace("-", "_")


def _proc_title_backend(token: str) -> str | None:
    # vLLM/SGLang workers rename themselves via setproctitle, e.g. "VLLM::EngineCore".
    if "::" not in token:
        return None
    return _PYTHON_PACKAGES.get(_norm(token.split("::", 1)[0]))


def _python_target(args: list[str]) -> tuple[str, str, list[str]] | None:
    """Return (kind, target, remaining args) for what a python interpreter runs."""
    i = 0
    while i < len(args):
        a = args[i]
        run = _PY_RUN_RE.fullmatch(a)
        if run and run[1] == "m":
            if run[2]:
                return "module", run[2], args[i + 1:]
            return ("module", args[i + 1], args[i + 2:]) if i + 1 < len(args) else None
        if a == "-" or run:
            return None
        if a in _PY_OPTS_WITH_VALUE:
            i += 2
            continue
        if a.startswith("-"):
            i += 1
            continue
        return "script", a, args[i + 1:]
    return None


def _asgi_app_backend(args: list[str]) -> str | None:
    for a in args:
        if _APP_SPEC_RE.fullmatch(a):
            return _PYTHON_PACKAGES.get(_norm(a.split(":", 1)[0].split(".", 1)[0]))
    return None


def _is_model_server(names: list[str], args: list[str]) -> bool:
    words = {w for n in names for w in re.split(r"[_.\-]", n)}
    if not words & _SERVE_WORDS:
        return False
    if names[0] == "transformers":
        return True
    return any(a.startswith("--model") for a in args)


def _detect_backend(name: str, argv: list[str]) -> str | None:
    exe = argv[0] if argv else name
    for token in (name, exe):
        backend = _proc_title_backend(token)
        if backend:
            return backend
    # Ollama runs each GGUF model in its own copy of llama-server.
    if exe.endswith("/ollama/llama-server"):
        return "ollama"
    # Shebang scripts run as [python, /venv/bin/vllm, ...] but keep the script as comm/name.
    for token in (exe, name):
        backend = _EXECUTABLES.get(_norm(token))
        if backend:
            return backend

    exe_name = _norm(exe)
    rest = argv[1:]
    if exe_name in _ASGI_RUNNERS:
        return _asgi_app_backend(rest)
    if exe_name in ("transformers", "transformers_cli"):
        return "python-serve" if rest[:1] == ["serve"] else None
    if not _PYTHON_RE.fullmatch(exe_name):
        return None

    target = _python_target(rest)
    if target is None:
        return None
    kind, value, after = target
    if kind == "module":
        names = [_norm(part) for part in value.split(".")]
    else:
        names = [_norm(part) for part in value.split("/") if part]
        names.reverse()
        # /envs/vllm/bin/jupyter-lab is Jupyter, whatever its environment is called.
        if names[1:2] == ["bin"]:
            names = names[:1]
    if not names:
        return None
    for n in names if kind == "script" else names[:1]:
        if n in _PYTHON_PACKAGES:
            return _PYTHON_PACKAGES[n]
    if names[0] in _ASGI_RUNNERS:
        return _asgi_app_backend(after)
    if names[0] in ("transformers", "transformers_cli") and after[:1] == ["serve"]:
        return "python-serve"
    serve_names = names if kind == "module" else names[:1]
    if _is_model_server(serve_names, after):
        return "python-serve"
    return None


def _is_comfyui_main(pid: int, argv: list[str]) -> bool:
    """`cd ComfyUI; python main.py`, the documented start, names ComfyUI only in the working directory."""
    if not argv or not _PYTHON_RE.fullmatch(_norm(argv[0])):
        return False
    target = _python_target(argv[1:])
    if target is None or target[0] != "script" or os.path.basename(target[1]) != "main.py":
        return False
    try:
        script = os.path.normpath(os.path.join(psutil.Process(pid).cwd(), target[1]))
    except (psutil.Error, OSError):
        return False
    return os.path.basename(os.path.dirname(script)).lower() == "comfyui"


def _printable(text: str) -> str:
    # psutil keeps undecodable bytes as lone surrogates, which cannot be written to a report.
    return text.encode("utf-8", errors="replace").decode("utf-8")


def collect_processes() -> tuple[list[ProcessInfo], CollectorStatus]:
    status = CollectorStatus(name="processes", ok=True)
    out: list[ProcessInfo] = []
    procs: list[tuple[int, dict]] = []
    denied = 0
    unavailable = object()
    try:
        for p in psutil.process_iter(
            ["pid", "ppid", "name", "cmdline", "memory_info", "memory_percent", "status"],
            ad_value=unavailable,
        ):
            # A zombie has no command line or memory left to read.
            if p.info.get("status") != psutil.STATUS_ZOMBIE and any(
                value is unavailable for value in p.info.values()
            ):
                denied += 1
            info = {key: None if value is unavailable else value for key, value in p.info.items()}
            rss = info["memory_info"].rss if info.get("memory_info") else None
            procs.append((rss or 0, info))
    except (psutil.Error, OSError) as exc:
        status.errors.append(f"process enumeration: {type(exc).__name__}")
    if denied:
        status.errors.append(f"process enumeration: attributes unavailable for {denied} processes (access denied or exited)")

    procs.sort(key=lambda x: x[0], reverse=True)
    for index, (rss, info) in enumerate(procs):
        cmdline = [_printable(arg) for arg in info.get("cmdline") or []]
        name = _printable(info.get("name") or (cmdline[0] if cmdline else ""))
        backend = _detect_backend(name, cmdline)
        if backend is None and _is_comfyui_main(info["pid"], cmdline):
            backend = "comfyui"
        # Past the 50 largest, keep only model servers: a small parent still owns its heavy workers.
        if index >= 50 and backend is None:
            continue
        out.append(
            ProcessInfo(
                pid=info["pid"],
                ppid=info.get("ppid"),
                command=name,
                args=shlex.join(cmdline),
                rss_kb=(rss // 1024) if rss else None,
                mem_percent=info.get("memory_percent"),
                detected_backend=backend,
            )
        )
    status.ok = bool(out) or not status.errors
    return out, status
