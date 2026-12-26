from __future__ import annotations

from types import SimpleNamespace

import psutil
import pytest

from spark_doctor.collectors import processes
from spark_doctor.collectors.processes import _detect_backend


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["code", "/home/u/notes/ollama.md"], None),
        (["vim", "vllm_notes.txt"], None),
        (["python3", "-m", "jupyter_server", "--port", "8888"], None),
        (["python3", "/home/u/scripts/plot.py", "--model", "vllm"], None),
        (["docker", "run", "vllm/vllm-openai", "--model", "x"], None),
        (["python3", "-m", "vllm.entrypoints.openai.api_server", "--model", "x"], "vllm"),
        (["/venv/bin/vllm", "serve", "Qwen/Qwen3"], "vllm"),
        (["/venv/bin/python3", "/venv/bin/vllm", "serve", "Qwen/Qwen3"], "vllm"),
        (["VLLM::EngineCore"], "vllm"),
        (["ollama", "serve"], "ollama"),
        (["/usr/local/bin/ollama", "runner", "--model", "/x"], "ollama"),
        (["llama-server", "-m", "x.gguf"], "llama.cpp"),
        (["python3", "-m", "sglang.launch_server"], "sglang"),
        (["open-webui", "serve"], "open-webui"),
        (["uvicorn", "--host", "0.0.0.0", "open_webui.main:app"], "open-webui"),
        (["litellm", "--config", "c.yaml"], "litellm"),
        (["python", "/opt/ComfyUI/main.py", "--listen"], "comfyui"),
        (["python3", "-u", "my_server.py", "--model", "meta/llama"], "python-serve"),
        (["python3", "-m", "transformers.commands.serving"], "python-serve"),
        (["/usr/local/lib/ollama/llama-server", "--model", "/x"], "ollama"),
        (["/opt/llama.cpp/llama-server", "-m", "x.gguf"], "llama.cpp"),
        (["/envs/vllm/bin/python3", "/envs/vllm/bin/jupyter-lab"], None),
        (["python3", "-um", "vllm.entrypoints.openai.api_server"], "vllm"),
        (["python3", "-uc", "import vllm"], None),
        (["/venv/bin/python3", "/venv/bin/transformers", "serve"], "python-serve"),
        (["/venv/bin/python3", "/venv/bin/transformers", "chat"], None),
    ],
)
def test_detect_backend(argv: list[str], expected: str | None) -> None:
    name = argv[0].rsplit("/", 1)[-1]
    assert _detect_backend(name, argv) == expected


def test_proc_title_name_detected_without_cmdline() -> None:
    assert _detect_backend("VLLM::EngineCore", []) == "vllm"


def test_undecodable_process_text_can_still_be_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    info = {"pid": 1, "name": "bad\udcff", "cmdline": ["vllm", "arg\udce3"], "memory_info": None}
    monkeypatch.setattr(psutil, "process_iter", lambda _, **kw: iter([SimpleNamespace(info=info)]))
    data, _ = processes.collect_processes()
    assert data[0].command == "bad?"
    assert '"args":"vllm \'arg?\'"' in data[0].model_dump_json()


def test_collector_records_ppid(monkeypatch: pytest.MonkeyPatch) -> None:
    info = {
        "pid": 42, "ppid": 7, "name": "vllm", "cmdline": ["vllm", "serve", "x"],
        "memory_info": SimpleNamespace(rss=2048), "memory_percent": 1.0,
    }
    monkeypatch.setattr(psutil, "process_iter", lambda _, **kw: iter([SimpleNamespace(info=info)]))
    data, status = processes.collect_processes()
    assert data[0].ppid == 7
    assert data[0].detected_backend == "vllm"
    assert status.ok


def _processes(monkeypatch: pytest.MonkeyPatch, infos: list[dict]) -> tuple[list, list[str]]:
    monkeypatch.setattr(psutil, "process_iter", lambda _, ad_value: iter([
        SimpleNamespace(info={key: ad_value if value == "denied" else value for key, value in info.items()})
        for info in infos
    ]))
    data, status = processes.collect_processes()
    return data, status.errors


def test_zombie_does_not_make_the_scan_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    info = {"pid": 1, "name": "sh", "cmdline": "denied", "memory_info": None}
    assert _processes(monkeypatch, [{**info, "status": psutil.STATUS_ZOMBIE}])[1] == []
    assert _processes(monkeypatch, [{**info, "status": psutil.STATUS_RUNNING}])[1] != []


def test_small_server_parent_is_kept_past_the_largest_fifty(monkeypatch: pytest.MonkeyPatch) -> None:
    def info(pid: int, name: str, rss: int) -> dict:
        return {"pid": pid, "ppid": 1, "name": name, "cmdline": [name], "memory_info": SimpleNamespace(rss=rss)}

    data, _ = _processes(monkeypatch, [info(i, "other", 10_000 + i) for i in range(2, 62)] + [info(99, "ollama", 1)])
    assert len(data) == 51
    assert data[-1].pid == 99


@pytest.mark.parametrize(("folder", "script", "expected"), [
    ("ComfyUI", "main.py", "comfyui"), ("ComfyUI", "./main.py", "comfyui"),
    ("ComfyUI", "setup.py", None), ("other", "main.py", None),
])
def test_comfyui_started_from_its_own_folder(
    monkeypatch: pytest.MonkeyPatch, folder: str, script: str, expected: str | None
) -> None:
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(cwd=lambda: f"/home/u/{folder}"))
    info = {"pid": 5, "name": "python3", "cmdline": ["python3", script, "--listen", "0.0.0.0"], "memory_info": None}
    assert _processes(monkeypatch, [info])[0][0].detected_backend == expected
