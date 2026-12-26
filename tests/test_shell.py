from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from spark_doctor.shell import run


def test_timeout_preserves_partial_output() -> None:
    script = (
        "import sys, time\n"
        "print('partial out é', flush=True)\n"
        "print('partial err', file=sys.stderr, flush=True)\n"
        "time.sleep(10)\n"
    )
    result = run([sys.executable, "-c", script], timeout=1.0)
    assert result.error == "timeout"
    assert not result.ok
    assert "partial out é" in result.stdout
    assert "partial err" in result.stderr


def test_missing_and_successful_commands() -> None:
    missing = run(["this_command_does_not_exist_12345"])
    assert not missing.ok
    assert missing.error == "command_not_found"
    done = run(["true"])
    assert done.ok


def test_undecodable_byte_does_not_discard_output() -> None:
    result = run([sys.executable, "-c", r"import sys; sys.stdout.buffer.write(b'GB10 \xe3\n')"])
    assert result.ok
    assert result.stdout == "GB10 \ufffd\n"


def test_command_with_missing_interpreter_is_not_called_missing(tmp_path: Path) -> None:
    script = tmp_path / "nvcc"
    script.write_text("#!/no/such/interpreter\n")
    script.chmod(0o755)
    assert "FileNotFoundError" in (run([str(script)]).error or "")


def test_timeout_holds_for_a_child_that_cannot_be_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    children: list[subprocess.Popen] = []
    kill = subprocess.Popen.kill
    monkeypatch.setattr(subprocess.Popen, "kill", lambda child: children.append(child))
    started = time.monotonic()
    result = run([sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(30)"], timeout=1.5)
    elapsed = time.monotonic() - started
    kill(children[0])
    children[0].wait()
    assert result.error == "timeout"
    assert result.stdout == "partial\n"
    assert elapsed < 15
