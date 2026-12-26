from __future__ import annotations

import subprocess
from dataclasses import dataclass
from shutil import which


@dataclass
class ShellResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    def failure(self, name: str) -> str:
        return f"{name}: {self.error}: {self.stderr.strip()[:200]}"


def run(
    args: list[str],
    *,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> ShellResult:
    """Run a command, returning a ShellResult. Never raises for normal failures."""
    if which(args[0]) is None:
        return ShellResult(ok=False, error="command_not_found")

    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=cwd,
            check=False,
        )
        return ShellResult(
            ok=proc.returncode == 0,
            stdout=proc.stdout,
            stderr=proc.stderr,
            error=None if proc.returncode == 0 else "nonzero_exit",
        )
    except subprocess.TimeoutExpired as e:
        # TimeoutExpired carries raw bytes even when the call used text=True.
        return ShellResult(
            ok=False,
            stdout=(e.stdout or b"").decode("utf-8", errors="replace"),
            stderr=(e.stderr or b"").decode("utf-8", errors="replace"),
            error="timeout",
        )
    except FileNotFoundError:
        return ShellResult(ok=False, error="command_not_found")
    except Exception as e:  # noqa: BLE001
        return ShellResult(ok=False, error=f"exception:{type(e).__name__}:{e}")


def read_text(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None
