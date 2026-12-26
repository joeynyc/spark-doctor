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
    returncode: int | None = None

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
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # nvidia-smi can cut a process path in the middle of a UTF-8 character.
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=cwd,
        )
    except (OSError, ValueError) as e:
        return ShellResult(ok=False, error=f"exception:{type(e).__name__}:{e}")

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        # subprocess.run would now wait without a limit, but a child stuck in a wedged driver
        # ignores SIGKILL. Leave it behind instead of hanging the scan.
        try:
            stdout, stderr = proc.communicate(timeout=1)
        except subprocess.TimeoutExpired as e:
            # TimeoutExpired carries raw bytes even for a text pipe.
            stdout = (e.stdout or b"").decode("utf-8", errors="replace")
            stderr = (e.stderr or b"").decode("utf-8", errors="replace")
        return ShellResult(ok=False, stdout=stdout, stderr=stderr, error="timeout")
    except BaseException:
        proc.kill()
        raise
    return ShellResult(
        ok=proc.returncode == 0,
        stdout=stdout,
        stderr=stderr,
        error=None if proc.returncode == 0 else "nonzero_exit",
        returncode=proc.returncode,
    )


def read_text(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None
