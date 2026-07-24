from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from .models import SandboxRunSpec
from .sandbox import (
    build_docker_exec_argv,
    force_remove_docker_container,
    track_sandbox_container,
    untrack_sandbox_container,
)


def terminate_process_tree(proc: subprocess.Popen[str], grace_seconds: float = 3.0) -> None:
    if proc.poll() is not None:
        return

    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None

    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
            proc.wait(timeout=grace_seconds)
            return
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
        except OSError:
            pass
        try:
            os.killpg(pgid, signal.SIGKILL)
            proc.wait(timeout=1.0)
            return
        except Exception:  # noqa: BLE001
            pass

    try:
        proc.terminate()
        proc.wait(timeout=grace_seconds)
        return
    except (subprocess.TimeoutExpired, OSError):
        pass

    try:
        proc.kill()
        proc.wait(timeout=1.0)
    except Exception:  # noqa: BLE001
        pass


def run_subprocess(
    *,
    cmd: str,
    cwd: Path,
    env: dict[str, str],
    timeout_s: int,
    sandbox: Optional[SandboxRunSpec] = None,
) -> tuple[Optional[int], float, str, str, Optional[str]]:
    started = time.perf_counter()
    error: Optional[str] = None
    exit_code: Optional[int] = None
    stdout_text = ""
    stderr_text = ""
    proc: Optional[subprocess.Popen[Any]] = None
    container_name: Optional[str] = None

    exec_cmd: Any = cmd
    use_shell = True
    proc_cwd: Optional[str] = str(cwd)
    proc_env: Optional[dict[str, str]] = env

    if sandbox is not None and sandbox.config.enabled:
        exec_cmd, container_name = build_docker_exec_argv(cmd, env, sandbox)
        track_sandbox_container(container_name)
        use_shell = False
        proc_cwd = None
        proc_env = None

    try:
        proc = subprocess.Popen(
            exec_cmd,
            shell=use_shell,
            cwd=proc_cwd,
            env=proc_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout_text, stderr_text = proc.communicate(timeout=timeout_s)
            exit_code = int(proc.returncode or 0)
        except subprocess.TimeoutExpired:
            terminate_process_tree(proc)
            if container_name is not None:
                force_remove_docker_container(container_name)
            error = f"timeout:{timeout_s}s"
            exit_code = None
    except FileNotFoundError as exc:
        error = f"subprocess_not_found:{exc}"
        exit_code = 127
    finally:
        if proc is not None and proc.poll() is None:
            terminate_process_tree(proc)
        if container_name is not None:
            force_remove_docker_container(container_name)
            untrack_sandbox_container(container_name)

    elapsed = time.perf_counter() - started
    return exit_code, elapsed, stdout_text, stderr_text, error
