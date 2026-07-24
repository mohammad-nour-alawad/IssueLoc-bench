from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable

from .constants import REPO_ROOT

try:
    import ctypes
except Exception:  # noqa: BLE001
    ctypes = None  # type: ignore[assignment]

_PR_SET_PDEATHSIG = 1
_LIBC = None
if ctypes is not None:
    try:
        _LIBC = ctypes.CDLL(None)
    except Exception:  # noqa: BLE001
        _LIBC = None


def linux_parent_death_preexec_fn() -> Callable[[], None] | None:
    if os.name != "posix":
        return None
    try:
        if os.uname().sysname.lower() != "linux":
            return None
    except AttributeError:
        return None
    if _LIBC is None:
        return None

    parent_pid = os.getpid()

    def _set_parent_death_signal() -> None:
        try:
            if int(_LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)) != 0:
                return
            if os.getppid() != parent_pid:
                os.kill(os.getpid(), signal.SIGTERM)
        except Exception:  # noqa: BLE001
            return

    return _set_parent_death_signal


def run_command(cmd: list[str], *, cwd: Path | None = None) -> int:
    print("[run]", " ".join(cmd))
    popen_kwargs: dict[str, object] = {
        "cwd": str(cwd or REPO_ROOT),
        "start_new_session": True,
    }
    preexec_fn = linux_parent_death_preexec_fn()
    if preexec_fn is not None:
        popen_kwargs["preexec_fn"] = preexec_fn
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except (subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        if "preexec_fn" in str(exc).lower() and popen_kwargs.pop("preexec_fn", None) is not None:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        else:
            raise

    watched_signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        watched_signals.append(signal.SIGHUP)

    previous_handlers: dict[int, signal.Handlers] = {}

    def _forward_signal(signum: int, _frame: object) -> None:
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signum)
        except OSError:
            try:
                proc.send_signal(signum)
            except OSError:
                pass

    try:
        for sig in watched_signals:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _forward_signal)
        return int(proc.wait())
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def python_cmd(script: Path, args: list[str]) -> list[str]:
    return [sys.executable, str(script), *args]


def python_module_cmd(module: str, args: list[str]) -> list[str]:
    return [sys.executable, "-m", module, *args]


def json_quoted(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)
