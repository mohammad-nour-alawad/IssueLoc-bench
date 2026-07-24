from __future__ import annotations

import signal
import subprocess
import threading
from typing import Any, Optional

_ACTIVE_SANDBOX_CONTAINERS: set[str] = set()
_ACTIVE_SANDBOX_CONTAINERS_LOCK = threading.Lock()
_SANDBOX_SIGNAL_HANDLERS_INSTALLED = False


def force_remove_docker_container(name: str) -> None:
    try:
        subprocess.run(
            ["docker", "rm", "-f", name],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except BaseException:  # noqa: BLE001
        pass


def track_sandbox_container(name: Optional[str]) -> None:
    if not name:
        return
    with _ACTIVE_SANDBOX_CONTAINERS_LOCK:
        _ACTIVE_SANDBOX_CONTAINERS.add(name)


def untrack_sandbox_container(name: Optional[str]) -> None:
    if not name:
        return
    with _ACTIVE_SANDBOX_CONTAINERS_LOCK:
        _ACTIVE_SANDBOX_CONTAINERS.discard(name)


def cleanup_tracked_sandbox_containers() -> None:
    with _ACTIVE_SANDBOX_CONTAINERS_LOCK:
        names = list(_ACTIVE_SANDBOX_CONTAINERS)
    for name in names:
        force_remove_docker_container(name)
        untrack_sandbox_container(name)


def install_sandbox_signal_handlers() -> None:
    global _SANDBOX_SIGNAL_HANDLERS_INSTALLED
    if _SANDBOX_SIGNAL_HANDLERS_INSTALLED:
        return

    watched = [signal.SIGTERM, signal.SIGINT]
    if hasattr(signal, "SIGHUP"):
        watched.append(signal.SIGHUP)

    def _handle_signal(signum: int, _frame: Any) -> None:
        cleanup_tracked_sandbox_containers()
        raise SystemExit(128 + int(signum))

    for sig in watched:
        signal.signal(sig, _handle_signal)
    _SANDBOX_SIGNAL_HANDLERS_INSTALLED = True
