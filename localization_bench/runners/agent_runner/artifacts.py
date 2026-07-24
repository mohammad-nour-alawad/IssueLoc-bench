from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from ...common import read_json

from .parsing import safe_predicted_files
from .usage import extract_usage_from_payload


def discover_workspace_traj_paths(workspace: Path) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            return
        if resolved in seen:
            return
        if not resolved.exists() or not resolved.is_file():
            return
        seen.add(resolved)
        out.append(resolved)

    search_roots = (
        workspace / ".config" / "mini-swe-agent",
        workspace / ".mini-swe-agent",
        workspace / ".cache" / "mini-swe-agent",
        workspace / ".sandbox_home" / ".config" / "mini-swe-agent",
        workspace / ".sandbox_home" / ".mini-swe-agent",
        workspace / ".sandbox_home" / ".cache" / "mini-swe-agent",
    )

    for base in search_roots:
        if not base.exists() or not base.is_dir():
            continue
        try:
            for path in base.rglob("*.traj.json"):
                _add(path)
        except OSError:
            continue

    try:
        for path in workspace.rglob("*.traj.json"):
            _add(path)
    except OSError:
        pass

    return out


def capture_workspace_traj_state(workspace: Path) -> dict[Path, int]:
    out: dict[Path, int] = {}
    for path in discover_workspace_traj_paths(workspace):
        try:
            out[path] = path.stat().st_mtime_ns
        except OSError:
            continue
    return out


def select_stage_trajectory_path(before: dict[Path, int], after: dict[Path, int]) -> Path | None:
    if not after:
        return None
    changed = [(path, mtime) for path, mtime in after.items() if before.get(path) != mtime]
    pool = changed or list(after.items())
    if not pool:
        return None
    pool.sort(key=lambda item: (item[1], str(item[0])))
    return pool[-1][0]


def persist_stage_trajectory(*, before_state: dict[Path, int], workspace: Path, out_path: Path) -> None:
    selected = select_stage_trajectory_path(before_state, capture_workspace_traj_state(workspace))
    if selected is None:
        return
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selected, out_path)
    except OSError:
        return


def load_usage_from_traj(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except Exception:  # noqa: BLE001
        return {}
    return extract_usage_from_payload(payload) if isinstance(payload, dict) else {}


def load_predicted_files(prediction_path: Path) -> list[str]:
    if not prediction_path.exists():
        return []
    try:
        payload: Any = read_json(prediction_path)
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(payload, dict):
        return []
    return safe_predicted_files(payload.get("predicted_files"))
