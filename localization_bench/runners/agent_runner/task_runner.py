from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import os
import shutil

from ...common import read_json, read_jsonl, write_json
from ...dataset_layout import resolve_split_dataset_root

from .artifacts import (
    capture_workspace_traj_state,
    load_predicted_files,
    load_usage_from_traj,
    persist_stage_trajectory,
)
from .execution import run_subprocess
from .models import SandboxConfig, SandboxRunSpec
from .sandbox import build_sandbox_mounts, map_host_path_to_container
from .usage import usage_complete


def create_temp_root(*, prefix: str, workspace_root: Optional[Path]) -> Path:
    if workspace_root is None:
        return Path(tempfile.mkdtemp(prefix=prefix))
    workspace_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(workspace_root)))


def format_agent_cmd(
    template: str,
    *,
    workspace: Path,
    task_path: Path,
    instance_id: str,
    trace_path: Path,
    prediction_path: Path,
) -> str:
    return template.format(
        workspace=str(workspace),
        task_file=str(task_path),
        task=str(task_path),
        instance_id=instance_id,
        trace_file=str(trace_path),
        trace_path=str(trace_path),
        prediction_file=str(prediction_path),
        prediction_path=str(prediction_path),
    )


def load_completed_keys(path: Optional[Path]) -> set[tuple[Any, Any]]:
    if path is None or not path.exists():
        return set()
    completed: set[tuple[Any, Any]] = set()
    for row in read_jsonl(path):
        completed.add((row.get("instance_id"), row.get("variant_id")))
    return completed


def load_recoverable_result(
    *,
    runs_dir: Path,
    task: dict[str, Any],
) -> Optional[dict[str, Any]]:
    instance_id = str(task.get("instance_id") or "")
    if not instance_id:
        return None

    result_path = runs_dir / instance_id / "result.json"
    if not result_path.exists():
        return None
    try:
        result = read_json(result_path)
    except (OSError, ValueError):
        return None
    if not isinstance(result, dict):
        return None
    if result.get("instance_id") != instance_id:
        return None
    if result.get("variant_id") != task.get("variant_id"):
        return None
    if not isinstance(result.get("status"), str):
        return None
    return result


def _result_row(
    *,
    instance_id: str | None,
    variant_id: Any,
    status: str,
    error: Optional[str],
    exit_code: Optional[int],
    elapsed: float,
    predicted_files: list[str],
    usage: dict[str, float],
) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "variant_id": variant_id,
        "status": status,
        "error": error,
        "exit_code": exit_code,
        "elapsed_sec": round(elapsed, 6),
        "predicted_files": predicted_files,
        "localization_usage": usage,
        "usage": dict(usage),
        "localization_usage_complete": usage_complete(usage),
        "usage_complete": usage_complete(usage),
    }


def run_one(
    task: dict[str, Any],
    *,
    task_file: Path,
    dataset_root: Path,
    transformed_dataset_root: Optional[Path],
    runs_dir: Path,
    agent_cmd_template: str,
    timeout_s: int,
    keep_workdir: bool,
    workspace_root: Optional[Path],
    sandbox_config: SandboxConfig,
) -> dict[str, Any]:
    instance_id = str(task.get("instance_id") or "")
    if not instance_id:
        return {
            "instance_id": None,
            "status": "error",
            "error": "missing_instance_id",
        }

    out_dir = runs_dir / instance_id
    out_dir.mkdir(parents=True, exist_ok=True)
    localization_traj = out_dir / "localization.traj.json"
    result_path = out_dir / "result.json"

    for stale in (localization_traj,):
        try:
            stale.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def early_error(error: str) -> dict[str, Any]:
        row = _result_row(
            instance_id=instance_id,
            variant_id=task.get("variant_id"),
            status="error",
            error=error,
            exit_code=None,
            elapsed=0.0,
            predicted_files=[],
            usage={},
        )
        write_json(result_path, row)
        return row

    snapshot_rel = task.get("snapshot_path")
    if not isinstance(snapshot_rel, str) or not snapshot_rel.strip():
        return early_error("missing_snapshot_path")

    split = str(task.get("split") or "").strip()
    source_root = resolve_split_dataset_root(
        split=split,
        dataset_root=dataset_root,
        transformed_dataset_root=transformed_dataset_root,
    )
    if source_root is None:
        return early_error("missing_dataset_root")

    source_snapshot = source_root / snapshot_rel
    if not source_snapshot.exists() or not source_snapshot.is_dir():
        return early_error(f"snapshot_not_found:{source_snapshot}")

    temp_root = create_temp_root(prefix=f"issuelocbench_{instance_id[:24]}_", workspace_root=workspace_root)
    workspace = temp_root / "workspace"

    started = time.perf_counter()
    error: Optional[str] = None
    exit_code: Optional[int] = 0
    status = "ok"

    try:
        shutil.copytree(source_snapshot, workspace)

        trace_path = workspace / ".localization.trace.json"
        prediction_path = workspace / ".localization.prediction.json"
        runtime_workspace = workspace
        runtime_task_file = task_file
        runtime_trace_path = trace_path
        runtime_prediction_path = prediction_path
        sandbox_spec: Optional[SandboxRunSpec] = None

        if sandbox_config.enabled:
            sandbox_mounts = build_sandbox_mounts(
                config=sandbox_config,
                workspace=workspace,
                out_dir=out_dir,
                task_file=task_file,
            )
            runtime_workspace = Path(sandbox_mounts.workspace_container)
            runtime_task_file = Path(sandbox_mounts.task_file_container)
            runtime_trace_path = Path(map_host_path_to_container(trace_path, sandbox_mounts))
            runtime_prediction_path = Path(map_host_path_to_container(prediction_path, sandbox_mounts))
            sandbox_spec = SandboxRunSpec(
                config=sandbox_config,
                mounts=sandbox_mounts,
                instance_id=instance_id,
                stage="localization",
            )

        cmd = format_agent_cmd(
            agent_cmd_template,
            workspace=runtime_workspace,
            task_path=runtime_task_file,
            instance_id=instance_id,
            trace_path=runtime_trace_path,
            prediction_path=runtime_prediction_path,
        )

        env = os.environ.copy()
        env["LOCALIZATION_WORKSPACE"] = str(runtime_workspace)
        env["LOCALIZATION_TASK_FILE"] = str(runtime_task_file)
        env["LOCALIZATION_INSTANCE_ID"] = instance_id
        env["LOCALIZATION_TRACE_PATH"] = str(runtime_trace_path)
        env["LOCALIZATION_PREDICTION_PATH"] = str(runtime_prediction_path)

        sandbox_home = workspace / ".sandbox_home"
        (sandbox_home / ".config").mkdir(parents=True, exist_ok=True)
        (sandbox_home / ".cache").mkdir(parents=True, exist_ok=True)
        env["XDG_CONFIG_HOME"] = str(sandbox_home / ".config")
        env["XDG_CACHE_HOME"] = str(sandbox_home / ".cache")
        env.setdefault("PAGER", "cat")
        env.setdefault("MANPAGER", "cat")
        env.setdefault("LESS", "-R")

        traj_state_before = capture_workspace_traj_state(workspace)

        exit_code, elapsed, stdout_text, stderr_text, run_error = run_subprocess(
            cmd=cmd,
            cwd=workspace,
            env=env,
            timeout_s=timeout_s,
            sandbox=sandbox_spec,
        )
        if run_error:
            error = run_error
            if run_error.startswith("timeout:"):
                status = "timeout"

        persist_stage_trajectory(before_state=traj_state_before, workspace=workspace, out_path=localization_traj)

        usage = load_usage_from_traj(localization_traj)
        predicted_files = load_predicted_files(prediction_path)

        if status != "timeout" and exit_code != 0:
            status = "agent_failed"
            if not error:
                stderr_tail = " ".join((stderr_text or "").strip().splitlines()[-4:])
                stdout_tail = " ".join((stdout_text or "").strip().splitlines()[-4:])
                detail = stderr_tail or stdout_tail
                if detail:
                    error = f"agent_exit_code:{exit_code}:{detail[:500]}"
                else:
                    error = f"agent_exit_code:{exit_code}"

        result = _result_row(
            instance_id=instance_id,
            variant_id=task.get("variant_id"),
            status=status,
            error=error,
            exit_code=exit_code,
            elapsed=elapsed,
            predicted_files=predicted_files,
            usage=usage,
        )
        write_json(result_path, result)
        return result
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - started
        usage = load_usage_from_traj(localization_traj)
        result = _result_row(
            instance_id=instance_id,
            variant_id=task.get("variant_id"),
            status="error",
            error=f"runner_exception:{exc}",
            exit_code=exit_code,
            elapsed=elapsed,
            predicted_files=[],
            usage=usage,
        )
        write_json(result_path, result)
        return result
    finally:
        if not keep_workdir:
            shutil.rmtree(temp_root, ignore_errors=True)
