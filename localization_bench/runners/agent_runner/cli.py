from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
from typing import Any

from ...common import DEFAULT_AGENT_WORKERS, read_jsonl, safe_text
from ...dataset_layout import (
    DEFAULT_ISSUELOC_BENCH_DATASET_ROOT,
    DEFAULT_ISSUELOC_BENCH_TRANSFORMED_DATASET_ROOT,
)

from .models import DEFAULT_CONTAINER_OUT, DEFAULT_CONTAINER_TASK_FILE, DEFAULT_CONTAINER_WORKSPACE
from .parsing import env_flag
from .sandbox import (
    build_sandbox_config,
    ensure_sandbox_image_available,
    install_sandbox_signal_handlers,
    resolve_repo_path,
    warn_sandbox_network_config,
)
from .task_runner import load_completed_keys, load_recoverable_result, run_one


def prepare_resume(
    tasks: list[dict[str, Any]],
    *,
    out_path: Path | None,
    runs_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    completed = load_completed_keys(out_path) if out_path else set()
    pending: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []

    for task in tasks:
        key = (task.get("instance_id"), task.get("variant_id"))
        if key in completed:
            continue
        result = load_recoverable_result(runs_dir=runs_dir, task=task)
        if result is not None:
            recovered.append(result)
            continue
        pending.append(task)

    write_mode = "a" if out_path is not None and out_path.exists() else "w"
    return pending, recovered, write_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run external agents for localization benchmark tasks")
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_ISSUELOC_BENCH_DATASET_ROOT,
        help="Dataset root (supports split subdirs under issueloc-bench-dataset/*).",
    )
    parser.add_argument(
        "--transformed-dataset-root",
        type=Path,
        default=DEFAULT_ISSUELOC_BENCH_TRANSFORMED_DATASET_ROOT,
        help="Optional explicit root for transformed_swe_bench snapshot paths.",
    )
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument(
        "--agent-cmd-template",
        required=True,
        help=(
            "Shell command template. Supported placeholders: {workspace}, {task_file}, {task}, "
            "{instance_id}, {trace_file}, {trace_path}, {prediction_file}, {prediction_path}"
        ),
    )
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_AGENT_WORKERS,
        help=f"Number of task instances to run in parallel (default: {DEFAULT_AGENT_WORKERS})",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-workdir", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSONL summary path")
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(
            safe_text(os.environ.get("LOCALIZATION_WORKSPACE_ROOT"))
            or safe_text(os.environ.get("LOC_REPAIR_WORKSPACE_ROOT"))
        )
        if (
            safe_text(os.environ.get("LOCALIZATION_WORKSPACE_ROOT"))
            or safe_text(os.environ.get("LOC_REPAIR_WORKSPACE_ROOT"))
        )
        else None,
        help="Optional root dir for temp per-instance workspaces (recommended for docker-outside-of-docker).",
    )
    parser.add_argument(
        "--sandbox-mode",
        default=(
            safe_text(os.environ.get("LOCALIZATION_SANDBOX_MODE"))
            or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_MODE"))
            or "off"
        ),
        choices=["off", "docker"],
        help="Execution sandbox for per-instance stages.",
    )
    parser.add_argument(
        "--sandbox-image",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_IMAGE"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_IMAGE")),
        help="Container image used when --sandbox-mode=docker.",
    )
    parser.add_argument(
        "--sandbox-auto-build-image",
        action=argparse.BooleanOptionalAction,
        default=env_flag(
            "LOCALIZATION_SANDBOX_AUTO_BUILD_IMAGE",
            env_flag("LOC_REPAIR_SANDBOX_AUTO_BUILD_IMAGE", True),
        ),
        help="Build sandbox image automatically if missing (default: true).",
    )
    parser.add_argument(
        "--sandbox-dockerfile",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_DOCKERFILE"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_DOCKERFILE"))
        or "sandbox.Dockerfile",
        help="Path to Dockerfile used for sandbox image auto-build.",
    )
    parser.add_argument(
        "--sandbox-build-context",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_BUILD_CONTEXT"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_BUILD_CONTEXT"))
        or ".",
        help="Docker build context for sandbox image auto-build.",
    )
    parser.add_argument(
        "--sandbox-network",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_NETWORK"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_NETWORK"))
        or "bridge",
        help="Docker network mode for sandboxed runs (default: bridge).",
    )
    parser.add_argument(
        "--sandbox-cpus",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_CPUS"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CPUS"))
        or "2",
        help="Optional docker --cpus value.",
    )
    parser.add_argument(
        "--sandbox-memory",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_MEMORY"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_MEMORY"))
        or "4g",
        help="Optional docker --memory value.",
    )
    parser.add_argument(
        "--sandbox-pids-limit",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_PIDS_LIMIT"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_PIDS_LIMIT"))
        or "512",
        help="Optional docker --pids-limit value.",
    )
    parser.add_argument(
        "--sandbox-user",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_USER"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_USER")),
        help="Optional docker --user value, default is current uid:gid.",
    )
    parser.add_argument(
        "--sandbox-read-only-root",
        action=argparse.BooleanOptionalAction,
        default=env_flag(
            "LOCALIZATION_SANDBOX_READ_ONLY_ROOT",
            env_flag("LOC_REPAIR_SANDBOX_READ_ONLY_ROOT", True),
        ),
        help="Use read-only root filesystem in sandbox containers.",
    )
    parser.add_argument(
        "--sandbox-container-workspace",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_CONTAINER_WORKSPACE"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CONTAINER_WORKSPACE"))
        or DEFAULT_CONTAINER_WORKSPACE,
        help="Container path for mounted workspace.",
    )
    parser.add_argument(
        "--sandbox-container-out",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_CONTAINER_OUT"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CONTAINER_OUT"))
        or DEFAULT_CONTAINER_OUT,
        help="Container path for mounted output directory.",
    )
    parser.add_argument(
        "--sandbox-container-task-file",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_CONTAINER_TASK_FILE"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CONTAINER_TASK_FILE"))
        or DEFAULT_CONTAINER_TASK_FILE,
        help="Container path for mounted protocol task file.",
    )
    parser.add_argument(
        "--sandbox-host-path-map",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_HOST_PATH_MAP"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_HOST_PATH_MAP")),
        help=(
            "Optional comma-separated local_to_host path mappings for docker-outside-of-docker, "
            "e.g. /workspaces/issueloc-bench=/host/path/to/issueloc-bench"
        ),
    )
    parser.add_argument(
        "--sandbox-extra-env",
        default=safe_text(os.environ.get("LOCALIZATION_SANDBOX_EXTRA_ENV"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_EXTRA_ENV")),
        help="Comma-separated additional env names to pass into sandbox containers.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    args.task_file = args.task_file.resolve()
    args.dataset_root = args.dataset_root.resolve()
    args.transformed_dataset_root = args.transformed_dataset_root.resolve()
    args.runs_dir = args.runs_dir.resolve()
    if args.workspace_root is not None:
        args.workspace_root = args.workspace_root.resolve()

    if safe_text(args.sandbox_host_path_map):
        os.environ["LOCALIZATION_SANDBOX_HOST_PATH_MAP"] = safe_text(args.sandbox_host_path_map)
    if safe_text(args.sandbox_extra_env):
        os.environ["LOCALIZATION_SANDBOX_EXTRA_ENV"] = safe_text(args.sandbox_extra_env)

    sandbox_config = build_sandbox_config(args)
    if sandbox_config.enabled and args.workspace_root is None:
        args.workspace_root = args.runs_dir / ".sandbox_workspaces"

    if sandbox_config.enabled:
        sandbox_dockerfile = resolve_repo_path(args.sandbox_dockerfile, default="sandbox.Dockerfile")
        sandbox_build_context = resolve_repo_path(args.sandbox_build_context, default=".")
        ensure_sandbox_image_available(
            image=sandbox_config.image,
            dockerfile_path=sandbox_dockerfile,
            build_context=sandbox_build_context,
            auto_build=bool(args.sandbox_auto_build_image),
        )
        install_sandbox_signal_handlers()
        warn_sandbox_network_config(sandbox_config)
        print(
            f"[sandbox] mode=docker image={sandbox_config.image} "
            f"network={sandbox_config.network} read_only_root={sandbox_config.read_only_root} "
            f"host_path_map_rules={len(sandbox_config.host_path_map)}"
        )

    tasks = read_jsonl(args.task_file)
    if args.limit:
        tasks = tasks[: args.limit]

    args.runs_dir.mkdir(parents=True, exist_ok=True)

    write_mode = "w"
    recovered_results: list[dict[str, Any]] = []
    if args.resume:
        tasks, recovered_results, write_mode = prepare_resume(
            tasks,
            out_path=args.out,
            runs_dir=args.runs_dir,
        )

    results: list[dict[str, Any]] = list(recovered_results)
    out_fh = None
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_fh = args.out.open(write_mode, encoding="utf-8")
        for result in recovered_results:
            out_fh.write(json.dumps(result, ensure_ascii=True) + "\n")
        out_fh.flush()

    if recovered_results:
        print(f"[run-loc-agent] recovered completed results={len(recovered_results)}")

    try:
        if args.workers == 1:
            for idx, task in enumerate(tasks, 1):
                result = run_one(
                    task,
                    task_file=args.task_file,
                    dataset_root=args.dataset_root,
                    transformed_dataset_root=args.transformed_dataset_root,
                    runs_dir=args.runs_dir,
                    agent_cmd_template=args.agent_cmd_template,
                    timeout_s=args.timeout,
                    keep_workdir=args.keep_workdir,
                    workspace_root=args.workspace_root,
                    sandbox_config=sandbox_config,
                )
                results.append(result)
                if out_fh is not None:
                    out_fh.write(json.dumps(result, ensure_ascii=True) + "\n")
                    out_fh.flush()
                print(f"[run-loc-agent] {idx}/{len(tasks)} {result.get('instance_id')} status={result.get('status')}")
        else:
            with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [
                    pool.submit(
                        run_one,
                        task,
                        task_file=args.task_file,
                        dataset_root=args.dataset_root,
                        transformed_dataset_root=args.transformed_dataset_root,
                        runs_dir=args.runs_dir,
                        agent_cmd_template=args.agent_cmd_template,
                        timeout_s=args.timeout,
                        keep_workdir=args.keep_workdir,
                        workspace_root=args.workspace_root,
                        sandbox_config=sandbox_config,
                    )
                    for task in tasks
                ]
                completed = 0
                total = len(futures)
                for future in cf.as_completed(futures):
                    result = future.result()
                    results.append(result)
                    completed += 1
                    if out_fh is not None:
                        out_fh.write(json.dumps(result, ensure_ascii=True) + "\n")
                        out_fh.flush()
                    print(
                        f"[run-loc-agent] {completed}/{total} {result.get('instance_id')} status={result.get('status')}"
                    )
    finally:
        if out_fh is not None:
            out_fh.close()

    print(f"[run-loc-agent] finished instances={len(results)} runs_dir={args.runs_dir} out_mode={write_mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
