from __future__ import annotations

import argparse
import os
import shlex
import sys

from .constants import EVALUATE_MODULE, MINI_ADAPTER, RUN_AGENT_MODULE, SUPPORTED_SPLITS
from .process import json_quoted, python_module_cmd, run_command


def run_mini_agent_split(
    *,
    split: str,
    dataset_root: str,
    transformed_dataset_root: str,
    manifest_root: str,
    runs_base: str,
    mini_cmd_template: str,
    timeout: int,
    workers: int,
    limit: int | None,
    resume: bool,
    keep_workdir: bool,
    workspace_root: str | None,
    sandbox_mode: str,
    sandbox_image: str | None,
    sandbox_auto_build_image: bool,
    sandbox_dockerfile: str,
    sandbox_build_context: str,
    sandbox_network: str,
    sandbox_cpus: str,
    sandbox_memory: str,
    sandbox_pids_limit: str,
    sandbox_user: str | None,
    sandbox_read_only_root: bool,
    sandbox_container_workspace: str,
    sandbox_container_out: str,
    sandbox_container_task_file: str,
    sandbox_host_path_map: str | None,
    sandbox_extra_env: str | None,
) -> int:
    task_file = f"{manifest_root}/tasks/{split}.jsonl"
    runs_dir = f"{runs_base}/{split}"

    mini_cmd_template_for_outer = mini_cmd_template.replace("{", "{{").replace("}", "}}")
    python_exe = shlex.quote(sys.executable)
    adapter_script = shlex.quote(str(MINI_ADAPTER))
    adapter_cmd_template = (
        f"{python_exe} {adapter_script} "
        '--task-file "{task_file}" '
        '--instance-id "{instance_id}" '
        '--workspace "{workspace}" '
        '--trace-file "{trace_file}" '
        '--prediction-file "{prediction_file}" '
        f"--mini-cmd-template {json_quoted(mini_cmd_template_for_outer)}"
    )

    cmd = python_module_cmd(
        RUN_AGENT_MODULE,
        [
            "--task-file",
            task_file,
            "--dataset-root",
            dataset_root,
            "--transformed-dataset-root",
            transformed_dataset_root,
            "--runs-dir",
            runs_dir,
            "--agent-cmd-template",
            adapter_cmd_template,
            "--timeout",
            str(timeout),
            "--workers",
            str(workers),
        ],
    )
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    if resume:
        cmd.append("--resume")
    if keep_workdir:
        cmd.append("--keep-workdir")
    if workspace_root:
        cmd.extend(["--workspace-root", workspace_root])
    cmd.extend(["--sandbox-mode", sandbox_mode])
    if sandbox_image:
        cmd.extend(["--sandbox-image", sandbox_image])
    cmd.append("--sandbox-auto-build-image" if sandbox_auto_build_image else "--no-sandbox-auto-build-image")
    cmd.extend(["--sandbox-dockerfile", sandbox_dockerfile])
    cmd.extend(["--sandbox-build-context", sandbox_build_context])
    cmd.extend(["--sandbox-network", sandbox_network])
    cmd.extend(["--sandbox-cpus", sandbox_cpus])
    cmd.extend(["--sandbox-memory", sandbox_memory])
    cmd.extend(["--sandbox-pids-limit", sandbox_pids_limit])
    if sandbox_user:
        cmd.extend(["--sandbox-user", sandbox_user])
    cmd.append("--sandbox-read-only-root" if sandbox_read_only_root else "--no-sandbox-read-only-root")
    cmd.extend(["--sandbox-container-workspace", sandbox_container_workspace])
    cmd.extend(["--sandbox-container-out", sandbox_container_out])
    cmd.extend(["--sandbox-container-task-file", sandbox_container_task_file])
    if sandbox_host_path_map:
        cmd.extend(["--sandbox-host-path-map", sandbox_host_path_map])
    if sandbox_extra_env:
        cmd.extend(["--sandbox-extra-env", sandbox_extra_env])

    print(f"[run-loc-mini] split={split} manifest_task_file={task_file} runs_dir={runs_dir}")
    return run_command(cmd)


def _require_mini_model_env() -> bool:
    if os.environ.get("MSWEA_MODEL_NAME") or os.environ.get("LLM_MODEL"):
        return True
    print("[error] MSWEA_MODEL_NAME or LLM_MODEL must be set in .env or shell environment.")
    return False


def cmd_run_mini_agent_all(args: argparse.Namespace) -> int:
    if not _require_mini_model_env():
        return 2

    runs_base = args.runs_base or f"{args.out_root}/runs/mini_agent_localization"
    for split in SUPPORTED_SPLITS:
        rc = run_mini_agent_split(
            split=split,
            dataset_root=args.dataset_root,
            transformed_dataset_root=args.transformed_dataset_root,
            manifest_root=args.manifest_root,
            runs_base=runs_base,
            mini_cmd_template=args.mini_cmd_template,
            timeout=args.timeout,
            workers=args.workers,
            limit=args.limit,
            resume=args.resume,
            keep_workdir=args.keep_workdir,
            workspace_root=args.workspace_root,
            sandbox_mode=args.sandbox_mode,
            sandbox_image=args.sandbox_image,
            sandbox_auto_build_image=args.sandbox_auto_build_image,
            sandbox_dockerfile=args.sandbox_dockerfile,
            sandbox_build_context=args.sandbox_build_context,
            sandbox_network=args.sandbox_network,
            sandbox_cpus=args.sandbox_cpus,
            sandbox_memory=args.sandbox_memory,
            sandbox_pids_limit=args.sandbox_pids_limit,
            sandbox_user=args.sandbox_user,
            sandbox_read_only_root=args.sandbox_read_only_root,
            sandbox_container_workspace=args.sandbox_container_workspace,
            sandbox_container_out=args.sandbox_container_out,
            sandbox_container_task_file=args.sandbox_container_task_file,
            sandbox_host_path_map=args.sandbox_host_path_map,
            sandbox_extra_env=args.sandbox_extra_env,
        )
        if rc != 0:
            return rc
    return 0


def cmd_run_mini_agent(args: argparse.Namespace) -> int:
    if not _require_mini_model_env():
        return 2

    runs_base = args.runs_base or f"{args.out_root}/runs/mini_agent_localization"
    return run_mini_agent_split(
        split=args.split,
        dataset_root=args.dataset_root,
        transformed_dataset_root=args.transformed_dataset_root,
        manifest_root=args.manifest_root,
        runs_base=runs_base,
        mini_cmd_template=args.mini_cmd_template,
        timeout=args.timeout,
        workers=args.workers,
        limit=args.limit,
        resume=args.resume,
        keep_workdir=args.keep_workdir,
        workspace_root=args.workspace_root,
        sandbox_mode=args.sandbox_mode,
        sandbox_image=args.sandbox_image,
        sandbox_auto_build_image=args.sandbox_auto_build_image,
        sandbox_dockerfile=args.sandbox_dockerfile,
        sandbox_build_context=args.sandbox_build_context,
        sandbox_network=args.sandbox_network,
        sandbox_cpus=args.sandbox_cpus,
        sandbox_memory=args.sandbox_memory,
        sandbox_pids_limit=args.sandbox_pids_limit,
        sandbox_user=args.sandbox_user,
        sandbox_read_only_root=args.sandbox_read_only_root,
        sandbox_container_workspace=args.sandbox_container_workspace,
        sandbox_container_out=args.sandbox_container_out,
        sandbox_container_task_file=args.sandbox_container_task_file,
        sandbox_host_path_map=args.sandbox_host_path_map,
        sandbox_extra_env=args.sandbox_extra_env,
    )


def cmd_eval_agent_all(args: argparse.Namespace) -> int:
    runs_base = args.runs_base or f"{args.out_root}/runs/mini_agent_localization"
    for split in SUPPORTED_SPLITS:
        labels = f"{args.manifest_root}/labels/{split}.jsonl"
        task_file = f"{args.manifest_root}/tasks/{split}.jsonl"
        runs_dir = f"{runs_base}/{split}"
        out_json = f"{runs_base}/{split}.eval.json"

        cmd = python_module_cmd(
            EVALUATE_MODULE,
            [
                "--task-file",
                task_file,
                "--labels",
                labels,
                "--runs-dir",
                runs_dir,
                "--out",
                out_json,
            ],
        )
        print(f"[eval-loc-agent] split={split} labels={labels} runs_dir={runs_dir}")
        rc = run_command(cmd)
        if rc != 0:
            return rc
    return 0


def cmd_eval_agent(args: argparse.Namespace) -> int:
    runs_base = args.runs_base or f"{args.out_root}/runs/mini_agent_localization"
    labels = f"{args.manifest_root}/labels/{args.split}.jsonl"
    task_file = f"{args.manifest_root}/tasks/{args.split}.jsonl"
    runs_dir = f"{runs_base}/{args.split}"
    out_json = f"{runs_base}/{args.split}.eval.json"

    cmd = python_module_cmd(
        EVALUATE_MODULE,
        [
            "--task-file",
            task_file,
            "--labels",
            labels,
            "--runs-dir",
            runs_dir,
            "--out",
            out_json,
        ],
    )
    print(f"[eval-loc-agent] split={args.split} labels={labels} runs_dir={runs_dir}")
    return run_command(cmd)
