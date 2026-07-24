from __future__ import annotations

import os
import re
import subprocess
import uuid
from pathlib import Path

from ...common import safe_text

from .models import (
    REPO_ROOT,
    SANDBOX_DOCKER_LABEL_KEY,
    SANDBOX_DOCKER_LABEL_VALUE,
    SANDBOX_ENV_EXACT_ALLOWLIST,
    SANDBOX_ENV_PREFIX_ALLOWLIST,
    SandboxConfig,
    SandboxMounts,
    SandboxRunSpec,
)
from .parsing import parse_csv_set


def ensure_sandbox_image_available(
    *,
    image: str,
    dockerfile_path: Path,
    build_context: Path,
    auto_build: bool,
) -> None:
    try:
        inspect = subprocess.run(
            ["docker", "image", "inspect", image],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
    except FileNotFoundError as exc:
        raise ValueError("docker is not available on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("timed out while checking sandbox docker image") from exc

    if inspect.returncode == 0:
        return

    if not auto_build:
        raise ValueError(
            f"sandbox image not found: {image}. "
            f"Build it with: docker build -f {dockerfile_path} -t {image} {build_context}"
        )

    if not dockerfile_path.exists():
        raise ValueError(f"sandbox dockerfile not found: {dockerfile_path}")
    if not build_context.exists() or not build_context.is_dir():
        raise ValueError(f"sandbox build context not found: {build_context}")

    build_cmd = ["docker", "build", "-f", str(dockerfile_path), "-t", image, str(build_context)]
    try:
        dockerfile_label = dockerfile_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        dockerfile_label = str(dockerfile_path)
    try:
        context_label = build_context.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        context_label = str(build_context)

    print(
        f"[sandbox] docker image '{image}' not found; building from "
        f"{dockerfile_label} (context: {context_label})"
    )
    try:
        build_proc = subprocess.run(build_cmd, check=False)
    except FileNotFoundError as exc:
        raise ValueError("docker is not available on PATH") from exc

    if build_proc.returncode != 0:
        raise ValueError(f"failed to build sandbox image '{image}' (exit {build_proc.returncode})")


def build_sandbox_mounts(
    *,
    config: SandboxConfig,
    workspace: Path,
    out_dir: Path,
    task_file: Path,
) -> SandboxMounts:
    return SandboxMounts(
        workspace_host=workspace.resolve(),
        out_dir_host=out_dir.resolve(),
        task_file_host=task_file.resolve(),
        repo_root_host=REPO_ROOT.resolve(),
        workspace_container=config.container_workspace,
        out_dir_container=config.container_out,
        task_file_container=config.container_task_file,
    )


def map_host_path_to_container(path: Path, mounts: SandboxMounts) -> str:
    resolved = path.resolve()
    if resolved == mounts.workspace_host or resolved.is_relative_to(mounts.workspace_host):
        rel = resolved.relative_to(mounts.workspace_host)
        return str(Path(mounts.workspace_container) / rel)
    if resolved == mounts.out_dir_host or resolved.is_relative_to(mounts.out_dir_host):
        rel = resolved.relative_to(mounts.out_dir_host)
        return str(Path(mounts.out_dir_container) / rel)
    if resolved == mounts.task_file_host:
        return mounts.task_file_container
    return str(path)


def safe_container_name(value: str) -> str:
    text = safe_text(value).lower()
    if not text:
        return "task"

    normalized = re.sub(r"[^a-z0-9_.-]+", "-", text)
    normalized = normalized.strip("-._")
    if not normalized:
        return "task"
    return normalized[:40]


def sandbox_extra_env_names() -> set[str]:
    return parse_csv_set(
        safe_text(os.environ.get("LOCALIZATION_SANDBOX_EXTRA_ENV"))
        or safe_text(os.environ.get("LOC_REPAIR_SANDBOX_EXTRA_ENV"))
    )


def filter_sandbox_env(env: dict[str, str]) -> dict[str, str]:
    extra_allow = sandbox_extra_env_names()
    filtered: dict[str, str] = {}
    for key, value in env.items():
        if key in SANDBOX_ENV_EXACT_ALLOWLIST or key in extra_allow:
            filtered[key] = value
            continue
        if any(key.startswith(prefix) for prefix in SANDBOX_ENV_PREFIX_ALLOWLIST):
            filtered[key] = value
    return filtered


def needs_repo_root_mount(cmd: str, env: dict[str, str], repo_root: Path) -> bool:
    repo_text = str(repo_root)
    if repo_text and repo_text in cmd:
        return True
    for value in env.values():
        if repo_text and repo_text in safe_text(value):
            return True
    return False


def path_for_docker_daemon(path: Path, host_path_map: list[tuple[str, str]]) -> str:
    resolved = str(path.resolve())
    for local_prefix, host_prefix in host_path_map:
        if resolved == local_prefix:
            return host_prefix
        if resolved.startswith(local_prefix + "/"):
            return host_prefix + resolved[len(local_prefix) :]
    return resolved


def build_docker_exec_argv(cmd: str, env: dict[str, str], sandbox: SandboxRunSpec) -> tuple[list[str], str]:
    short_iid = safe_container_name(sandbox.instance_id)
    container_name = f"issuelocbench-{sandbox.stage}-{short_iid}-{uuid.uuid4().hex[:8]}"

    mounts = sandbox.mounts
    config = sandbox.config
    container_env = filter_sandbox_env(env)
    sandbox_home = str(Path(mounts.workspace_container) / ".sandbox_home")
    container_env["HOME"] = sandbox_home
    container_env["XDG_CONFIG_HOME"] = str(Path(sandbox_home) / ".config")
    container_env["XDG_CACHE_HOME"] = str(Path(sandbox_home) / ".cache")
    try:
        (mounts.workspace_host / ".sandbox_home").mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    workspace_src = path_for_docker_daemon(mounts.workspace_host, config.host_path_map)
    out_src = path_for_docker_daemon(mounts.out_dir_host, config.host_path_map)
    task_file_src = path_for_docker_daemon(mounts.task_file_host, config.host_path_map)
    repo_root_src = path_for_docker_daemon(mounts.repo_root_host, config.host_path_map)
    argv = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--init",
        "--interactive",
        "--network",
        config.network,
        "--ipc",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--label",
        f"{SANDBOX_DOCKER_LABEL_KEY}={SANDBOX_DOCKER_LABEL_VALUE}",
        "--label",
        f"issuelocbench.stage={sandbox.stage}",
        "--label",
        f"issuelocbench.instance={short_iid}",
        "--label",
        f"issuelocbench.parent_pid={os.getpid()}",
        "--mount",
        f"type=bind,src={workspace_src},dst={mounts.workspace_container}",
        "--mount",
        f"type=bind,src={out_src},dst={mounts.out_dir_container}",
        "--mount",
        f"type=bind,src={task_file_src},dst={mounts.task_file_container},readonly",
        "--workdir",
        mounts.workspace_container,
    ]
    if needs_repo_root_mount(cmd, container_env, mounts.repo_root_host):
        argv.extend(
            [
                "--mount",
                f"type=bind,src={repo_root_src},dst={mounts.repo_root_host},readonly",
            ]
        )
    if config.user:
        argv.extend(["--user", config.user])
    if config.read_only_root:
        argv.append("--read-only")
        argv.extend(["--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=1024m"])
        argv.extend(["--tmpfs", "/run:rw,noexec,nosuid,nodev,size=16m"])
    if config.pids_limit is not None:
        argv.extend(["--pids-limit", str(config.pids_limit)])
    if config.memory:
        argv.extend(["--memory", config.memory])
    if config.cpus is not None:
        argv.extend(["--cpus", str(config.cpus)])

    for key, value in container_env.items():
        if key:
            argv.extend(["--env", f"{key}={value}"])

    argv.extend([config.image, "bash", "-lc", cmd])
    return argv, container_name
