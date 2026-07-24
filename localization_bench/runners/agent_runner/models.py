from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

DEFAULT_CONTAINER_WORKSPACE = "/sandbox/workspace"
DEFAULT_CONTAINER_OUT = "/sandbox/out"
DEFAULT_CONTAINER_TASK_FILE = "/sandbox/task/task.jsonl"
REPO_ROOT = Path(__file__).resolve().parents[3]

SANDBOX_ENV_PREFIX_ALLOWLIST = (
    "OPENAI_",
    "LOCALIZATION_",
    "LLM_",
    "MSWEA_",
    "SWEBENCH_",
)
SANDBOX_ENV_EXACT_ALLOWLIST = {
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONUNBUFFERED",
}
SANDBOX_DOCKER_LABEL_KEY = "issuelocbench.sandbox"
SANDBOX_DOCKER_LABEL_VALUE = "1"


@dataclass(frozen=True)
class SandboxConfig:
    enabled: bool
    image: str
    network: str
    cpus: Optional[float]
    memory: Optional[str]
    pids_limit: Optional[int]
    user: Optional[str]
    read_only_root: bool
    container_workspace: str
    container_out: str
    container_task_file: str
    host_path_map: list[Tuple[str, str]]


@dataclass(frozen=True)
class SandboxMounts:
    workspace_host: Path
    out_dir_host: Path
    task_file_host: Path
    repo_root_host: Path
    workspace_container: str
    out_dir_container: str
    task_file_container: str


@dataclass(frozen=True)
class SandboxRunSpec:
    config: SandboxConfig
    mounts: SandboxMounts
    instance_id: str
    stage: str
