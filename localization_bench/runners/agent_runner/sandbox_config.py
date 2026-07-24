from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from ...common import safe_text

from .models import (
    DEFAULT_CONTAINER_OUT,
    DEFAULT_CONTAINER_TASK_FILE,
    DEFAULT_CONTAINER_WORKSPACE,
    REPO_ROOT,
    SandboxConfig,
)
from .parsing import parse_optional_float, parse_optional_int


def normalize_prefix(path_text: str) -> str:
    if path_text == "/":
        return "/"
    return path_text.rstrip("/")


def parse_host_path_map(raw: str) -> list[tuple[str, str]]:
    text = safe_text(raw)
    if not text:
        return []

    pairs: list[tuple[str, str]] = []
    for chunk in text.split(","):
        rule = safe_text(chunk)
        if not rule:
            continue
        if "=" not in rule:
            raise ValueError(f"invalid host path map rule: {rule}")
        local_prefix, host_prefix = rule.split("=", 1)
        local_norm = normalize_prefix(safe_text(local_prefix))
        host_norm = normalize_prefix(safe_text(host_prefix))
        if not local_norm or not host_norm:
            raise ValueError(f"invalid host path map rule: {rule}")
        pairs.append((local_norm, host_norm))

    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def default_sandbox_user() -> Optional[str]:
    try:
        uid = os.getuid()
        gid = os.getgid()
        return f"{uid}:{gid}"
    except AttributeError:
        return None


def build_sandbox_config(args: argparse.Namespace) -> SandboxConfig:
    mode = safe_text(args.sandbox_mode).lower()
    if mode in {"", "off", "none", "disabled"}:
        return SandboxConfig(
            enabled=False,
            image="",
            network="none",
            cpus=None,
            memory=None,
            pids_limit=None,
            user=None,
            read_only_root=False,
            container_workspace=DEFAULT_CONTAINER_WORKSPACE,
            container_out=DEFAULT_CONTAINER_OUT,
            container_task_file=DEFAULT_CONTAINER_TASK_FILE,
            host_path_map=[],
        )
    if mode != "docker":
        raise ValueError(f"unsupported --sandbox-mode: {args.sandbox_mode}")

    image = safe_text(args.sandbox_image)
    if not image:
        raise ValueError("--sandbox-mode docker requires --sandbox-image")

    return SandboxConfig(
        enabled=True,
        image=image,
        network=safe_text(args.sandbox_network) or "bridge",
        cpus=parse_optional_float(str(args.sandbox_cpus)),
        memory=safe_text(args.sandbox_memory) or None,
        pids_limit=parse_optional_int(str(args.sandbox_pids_limit)),
        user=safe_text(args.sandbox_user) or default_sandbox_user(),
        read_only_root=bool(args.sandbox_read_only_root),
        container_workspace=safe_text(args.sandbox_container_workspace) or DEFAULT_CONTAINER_WORKSPACE,
        container_out=safe_text(args.sandbox_container_out) or DEFAULT_CONTAINER_OUT,
        container_task_file=safe_text(args.sandbox_container_task_file) or DEFAULT_CONTAINER_TASK_FILE,
        host_path_map=parse_host_path_map(safe_text(args.sandbox_host_path_map)),
    )


def resolve_repo_path(path_text: str, *, default: str) -> Path:
    candidate = Path(safe_text(path_text) or default)
    if not candidate.is_absolute():
        repo_candidate = (REPO_ROOT / candidate).resolve()
        if repo_candidate.exists():
            return repo_candidate
        candidate = (Path.cwd() / candidate).resolve()
    return candidate


def warn_sandbox_network_config(config: SandboxConfig) -> None:
    if not config.enabled:
        return
    if safe_text(config.network).lower() != "none":
        return

    endpoint_vars = (
        "LLM_BASE_URL",
        "OPENAI_BASE_URL",
        "LOCALIZATION_BASE_URL",
        "REPAIR_BASE_URL",
    )
    configured = [name for name in endpoint_vars if safe_text(os.environ.get(name))]
    if not configured:
        return
    joined = ",".join(configured)
    print(
        "[sandbox] warning: sandbox network is 'none', which blocks outbound model/API calls "
        f"({joined} configured). Use --sandbox-network bridge/host to enable connectivity."
    )
