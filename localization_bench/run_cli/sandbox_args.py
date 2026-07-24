from __future__ import annotations

import argparse

from .env_utils import env_flag, first_env


def add_sandbox_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace-root",
        default=first_env("LOCALIZATION_WORKSPACE_ROOT", "LOC_REPAIR_WORKSPACE_ROOT") or None,
        help="Optional host root for per-instance temp workspaces.",
    )
    parser.add_argument(
        "--sandbox-mode",
        choices=["off", "docker"],
        default=first_env("LOCALIZATION_SANDBOX_MODE", "LOC_REPAIR_SANDBOX_MODE", default="off"),
        help="Execution sandbox for localization runs.",
    )
    parser.add_argument(
        "--sandbox-image",
        default=first_env("LOCALIZATION_SANDBOX_IMAGE", "LOC_REPAIR_SANDBOX_IMAGE") or None,
        help="Container image when --sandbox-mode=docker.",
    )
    parser.add_argument(
        "--sandbox-auto-build-image",
        action=argparse.BooleanOptionalAction,
        default=env_flag(
            "LOCALIZATION_SANDBOX_AUTO_BUILD_IMAGE",
            "LOC_REPAIR_SANDBOX_AUTO_BUILD_IMAGE",
            True,
        ),
        help="Build sandbox image automatically when missing.",
    )
    parser.add_argument(
        "--sandbox-dockerfile",
        default=first_env(
            "LOCALIZATION_SANDBOX_DOCKERFILE",
            "LOC_REPAIR_SANDBOX_DOCKERFILE",
            default="sandbox.Dockerfile",
        ),
        help="Dockerfile path used for sandbox image auto-build.",
    )
    parser.add_argument(
        "--sandbox-build-context",
        default=first_env(
            "LOCALIZATION_SANDBOX_BUILD_CONTEXT",
            "LOC_REPAIR_SANDBOX_BUILD_CONTEXT",
            default=".",
        ),
        help="Build context path used for sandbox image auto-build.",
    )
    parser.add_argument(
        "--sandbox-network",
        default=first_env("LOCALIZATION_SANDBOX_NETWORK", "LOC_REPAIR_SANDBOX_NETWORK", default="bridge"),
        help="Docker network mode for sandboxed runs.",
    )
    parser.add_argument(
        "--sandbox-cpus",
        default=first_env("LOCALIZATION_SANDBOX_CPUS", "LOC_REPAIR_SANDBOX_CPUS", default="2"),
        help="Optional docker --cpus value.",
    )
    parser.add_argument(
        "--sandbox-memory",
        default=first_env("LOCALIZATION_SANDBOX_MEMORY", "LOC_REPAIR_SANDBOX_MEMORY", default="4g"),
        help="Optional docker --memory value.",
    )
    parser.add_argument(
        "--sandbox-pids-limit",
        default=first_env("LOCALIZATION_SANDBOX_PIDS_LIMIT", "LOC_REPAIR_SANDBOX_PIDS_LIMIT", default="512"),
        help="Optional docker --pids-limit value.",
    )
    parser.add_argument(
        "--sandbox-user",
        default=first_env("LOCALIZATION_SANDBOX_USER", "LOC_REPAIR_SANDBOX_USER") or None,
        help="Optional docker --user value.",
    )
    parser.add_argument(
        "--sandbox-read-only-root",
        action=argparse.BooleanOptionalAction,
        default=env_flag("LOCALIZATION_SANDBOX_READ_ONLY_ROOT", "LOC_REPAIR_SANDBOX_READ_ONLY_ROOT", True),
        help="Use read-only root filesystem in sandbox containers.",
    )
    parser.add_argument(
        "--sandbox-container-workspace",
        default=first_env(
            "LOCALIZATION_SANDBOX_CONTAINER_WORKSPACE",
            "LOC_REPAIR_SANDBOX_CONTAINER_WORKSPACE",
            default="/sandbox/workspace",
        ),
        help="Container path for mounted workspace.",
    )
    parser.add_argument(
        "--sandbox-container-out",
        default=first_env(
            "LOCALIZATION_SANDBOX_CONTAINER_OUT",
            "LOC_REPAIR_SANDBOX_CONTAINER_OUT",
            default="/sandbox/out",
        ),
        help="Container path for mounted output directory.",
    )
    parser.add_argument(
        "--sandbox-container-task-file",
        default=first_env(
            "LOCALIZATION_SANDBOX_CONTAINER_TASK_FILE",
            "LOC_REPAIR_SANDBOX_CONTAINER_TASK_FILE",
            default="/sandbox/task/task.jsonl",
        ),
        help="Container path for mounted task file.",
    )
    parser.add_argument(
        "--sandbox-host-path-map",
        default=first_env("LOCALIZATION_SANDBOX_HOST_PATH_MAP", "LOC_REPAIR_SANDBOX_HOST_PATH_MAP") or None,
        help="Optional comma-separated local=host path mapping for docker-outside-of-docker.",
    )
    parser.add_argument(
        "--sandbox-extra-env",
        default=first_env("LOCALIZATION_SANDBOX_EXTRA_ENV", "LOC_REPAIR_SANDBOX_EXTRA_ENV") or None,
        help="Comma-separated additional env names forwarded into sandbox containers.",
    )
