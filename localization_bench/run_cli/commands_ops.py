from __future__ import annotations

import argparse

from .constants import SNAPSHOT_BUILDER_MODULE
from .process import python_module_cmd, run_command


def cmd_build_issueloc_bench_dataset(args: argparse.Namespace) -> int:
    cmd = python_module_cmd(
        SNAPSHOT_BUILDER_MODULE,
        [
            "--out-root",
            args.manifest_root,
            "--dataset-root",
            args.dataset_root,
            "--splits",
            args.splits,
            "--git-cache-root",
            args.git_cache_root,
            "--workers",
            str(args.workers),
            "--git-timeout",
            str(args.git_timeout),
        ],
    )
    if args.clean_target:
        cmd.append("--clean-target")
    if args.overwrite:
        cmd.append("--overwrite")
    if args.show_warn:
        cmd.append("--show-warn")
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    if args.dry_run:
        cmd.append("--dry-run")
    return run_command(cmd)
