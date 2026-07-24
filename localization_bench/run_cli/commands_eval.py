from __future__ import annotations

import argparse

from .constants import DEFAULT_MANIFEST_ROOT, EVALUATE_MODULE
from .process import python_module_cmd, run_command


def _split(args: argparse.Namespace) -> str:
    return str(getattr(args, "split", None) or "test")


def _eval_cmd(args: argparse.Namespace) -> list[str]:
    split = _split(args)
    task_file = args.task_file or f"{DEFAULT_MANIFEST_ROOT}/tasks/{split}.jsonl"
    labels = args.labels or f"{DEFAULT_MANIFEST_ROOT}/labels/{split}.jsonl"
    cmd = python_module_cmd(
        EVALUATE_MODULE,
        [
            "--task-file",
            task_file,
            "--labels",
            labels,
        ],
    )
    if args.predictions:
        cmd.extend(["--predictions", args.predictions])
    if args.runs_dir:
        cmd.extend(["--runs-dir", args.runs_dir])
    if args.out:
        cmd.extend(["--out", args.out])
    return cmd


def cmd_eval(args: argparse.Namespace) -> int:
    return run_command(_eval_cmd(args))
