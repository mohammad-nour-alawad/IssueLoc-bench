from __future__ import annotations

import argparse
import os

from ..common import DEFAULT_AGENT_WORKERS
from .commands import (
    cmd_build_issueloc_bench_dataset,
    cmd_eval,
    cmd_eval_agent,
    cmd_eval_agent_all,
    cmd_run_mini_agent,
    cmd_run_mini_agent_all,
)
from .constants import (
    DEFAULT_ISSUELOC_BENCH_DATASET_ROOT,
    DEFAULT_MANIFEST_ROOT,
    DEFAULT_MINI_CMD_TEMPLATE,
    DEFAULT_OUT_ROOT,
    DEFAULT_RUNTIME_TRANSFORMED_DATASET_ROOT,
    SUPPORTED_SPLITS,
)
from .sandbox_args import add_sandbox_flags


def _add_split_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--split",
        choices=SUPPORTED_SPLITS,
        default="test",
    )


def add_eval_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_eval = sub.add_parser("eval", help="Evaluate localization predictions")
    _add_split_arg(p_eval)
    p_eval.add_argument("--task-file", default=None)
    p_eval.add_argument("--labels", default=None)
    p_eval.add_argument("--predictions", default=None)
    p_eval.add_argument("--runs-dir", default=None)
    p_eval.add_argument("--out", default=None)
    p_eval.set_defaults(func=cmd_eval)


def _add_agent_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", default=str(DEFAULT_ISSUELOC_BENCH_DATASET_ROOT))
    parser.add_argument("--transformed-dataset-root", default=DEFAULT_RUNTIME_TRANSFORMED_DATASET_ROOT)
    parser.add_argument("--manifest-root", default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--runs-base", default=None)
    parser.add_argument("--mini-cmd-template", default=DEFAULT_MINI_CMD_TEMPLATE)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--workers", type=int, default=DEFAULT_AGENT_WORKERS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-workdir", action="store_true")
    add_sandbox_flags(parser)


def add_agent_run_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_run_agent_all = sub.add_parser("run-mini-agent-all", help="Run mini agent localization on all supported splits")
    _add_agent_run_args(p_run_agent_all)
    p_run_agent_all.set_defaults(func=cmd_run_mini_agent_all)

    p_run_agent = sub.add_parser("run-mini-agent", help="Run mini agent localization on one split")
    _add_split_arg(p_run_agent)
    _add_agent_run_args(p_run_agent)
    p_run_agent.set_defaults(func=cmd_run_mini_agent)


def add_agent_eval_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_eval_agent_all = sub.add_parser("eval-agent-all", help="Evaluate agent localization runs on all supported splits")
    p_eval_agent_all.add_argument("--manifest-root", default=DEFAULT_MANIFEST_ROOT)
    p_eval_agent_all.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p_eval_agent_all.add_argument("--runs-base", default=None)
    p_eval_agent_all.set_defaults(func=cmd_eval_agent_all)

    p_eval_agent = sub.add_parser("eval-agent", help="Evaluate agent localization runs on one split")
    _add_split_arg(p_eval_agent)
    p_eval_agent.add_argument("--manifest-root", default=DEFAULT_MANIFEST_ROOT)
    p_eval_agent.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p_eval_agent.add_argument("--runs-base", default=None)
    p_eval_agent.set_defaults(func=cmd_eval_agent)


def add_dataset_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_build_dataset = sub.add_parser(
        "build-issueloc-bench-dataset",
        help="Build split-scoped issueloc-bench-dataset artifacts from issueloc_bench_manifest labels",
    )
    p_build_dataset.add_argument("--manifest-root", default=DEFAULT_MANIFEST_ROOT)
    p_build_dataset.add_argument("--out-root", dest="manifest_root", help=argparse.SUPPRESS)
    p_build_dataset.add_argument("--dataset-root", default=str(DEFAULT_ISSUELOC_BENCH_DATASET_ROOT))
    p_build_dataset.add_argument("--splits", default="test,transformed_swe_bench")
    p_build_dataset.add_argument("--git-cache-root", default="localization_bench/.repos_cache")
    p_build_dataset.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p_build_dataset.add_argument("--git-timeout", type=int, default=600)
    p_build_dataset.add_argument("--clean-target", action="store_true")
    p_build_dataset.add_argument("--overwrite", action="store_true")
    p_build_dataset.add_argument("--show-warn", action="store_true")
    p_build_dataset.add_argument("--limit", type=int, default=None)
    p_build_dataset.add_argument("--dry-run", action="store_true")
    p_build_dataset.set_defaults(func=cmd_build_issueloc_bench_dataset)
