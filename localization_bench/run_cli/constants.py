from __future__ import annotations

from pathlib import Path

from ..dataset_layout import (
    DEFAULT_ISSUELOC_BENCH_DATASET_ROOT,
    DEFAULT_ISSUELOC_BENCH_TRANSFORMED_DATASET_ROOT,
    SUPPORTED_SPLITS,
)

THIS_FILE = Path(__file__).resolve()
LOCALIZATION_DIR = THIS_FILE.parents[1]
REPO_ROOT = THIS_FILE.parents[2]

RUN_AGENT_MODULE = "localization_bench.runners.agent_runner.cli"
EVALUATE_MODULE = "localization_bench.localization_eval.cli"
MINI_ADAPTER_MODULE = "localization_bench.adapters.mini_swe_agent_adapter.cli"
SNAPSHOT_BUILDER_MODULE = "localization_bench.snapshot_builders.build_issueloc_bench_dataset"

RUN_AGENT = LOCALIZATION_DIR / "scripts" / "run_agent.py"
EVALUATE = LOCALIZATION_DIR / "evaluate.py"
MINI_ADAPTER = LOCALIZATION_DIR / "adapters" / "mini_localization_agent_runner.py"
SNAPSHOT_BUILDER = LOCALIZATION_DIR / "snapshot_builders" / "build_issueloc_bench_dataset.py"

DEFAULT_MINI_CMD_TEMPLATE = (
    'cd "{workspace}" && mini --exit-immediately -y '
    '-c {q_mini_config_path} '
    '-t {q_agent_prompt} '
    '-m "${MSWEA_MODEL_NAME:-$LLM_MODEL}"'
)
DEFAULT_RUNTIME_TRANSFORMED_DATASET_ROOT = str(DEFAULT_ISSUELOC_BENCH_TRANSFORMED_DATASET_ROOT)
DEFAULT_MANIFEST_ROOT = "issueloc_bench_manifest"
DEFAULT_OUT_ROOT = "localization_bench/out"

__all__ = [
    "DEFAULT_ISSUELOC_BENCH_DATASET_ROOT",
    "DEFAULT_MANIFEST_ROOT",
    "DEFAULT_MINI_CMD_TEMPLATE",
    "DEFAULT_OUT_ROOT",
    "DEFAULT_RUNTIME_TRANSFORMED_DATASET_ROOT",
    "EVALUATE",
    "EVALUATE_MODULE",
    "LOCALIZATION_DIR",
    "MINI_ADAPTER",
    "MINI_ADAPTER_MODULE",
    "REPO_ROOT",
    "RUN_AGENT",
    "RUN_AGENT_MODULE",
    "SNAPSHOT_BUILDER",
    "SNAPSHOT_BUILDER_MODULE",
    "SUPPORTED_SPLITS",
]
