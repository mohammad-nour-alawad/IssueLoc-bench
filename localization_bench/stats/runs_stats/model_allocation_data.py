#!/usr/bin/env python3
"""Aggregate-data loader for the paper's API-cost trade-off figure."""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_CSV = REPO_ROOT / "localization_bench/out/reports/exports/run_summary_md_ignored_full.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "localization_bench/out/reports/figs"

DEFAULT_PROVIDER = "mini_agent"
DEFAULT_SPLIT = "transformed_swe_bench"
DEFAULT_ISSUE_MODE = "title_body"
DEFAULT_BASELINE_MODEL = "glm47"

F1_COLUMN = "metrics.f1"
HIT3_COLUMN = "metrics.hit_at_3"
INPUT_TOKENS_COLUMN = "metrics.avg_input_tokens"
OUTPUT_TOKENS_COLUMN = "metrics.avg_output_tokens"

# Public API-equivalent pricing assumptions in USD per 1M tokens. The benchmark
# runs were served locally, so these are estimates rather than invoice data.
MODEL_TOKEN_PRICES_USD_PER_M: dict[str, tuple[float, float]] = {
    "glm47": (0.06, 0.40),
    "gemma-4-E4B-it": (0.06, 0.20),
    "Qwen3-30B-A3B-Instruct-2507": (0.20, 1.07),
    "Qwen3-Coder-30B-A3B-Instruct": (0.323, 1.291),
    "Qwen3-4B-Instruct-2507": (0.07, 0.28),
}

EXCLUDED_MODELS: frozenset[str] = frozenset()
MODEL_ORDER = (
    "gemma-4-E4B-it",
    "Qwen3-30B-A3B-Instruct-2507",
    "Qwen3-Coder-30B-A3B-Instruct",
    "Qwen3-4B-Instruct-2507",
)

RUN_ID_TS_RE = re.compile(r"(\d{8}T\d{6}Z)$")


@dataclass(frozen=True)
class AllocationConfig:
    input_csv: Path = DEFAULT_INPUT_CSV
    out_dir: Path = DEFAULT_OUT_DIR
    provider: str = DEFAULT_PROVIDER
    split: str = DEFAULT_SPLIT
    issue_mode: str = DEFAULT_ISSUE_MODE
    baseline_model: str = DEFAULT_BASELINE_MODEL
    excluded_models: tuple[str, ...] = tuple(sorted(EXCLUDED_MODELS))


def model_key(model: str | None) -> str:
    return (model or "").strip().split("/")[-1]


def _model_sort_key(model: str) -> tuple[int, str]:
    try:
        return MODEL_ORDER.index(model), model
    except ValueError:
        return len(MODEL_ORDER), model


def _run_key(run_id: str) -> tuple[str, str]:
    match = RUN_ID_TS_RE.search(run_id or "")
    ts = match.group(1) if match else ""
    return ts, run_id or ""


def _to_float(value: str | None, *, column: str, run_id: str, model: str) -> float:
    try:
        parsed = float(value or "")
    except ValueError as exc:
        raise ValueError(f"Missing or invalid {column} for {model} in {run_id}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {column} for {model} in {run_id}: {value}")
    return parsed


def _retained(candidate: float, baseline: float) -> float:
    if baseline <= 0:
        raise ValueError("Baseline quality metric must be positive.")
    return (candidate / baseline) * 100.0


def _reduction(candidate: float, baseline: float) -> float:
    if baseline <= 0:
        raise ValueError("Baseline cost metric must be positive.")
    return (1.0 - (candidate / baseline)) * 100.0


def estimate_public_api_cost_usd(model: str, input_tokens: float, output_tokens: float) -> float:
    try:
        input_price, output_price = MODEL_TOKEN_PRICES_USD_PER_M[model]
    except KeyError as exc:
        raise ValueError(f"No public token price configured for model={model!r}") from exc
    return ((input_tokens * input_price) + (output_tokens * output_price)) / 1_000_000.0


def load_latest_summary_rows(config: AllocationConfig) -> dict[str, dict[str, Any]]:
    if not config.input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {config.input_csv}")

    latest: dict[str, dict[str, Any]] = {}
    excluded = {model_key(model) for model in config.excluded_models}
    with config.input_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if (row.get("provider") or "").strip() != config.provider:
                continue
            if (row.get("split") or "").strip() != config.split:
                continue
            if (row.get("issue_mode") or "").strip() != config.issue_mode:
                continue

            model = model_key(row.get("model"))
            if not model or model in excluded:
                continue

            run_id = (row.get("run_id") or "").strip()
            if model not in latest or _run_key(run_id) > _run_key(str(latest[model].get("run_id") or "")):
                latest[model] = row

    return latest


def compute_allocation_rows(config: AllocationConfig) -> list[dict[str, Any]]:
    latest = load_latest_summary_rows(config)
    baseline_model = model_key(config.baseline_model)
    baseline = latest.get(baseline_model)
    if baseline is None:
        raise SystemExit(
            f"No baseline row found for model={baseline_model!r}, "
            f"split={config.split!r}, issue_mode={config.issue_mode!r}."
        )

    baseline_run = str(baseline.get("run_id") or "")
    baseline_f1 = _to_float(baseline.get(F1_COLUMN), column=F1_COLUMN, run_id=baseline_run, model=baseline_model)
    baseline_hit3 = _to_float(
        baseline.get(HIT3_COLUMN),
        column=HIT3_COLUMN,
        run_id=baseline_run,
        model=baseline_model,
    )
    baseline_input_tokens = _to_float(
        baseline.get(INPUT_TOKENS_COLUMN),
        column=INPUT_TOKENS_COLUMN,
        run_id=baseline_run,
        model=baseline_model,
    )
    baseline_output_tokens = _to_float(
        baseline.get(OUTPUT_TOKENS_COLUMN),
        column=OUTPUT_TOKENS_COLUMN,
        run_id=baseline_run,
        model=baseline_model,
    )
    baseline_api_cost = estimate_public_api_cost_usd(
        baseline_model,
        baseline_input_tokens,
        baseline_output_tokens,
    )

    rows: list[dict[str, Any]] = []
    for model, row in sorted(latest.items(), key=lambda item: _model_sort_key(item[0])):
        if model == baseline_model:
            continue
        if model not in MODEL_ORDER:
            continue

        run_id = str(row.get("run_id") or "")
        f1 = _to_float(row.get(F1_COLUMN), column=F1_COLUMN, run_id=run_id, model=model)
        hit3 = _to_float(row.get(HIT3_COLUMN), column=HIT3_COLUMN, run_id=run_id, model=model)
        input_tokens = _to_float(row.get(INPUT_TOKENS_COLUMN), column=INPUT_TOKENS_COLUMN, run_id=run_id, model=model)
        output_tokens = _to_float(
            row.get(OUTPUT_TOKENS_COLUMN),
            column=OUTPUT_TOKENS_COLUMN,
            run_id=run_id,
            model=model,
        )
        api_cost_usd = estimate_public_api_cost_usd(model, input_tokens, output_tokens)
        rows.append(
            {
                "model": model,
                "f1": _retained(f1, baseline_f1),
                "hit3": _retained(hit3, baseline_hit3),
                "api_cost": _reduction(api_cost_usd, baseline_api_cost),
            }
        )

    if not rows:
        raise SystemExit("No candidate model rows found for allocation plots.")
    return rows


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Input summary CSV (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output folder for generated PNG files (default: %(default)s).",
    )
    parser.add_argument("--provider", default=DEFAULT_PROVIDER, help="Provider filter.")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="Split filter.")
    parser.add_argument("--issue-mode", default=DEFAULT_ISSUE_MODE, help="Issue mode filter.")
    parser.add_argument(
        "--baseline-model",
        default=DEFAULT_BASELINE_MODEL,
        help="Model used as the 100%% quality/cost baseline.",
    )
    parser.add_argument(
        "--exclude-model",
        action="append",
        default=[],
        help="Additional model to exclude. May be supplied multiple times.",
    )


def config_from_args(args: argparse.Namespace) -> AllocationConfig:
    excluded = sorted(EXCLUDED_MODELS | {model_key(model) for model in args.exclude_model})
    return AllocationConfig(
        input_csv=args.input_csv,
        out_dir=args.out_dir,
        provider=args.provider,
        split=args.split,
        issue_mode=args.issue_mode,
        baseline_model=args.baseline_model,
        excluded_models=tuple(excluded),
    )


__all__ = [
    "AllocationConfig",
    "DEFAULT_INPUT_CSV",
    "DEFAULT_OUT_DIR",
    "MODEL_TOKEN_PRICES_USD_PER_M",
    "add_common_args",
    "compute_allocation_rows",
    "config_from_args",
    "estimate_public_api_cost_usd",
]
