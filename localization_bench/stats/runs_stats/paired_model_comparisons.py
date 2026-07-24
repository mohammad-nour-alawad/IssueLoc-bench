#!/usr/bin/env python3
"""Per-instance paired uncertainty analysis for paper model comparisons.

The analysis deliberately reuses the evaluator's metric and usage helpers.  It
does not alter benchmark scoring; it reconstructs each scored instance so that
matched model runs can be resampled together.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ...common import read_json, read_jsonl
from ...localization_eval.io import dedupe_prediction_rows, load_rows, safe_list
from ...localization_eval.metrics import (
    file_scores,
    gold_file_recall_at_k,
    hit_at_k,
    prepare_files_for_scoring,
    reciprocal_rank,
)
from ...localization_eval.usage import extract_usage_from_row, extract_usage_from_traj, to_float

DEFAULT_RUNS_ROOT = Path("localization_bench/out/runs/mini_agent")
DEFAULT_LABELS_ROOT = Path("issueloc_bench_manifest/labels")
DEFAULT_OUT_DIR = Path("localization_bench/out/reports/paired_stats")
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_SEED = 1729
DEFAULT_ALPHA = 0.05
DEFAULT_ISSUE_MODE = "title_body"
RUN_ID_TS_RE = re.compile(r"(\d{8}T\d{6}Z)$")

ARM_LABELS = {
    "transformed_swe_bench": "SWE-bench Verified-derived",
    "test": "IssueLoc random-repository",
}
MODEL_LABELS = {
    "glm47": "GLM-4.7-Flash",
    "gemma-4-e4b-it": "Gemma-4-E4B",
    "qwen3-30b-a3b-instruct-2507": "Qwen3-30B-A3B",
    "qwen3-coder-30b-a3b-instruct": "Qwen3-Coder-30B-A3B",
    "qwen3-4b-instruct-2507": "Qwen3-4B",
}
DEFAULT_REFERENCE_MODEL = "glm47"
DEFAULT_EXPLORER_MODELS = (
    "gemma-4-e4b-it",
    "qwen3-30b-a3b-instruct-2507",
    "qwen3-coder-30b-a3b-instruct",
    "qwen3-4b-instruct-2507",
)


@dataclass(frozen=True)
class MetricDefinition:
    key: str
    label: str
    binary: bool = False
    latex_digits: int = 3
    latex_scale: float = 1.0


METRICS = (
    MetricDefinition("hit_at_1", "Hit@1", binary=True),
    MetricDefinition("hit_at_3", "Hit@3", binary=True),
    MetricDefinition("hit_at_5", "Hit@5", binary=True),
    MetricDefinition("recall_at_3", "Gold-file recall@3"),
    MetricDefinition("mrr", "MRR"),
    MetricDefinition("f1", "Macro F1"),
    MetricDefinition("exact_match", "Exact match", binary=True),
    MetricDefinition("agent_time_sec", "Agent time (s)", latex_digits=1),
    MetricDefinition("agent_steps", "Agent steps", latex_digits=2),
    MetricDefinition("agent_time_per_step_sec", "Agent time/step (s)", latex_digits=1),
    MetricDefinition("input_tokens", "Input tokens", latex_digits=1, latex_scale=1_000.0),
    MetricDefinition("output_tokens", "Output tokens", latex_digits=1, latex_scale=1_000.0),
    MetricDefinition("total_tokens", "Total tokens", latex_digits=1, latex_scale=1_000.0),
    MetricDefinition(
        "total_tokens_per_step",
        "Total tokens/step",
        latex_digits=1,
        latex_scale=1_000.0,
    ),
)
METRIC_BY_KEY = {metric.key: metric for metric in METRICS}


@dataclass(frozen=True)
class RunArtifact:
    run_id: str
    split: str
    issue_mode: str
    model_id: str
    model_key: str
    predictions_path: Path
    runs_dir: Path | None


@dataclass(frozen=True)
class InstanceRecord:
    key: tuple[str, str | None]
    repository: str
    metrics: Mapping[str, float | None]


@dataclass
class ComparisonResult:
    arm: str
    arm_label: str
    explorer_model: str
    explorer_model_label: str
    reference_model: str
    reference_model_label: str
    metric: str
    metric_label: str
    n_pairs: int
    n_repositories: int
    explorer_mean: float
    reference_mean: float
    difference: float
    ci_low: float
    ci_high: float
    cluster_ci_low: float | None
    cluster_ci_high: float | None
    ci_includes_zero: bool
    cluster_ci_includes_zero: bool | None
    explorer_only_successes: int | None = None
    reference_only_successes: int | None = None
    mcnemar_p_exact: float | None = None
    mcnemar_p_holm: float | None = None


def normalize_model_id(model_id: str) -> str:
    """Return the stable, case-insensitive model suffix used for selection."""
    return str(model_id or "").strip().split("/")[-1].lower()


def model_label(model_key: str) -> str:
    return MODEL_LABELS.get(model_key, model_key)


def _run_order_key(run_id: str) -> tuple[str, str]:
    match = RUN_ID_TS_RE.search(run_id)
    return (match.group(1) if match else "", run_id)


def _meta_path(run_path: Path) -> Path:
    return run_path.with_suffix(run_path.suffix + ".meta.json")


def _resolve_runs_dir(run_path: Path, meta: Mapping[str, Any]) -> Path | None:
    out_root = run_path.parents[2]
    raw = meta.get("runs_dir")
    if isinstance(raw, str) and raw.strip():
        candidate = (out_root / raw).resolve()
        out_root_resolved = out_root.resolve()
        if (
            candidate == out_root_resolved or out_root_resolved in candidate.parents
        ) and candidate.is_dir():
            return candidate
    sibling = run_path.with_suffix("")
    return sibling if sibling.is_dir() else None


def discover_run_artifacts(
    runs_root: Path,
    *,
    issue_mode: str = DEFAULT_ISSUE_MODE,
) -> dict[tuple[str, str], RunArtifact]:
    """Select the latest run for each (arm, normalized model) pair."""
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Run artifact directory not found: {runs_root}")

    latest: dict[tuple[str, str], RunArtifact] = {}
    for run_path in sorted(runs_root.glob("*.jsonl")):
        meta_path = _meta_path(run_path)
        if not meta_path.exists():
            continue
        meta = read_json(meta_path)
        if not isinstance(meta, dict) or meta.get("issue_mode") != issue_mode:
            continue
        split = str(meta.get("split") or "")
        model_id = str(meta.get("model") or "")
        model_key = normalize_model_id(model_id)
        if split not in ARM_LABELS or not model_key:
            continue
        artifact = RunArtifact(
            run_id=run_path.name[: -len(".jsonl")],
            split=split,
            issue_mode=issue_mode,
            model_id=model_id,
            model_key=model_key,
            predictions_path=run_path,
            runs_dir=_resolve_runs_dir(run_path, meta),
        )
        key = (split, model_key)
        previous = latest.get(key)
        if previous is None or _run_order_key(artifact.run_id) > _run_order_key(previous.run_id):
            latest[key] = artifact
    return latest


def _finite_float(value: Any) -> float | None:
    converted = to_float(value)
    if converted is None or not math.isfinite(converted):
        return None
    return converted


def _repository_id(label: Mapping[str, Any], instance_id: str) -> str:
    repo = label.get("repo")
    if isinstance(repo, str) and repo.strip():
        return repo.strip()
    prefix = instance_id.split("__pr", 1)[0]
    return prefix.replace("__", "/", 1) if prefix else instance_id


def build_instance_records(
    labels: Mapping[tuple[str, str | None], Mapping[str, Any]],
    predictions: Sequence[dict[str, Any]],
    *,
    runs_dir: Path | None = None,
    ignore_md_changes: bool = True,
) -> dict[tuple[str, str | None], InstanceRecord]:
    """Reconstruct evaluator-defined per-instance outcomes for one run."""
    records: dict[tuple[str, str | None], InstanceRecord] = {}
    for prediction in dedupe_prediction_rows(list(predictions)):
        instance_id = str(prediction.get("instance_id") or "")
        variant_id = prediction.get("variant_id")
        key = (instance_id, variant_id)
        label = labels.get(key) or labels.get((instance_id, None))
        if not instance_id or label is None:
            continue

        gold_files = safe_list(label.get("gold_files"))
        predicted_files = safe_list(prediction.get("predicted_files"))
        predicted_files, gold_files = prepare_files_for_scoring(
            predicted_files,
            gold_files,
            ignore_md_changes=ignore_md_changes,
        )
        set_scores = file_scores(predicted_files, gold_files)

        usage = extract_usage_from_row(prediction)
        if runs_dir is not None:
            trajectory_usage = extract_usage_from_traj(
                runs_dir / instance_id / "localization.traj.json"
            )
            for name, value in trajectory_usage.items():
                usage.setdefault(name, value)

        input_tokens = _finite_float(usage.get("input_tokens"))
        output_tokens = _finite_float(usage.get("output_tokens"))
        total_tokens = _finite_float(usage.get("total_tokens"))
        agent_steps = _finite_float(usage.get("agent_steps"))
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        elapsed = _finite_float(prediction.get("elapsed_sec"))
        elapsed_per_step = (
            elapsed / agent_steps
            if elapsed is not None and agent_steps is not None and agent_steps > 0.0
            else None
        )
        total_tokens_per_step = (
            total_tokens / agent_steps
            if total_tokens is not None and agent_steps is not None and agent_steps > 0.0
            else None
        )

        metrics: dict[str, float | None] = {
            "hit_at_1": hit_at_k(predicted_files, gold_files, 1),
            "hit_at_3": hit_at_k(predicted_files, gold_files, 3),
            "hit_at_5": hit_at_k(predicted_files, gold_files, 5),
            "recall_at_3": gold_file_recall_at_k(predicted_files, gold_files, 3),
            "mrr": reciprocal_rank(predicted_files, gold_files),
            "f1": set_scores["f1"],
            "exact_match": set_scores["exact"],
            "agent_time_sec": elapsed,
            "agent_steps": agent_steps,
            "agent_time_per_step_sec": elapsed_per_step,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "total_tokens_per_step": total_tokens_per_step,
        }
        records[key] = InstanceRecord(
            key=key,
            repository=_repository_id(label, instance_id),
            metrics=metrics,
        )
    return records


def load_instance_records(
    artifact: RunArtifact,
    *,
    labels_root: Path,
    ignore_md_changes: bool = True,
) -> dict[tuple[str, str | None], InstanceRecord]:
    labels_path = labels_root / f"{artifact.split}.jsonl"
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels not found for {artifact.split}: {labels_path}")
    labels = load_rows(labels_path)
    predictions = read_jsonl(artifact.predictions_path)
    return build_instance_records(
        labels,
        predictions,
        runs_dir=artifact.runs_dir,
        ignore_md_changes=ignore_md_changes,
    )


def _derived_seed(base_seed: int, *parts: str) -> int:
    payload = "\x1f".join((str(base_seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _percentile_interval(values: np.ndarray, alpha: float) -> tuple[float, float]:
    quantiles = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(quantiles[0]), float(quantiles[1])


def paired_bootstrap_ci(
    differences: Sequence[float],
    *,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    batch_size: int = 1_000,
) -> tuple[float, float]:
    """Percentile CI from paired instance resampling."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError("differences must be a non-empty one-dimensional sequence")
    if samples <= 0 or batch_size <= 0:
        raise ValueError("samples and batch_size must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(samples, dtype=float)
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        indices = rng.integers(0, values.size, size=(stop - start, values.size))
        bootstrap_means[start:stop] = values[indices].mean(axis=1)
    return _percentile_interval(bootstrap_means, alpha)


def repository_clustered_bootstrap_ci(
    differences: Sequence[float],
    repositories: Sequence[str],
    *,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    batch_size: int = 1_000,
) -> tuple[float, float]:
    """Percentile CI after resampling repositories and retaining their instances."""
    values = np.asarray(differences, dtype=float)
    repos = np.asarray(repositories, dtype=object)
    if values.ndim != 1 or not values.size or values.size != repos.size:
        raise ValueError("differences and repositories must be non-empty and aligned")
    if samples <= 0 or batch_size <= 0:
        raise ValueError("samples and batch_size must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    unique_repos, inverse = np.unique(repos, return_inverse=True)
    cluster_sums = np.bincount(inverse, weights=values)
    cluster_counts = np.bincount(inverse).astype(float)
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(samples, dtype=float)
    n_clusters = unique_repos.size
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        indices = rng.integers(0, n_clusters, size=(stop - start, n_clusters))
        sampled_sums = cluster_sums[indices].sum(axis=1)
        sampled_counts = cluster_counts[indices].sum(axis=1)
        bootstrap_means[start:stop] = sampled_sums / sampled_counts
    return _percentile_interval(bootstrap_means, alpha)


def exact_mcnemar(
    explorer_values: Sequence[float],
    reference_values: Sequence[float],
) -> tuple[int, int, float]:
    """Two-sided exact McNemar test using the discordant-pair binomial law."""
    if len(explorer_values) != len(reference_values):
        raise ValueError("McNemar inputs must be paired")
    explorer_only = sum(
        int(explorer == 1.0 and reference == 0.0)
        for explorer, reference in zip(explorer_values, reference_values)
    )
    reference_only = sum(
        int(explorer == 0.0 and reference == 1.0)
        for explorer, reference in zip(explorer_values, reference_values)
    )
    discordant = explorer_only + reference_only
    if discordant == 0:
        return explorer_only, reference_only, 1.0
    lower = min(explorer_only, reference_only)
    lower_tail = sum(math.comb(discordant, k) for k in range(lower + 1)) / (2**discordant)
    return explorer_only, reference_only, min(1.0, 2.0 * lower_tail)


def _paired_metric_values(
    explorer: Mapping[tuple[str, str | None], InstanceRecord],
    reference: Mapping[tuple[str, str | None], InstanceRecord],
    metric: str,
) -> tuple[list[float], list[float], list[str]]:
    explorer_values: list[float] = []
    reference_values: list[float] = []
    repositories: list[str] = []
    for key in sorted(set(explorer) & set(reference)):
        explorer_value = explorer[key].metrics.get(metric)
        reference_value = reference[key].metrics.get(metric)
        if explorer_value is None or reference_value is None:
            continue
        if not math.isfinite(explorer_value) or not math.isfinite(reference_value):
            continue
        explorer_values.append(explorer_value)
        reference_values.append(reference_value)
        repositories.append(reference[key].repository)
    return explorer_values, reference_values, repositories


def analyze_comparison(
    *,
    arm: str,
    explorer_model: str,
    reference_model: str,
    explorer_records: Mapping[tuple[str, str | None], InstanceRecord],
    reference_records: Mapping[tuple[str, str | None], InstanceRecord],
    samples: int,
    alpha: float,
    seed: int,
) -> list[ComparisonResult]:
    results: list[ComparisonResult] = []
    for metric in METRICS:
        explorer_values, reference_values, repositories = _paired_metric_values(
            explorer_records,
            reference_records,
            metric.key,
        )
        if not explorer_values:
            continue
        differences = [
            explorer - reference
            for explorer, reference in zip(explorer_values, reference_values)
        ]
        ci_low, ci_high = paired_bootstrap_ci(
            differences,
            samples=samples,
            alpha=alpha,
            seed=_derived_seed(seed, arm, explorer_model, metric.key, "instance"),
        )
        cluster_low: float | None = None
        cluster_high: float | None = None
        if repositories:
            cluster_low, cluster_high = repository_clustered_bootstrap_ci(
                differences,
                repositories,
                samples=samples,
                alpha=alpha,
                seed=_derived_seed(seed, arm, explorer_model, metric.key, "repository"),
            )

        explorer_only: int | None = None
        reference_only: int | None = None
        mcnemar_p: float | None = None
        if metric.binary:
            explorer_only, reference_only, mcnemar_p = exact_mcnemar(
                explorer_values,
                reference_values,
            )

        results.append(
            ComparisonResult(
                arm=arm,
                arm_label=ARM_LABELS.get(arm, arm),
                explorer_model=explorer_model,
                explorer_model_label=model_label(explorer_model),
                reference_model=reference_model,
                reference_model_label=model_label(reference_model),
                metric=metric.key,
                metric_label=metric.label,
                n_pairs=len(differences),
                n_repositories=len(set(repositories)),
                explorer_mean=float(np.mean(explorer_values)),
                reference_mean=float(np.mean(reference_values)),
                difference=float(np.mean(differences)),
                ci_low=ci_low,
                ci_high=ci_high,
                cluster_ci_low=cluster_low,
                cluster_ci_high=cluster_high,
                ci_includes_zero=ci_low <= 0.0 <= ci_high,
                cluster_ci_includes_zero=(
                    cluster_low <= 0.0 <= cluster_high
                    if cluster_low is not None and cluster_high is not None
                    else None
                ),
                explorer_only_successes=explorer_only,
                reference_only_successes=reference_only,
                mcnemar_p_exact=mcnemar_p,
            )
        )
    return results


def apply_holm_correction(results: Sequence[ComparisonResult]) -> None:
    """Add Holm-adjusted values across all exact McNemar tests in the report."""
    indexed = [
        (index, result.mcnemar_p_exact)
        for index, result in enumerate(results)
        if result.mcnemar_p_exact is not None
    ]
    ordered = sorted(indexed, key=lambda item: float(item[1]))
    running_max = 0.0
    total = len(ordered)
    for rank, (index, p_value) in enumerate(ordered):
        adjusted = min(1.0, float(p_value) * (total - rank))
        running_max = max(running_max, adjusted)
        results[index].mcnemar_p_holm = running_max


def run_analysis(
    *,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    labels_root: Path = DEFAULT_LABELS_ROOT,
    splits: Sequence[str] = tuple(ARM_LABELS),
    issue_mode: str = DEFAULT_ISSUE_MODE,
    reference_model: str = DEFAULT_REFERENCE_MODEL,
    explorer_models: Sequence[str] = DEFAULT_EXPLORER_MODELS,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    ignore_md_changes: bool = True,
) -> tuple[list[ComparisonResult], list[RunArtifact]]:
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    reference_key = normalize_model_id(reference_model)
    explorer_keys = [normalize_model_id(model) for model in explorer_models]
    artifacts = discover_run_artifacts(runs_root, issue_mode=issue_mode)
    selected: list[RunArtifact] = []
    results: list[ComparisonResult] = []
    for split in splits:
        reference_artifact = artifacts.get((split, reference_key))
        if reference_artifact is None:
            raise ValueError(
                f"No {issue_mode!r} reference run for split={split!r}, model={reference_key!r}"
            )
        selected.append(reference_artifact)
        reference_records = load_instance_records(
            reference_artifact,
            labels_root=labels_root,
            ignore_md_changes=ignore_md_changes,
        )
        for explorer_key in explorer_keys:
            explorer_artifact = artifacts.get((split, explorer_key))
            if explorer_artifact is None:
                raise ValueError(
                    f"No {issue_mode!r} explorer run for split={split!r}, model={explorer_key!r}"
                )
            selected.append(explorer_artifact)
            explorer_records = load_instance_records(
                explorer_artifact,
                labels_root=labels_root,
                ignore_md_changes=ignore_md_changes,
            )
            results.extend(
                analyze_comparison(
                    arm=split,
                    explorer_model=explorer_key,
                    reference_model=reference_key,
                    explorer_records=explorer_records,
                    reference_records=reference_records,
                    samples=samples,
                    alpha=alpha,
                    seed=seed,
                )
            )

    apply_holm_correction(results)
    return results, selected


def _format_number(value: float | None, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _format_p(value: float | None) -> str:
    if value is None:
        return ""
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def render_markdown(
    results: Sequence[ComparisonResult],
    *,
    samples: int,
    seed: int,
    alpha: float,
) -> str:
    lines = [
        "# Per-instance paired model comparisons",
        "",
        (
            f"Direction is explorer minus GLM-4.7-Flash. Percentile intervals use "
            f"{samples:,} paired resamples, seed {seed}, and {(1.0 - alpha) * 100:.0f}% coverage. "
            "Operational metrics use pairwise-complete instances. Cluster intervals resample "
            "repositories with all member instances. McNemar p-values are two-sided exact tests; "
            "Holm values adjust across all binary comparisons in this report."
        ),
    ]
    explorer_order = list(dict.fromkeys(row.explorer_model for row in results))
    for arm in ARM_LABELS:
        arm_rows = [row for row in results if row.arm == arm]
        if not arm_rows:
            continue
        lines.extend(["", f"## {ARM_LABELS[arm]}", ""])
        for explorer in explorer_order:
            rows = [row for row in arm_rows if row.explorer_model == explorer]
            if not rows:
                continue
            lines.extend(
                [
                    f"### {model_label(explorer)} vs GLM-4.7-Flash",
                    "",
                    (
                        "Metric | n | Explorer mean | GLM mean | Difference [95% CI] | "
                        "Repository-clustered 95% CI | McNemar discordance (E/G) | exact p | Holm p"
                    ),
                    "--- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---:",
                ]
            )
            for row in rows:
                cluster = (
                    f"[{_format_number(row.cluster_ci_low)}, {_format_number(row.cluster_ci_high)}]"
                    if row.cluster_ci_low is not None
                    else ""
                )
                discordance = (
                    f"{row.explorer_only_successes}/{row.reference_only_successes}"
                    if row.explorer_only_successes is not None
                    else ""
                )
                lines.append(
                    f"{row.metric_label} | {row.n_pairs} | {_format_number(row.explorer_mean)} | "
                    f"{_format_number(row.reference_mean)} | {_format_number(row.difference)} "
                    f"[{_format_number(row.ci_low)}, {_format_number(row.ci_high)}] | "
                    f"{cluster} | {discordance} | {_format_p(row.mcnemar_p_exact)} | "
                    f"{_format_p(row.mcnemar_p_holm)}"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _latex_escape(text: str) -> str:
    return text.replace("&", r"\&").replace("_", r"\_")


def _latex_delta(row: ComparisonResult, metric_key: str) -> str:
    metric = METRIC_BY_KEY[metric_key]
    scale = metric.latex_scale
    digits = metric.latex_digits
    return (
        f"{row.difference / scale:.{digits}f} "
        f"[{row.ci_low / scale:.{digits}f}, {row.ci_high / scale:.{digits}f}]"
    )


def render_latex_table(results: Sequence[ComparisonResult]) -> str:
    by_key = {
        (row.arm, row.explorer_model, row.metric): row
        for row in results
    }
    lines = [
        r"\begin{table*}[t]",
        (
            r"	\caption{Paired explorer-minus-GLM-4.7-Flash mean differences with "
            r"95\% per-instance bootstrap confidence intervals. Negative operational "
            r"differences indicate lower cost.}"
        ),
        r"	\label{tab:paired-differences}",
        r"	\centering",
        r"	\scriptsize",
        r"	\setlength{\tabcolsep}{2pt}",
        r"	\begin{tabular}{llrrrrr}",
        r"		\toprule",
        r"		Arm & Explorer & $\Delta$Hit@3 & $\Delta$R@3 & $\Delta$F1 & $\Delta$Time (s) & $\Delta$Tokens (K) \\",
        r"		\midrule",
    ]
    for arm_index, arm in enumerate(ARM_LABELS):
        for explorer in DEFAULT_EXPLORER_MODELS:
            hit3 = by_key.get((arm, explorer, "hit_at_3"))
            recall3 = by_key.get((arm, explorer, "recall_at_3"))
            f1 = by_key.get((arm, explorer, "f1"))
            elapsed = by_key.get((arm, explorer, "agent_time_sec"))
            tokens = by_key.get((arm, explorer, "total_tokens"))
            if not all((hit3, recall3, f1, elapsed, tokens)):
                continue
            lines.append(
                "		"
                + " & ".join(
                    [
                        "SWE-derived" if arm == "transformed_swe_bench" else "Random-repo",
                        _latex_escape(model_label(explorer)),
                        _latex_delta(hit3, "hit_at_3"),
                        _latex_delta(recall3, "recall_at_3"),
                        _latex_delta(f1, "f1"),
                        _latex_delta(elapsed, "agent_time_sec"),
                        _latex_delta(tokens, "total_tokens"),
                    ]
                )
                + r" \\"
            )
        if arm_index < len(ARM_LABELS) - 1:
            lines.append(r"		\midrule")
    lines.extend(
        [
            r"		\bottomrule",
            r"	\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    out_dir: Path,
    *,
    results: Sequence[ComparisonResult],
    artifacts: Sequence[RunArtifact],
    samples: int,
    seed: int,
    alpha: float,
    issue_mode: str,
    ignore_md_changes: bool,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out_dir / "paired_differences.json",
        "csv": out_dir / "paired_differences.csv",
        "markdown": out_dir / "paired_differences.md",
        "latex": out_dir / "paired_differences.tex",
    }
    payload = {
        "analysis": {
            "difference_direction": "explorer_minus_GLM-4.7-Flash",
            "bootstrap_method": "paired percentile bootstrap",
            "bootstrap_samples": samples,
            "seed": seed,
            "confidence_level": 1.0 - alpha,
            "cluster_sensitivity": "repository-clustered percentile bootstrap",
            "mcnemar": "two-sided exact, with Holm adjustment across binary comparisons",
            "issue_mode": issue_mode,
            "ignore_md_changes": ignore_md_changes,
            "operational_missingness": "pairwise complete",
        },
        "runs": [
            {
                "run_id": artifact.run_id,
                "split": artifact.split,
                "model_id": artifact.model_id,
                "predictions": str(artifact.predictions_path),
            }
            for artifact in artifacts
        ],
        "comparisons": [asdict(result) for result in results],
    }
    paths["json"].write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    rows = [asdict(result) for result in results]
    with paths["csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]) if rows else [],
            lineterminator="\n",
        )
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    paths["markdown"].write_text(
        render_markdown(results, samples=samples, seed=seed, alpha=alpha),
        encoding="utf-8",
    )
    paths["latex"].write_text(render_latex_table(results), encoding="utf-8")
    return paths


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare lower-cost explorer runs against GLM-4.7-Flash using paired "
            "per-instance and repository-clustered bootstrap intervals."
        )
    )
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--labels-root", type=Path, default=DEFAULT_LABELS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--split",
        action="append",
        choices=tuple(ARM_LABELS),
        dest="splits",
        help="Evaluation split to analyze; repeat to select both (default: both).",
    )
    parser.add_argument("--issue-mode", default=DEFAULT_ISSUE_MODE)
    parser.add_argument("--reference-model", default=DEFAULT_REFERENCE_MODEL)
    parser.add_argument(
        "--explorer-model",
        action="append",
        dest="explorer_models",
        help="Normalized model suffix; repeat for multiple explorers (default: paper models).",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument(
        "--include-markdown",
        action="store_true",
        help="Score markdown/text-like paths instead of the paper's markdown-ignored view.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    splits = args.splits or list(ARM_LABELS)
    explorer_models = args.explorer_models or list(DEFAULT_EXPLORER_MODELS)
    results, artifacts = run_analysis(
        runs_root=args.runs_root,
        labels_root=args.labels_root,
        splits=splits,
        issue_mode=args.issue_mode,
        reference_model=args.reference_model,
        explorer_models=explorer_models,
        samples=args.bootstrap_samples,
        alpha=args.alpha,
        seed=args.seed,
        ignore_md_changes=not args.include_markdown,
    )
    paths = write_outputs(
        args.out_dir,
        results=results,
        artifacts=artifacts,
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
        issue_mode=args.issue_mode,
        ignore_md_changes=not args.include_markdown,
    )
    for name, path in paths.items():
        print(f"Wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
