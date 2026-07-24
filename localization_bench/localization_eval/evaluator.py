from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .io import dedupe_prediction_rows, safe_list
from .metrics import (
    avg,
    file_scores,
    gold_file_recall_at_k,
    hit_at_k,
    micro_file_scores,
    pred_error_stats,
    prepare_files_for_scoring,
    reciprocal_rank,
)
from .usage import extract_usage_from_row, extract_usage_from_traj, to_float


def evaluate_localization(
    labels: dict[tuple[str, Optional[str]], dict[str, Any]],
    preds: list[dict[str, Any]],
    runs_dir: Optional[Path] = None,
    ignore_md_changes: bool = False,
) -> dict[str, Any]:
    preds = dedupe_prediction_rows(preds)

    scores: list[dict[str, float]] = []
    hit_1: list[float] = []
    hit_3: list[float] = []
    hit_5: list[float] = []
    recall_3: list[float] = []
    mrr_scores: list[float] = []
    elapsed_scores: list[float] = []
    steps_scores: list[float] = []
    elapsed_per_step_scores: list[float] = []
    input_token_scores: list[float] = []
    output_token_scores: list[float] = []
    total_token_scores: list[float] = []
    total_tokens_per_step_scores: list[float] = []
    cost_scores: list[float] = []

    non_empty = 0
    missing = 0

    for pred in preds:
        key = (pred.get("instance_id"), pred.get("variant_id"))
        label = labels.get(key) or labels.get((pred.get("instance_id"), None))
        if label is None:
            missing += 1
            continue

        gold_files = safe_list(label.get("gold_files"))
        pred_files = safe_list(pred.get("predicted_files"))
        pred_files, gold_files = prepare_files_for_scoring(
            pred_files,
            gold_files,
            ignore_md_changes=ignore_md_changes,
        )

        if pred_files:
            non_empty += 1

        scores.append(file_scores(pred_files, gold_files))
        hit_1.append(hit_at_k(pred_files, gold_files, 1))
        hit_3.append(hit_at_k(pred_files, gold_files, 3))
        hit_5.append(hit_at_k(pred_files, gold_files, 5))
        recall_3.append(gold_file_recall_at_k(pred_files, gold_files, 3))
        mrr_scores.append(reciprocal_rank(pred_files, gold_files))

        elapsed = to_float(pred.get("elapsed_sec"))
        if elapsed is not None:
            elapsed_scores.append(elapsed)

        usage = extract_usage_from_row(pred)
        if runs_dir is not None:
            traj_usage = extract_usage_from_traj(runs_dir / str(pred.get("instance_id")) / "localization.traj.json")
            for key_name, value in traj_usage.items():
                usage.setdefault(key_name, value)

        agent_steps = to_float(usage.get("agent_steps"))
        input_tokens = to_float(usage.get("input_tokens"))
        output_tokens = to_float(usage.get("output_tokens"))
        total_tokens = to_float(usage.get("total_tokens"))
        cost_usd = to_float(usage.get("cost_usd"))

        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        if agent_steps is not None:
            steps_scores.append(agent_steps)
        if agent_steps is not None and agent_steps > 0.0:
            if elapsed is not None:
                elapsed_per_step_scores.append(elapsed / agent_steps)
            if total_tokens is not None:
                total_tokens_per_step_scores.append(total_tokens / agent_steps)
        if input_tokens is not None:
            input_token_scores.append(input_tokens)
        if output_tokens is not None:
            output_token_scores.append(output_tokens)
        if total_tokens is not None:
            total_token_scores.append(total_tokens)
        if cost_usd is not None:
            cost_scores.append(cost_usd)

    micro = micro_file_scores(scores)
    err = pred_error_stats(preds)

    return {
        "instances_scored": len(scores),
        "missing_label_rows": missing,
        "attempted_rows": int(err["attempted_rows"]),
        "error_rows": int(err["error_rows"]),
        "error_rate": err["error_rate"],
        "prediction_non_empty_rate": (non_empty / len(scores)) if scores else 0.0,
        "precision": avg(score["precision"] for score in scores),
        "recall": avg(score["recall"] for score in scores),
        "f1": avg(score["f1"] for score in scores),
        "exact_match": avg(score["exact"] for score in scores),
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "hit_at_1": avg(hit_1),
        "hit_at_3": avg(hit_3),
        "hit_at_5": avg(hit_5),
        "recall_at_3": avg(recall_3),
        "mrr": avg(mrr_scores),
        "avg_elapsed_sec": avg(elapsed_scores),
        "usage_instances": max(
            len(total_token_scores),
            len(input_token_scores),
            len(output_token_scores),
            len(steps_scores),
        ),
        "avg_agent_steps": avg(steps_scores),
        "elapsed_per_step_instances": len(elapsed_per_step_scores),
        "avg_elapsed_sec_per_agent_step": avg(elapsed_per_step_scores),
        "avg_input_tokens": avg(input_token_scores),
        "avg_output_tokens": avg(output_token_scores),
        "avg_total_tokens": avg(total_token_scores),
        "total_tokens_per_step_instances": len(total_tokens_per_step_scores),
        "avg_total_tokens_per_agent_step": avg(total_tokens_per_step_scores),
        "cost_instances": len(cost_scores),
        "avg_cost_usd": avg(cost_scores),
    }
