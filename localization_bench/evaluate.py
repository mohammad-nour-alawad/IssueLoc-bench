#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    this_file = Path(__file__).resolve()
    repo_root = this_file.parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from localization_bench.localization_eval.cli import main, parse_args
    from localization_bench.localization_eval.evaluator import evaluate_localization
    from localization_bench.localization_eval.io import (
        collect_predictions as _collect_predictions,
        dedupe_prediction_rows as _dedupe_prediction_rows,
        load_rows as _load_rows,
        safe_list as _safe_list,
    )
    from localization_bench.localization_eval.metrics import (
        avg as _avg,
        file_scores as _file_scores,
        hit_at_k as _hit_at_k,
        is_md_like_path as _is_md_like_path,
        micro_file_scores as _micro_file_scores,
        pred_error_stats as _pred_error_stats,
        prepare_files_for_scoring as _prepare_files_for_scoring,
        reciprocal_rank as _reciprocal_rank,
    )
    from localization_bench.localization_eval.usage import (
        extract_usage_from_row as _extract_usage_from_row,
        extract_usage_from_traj as _extract_usage_from_traj,
        extract_usage_from_traj_payload as _extract_usage_from_traj_payload,
        normalize_usage_dict as _normalize_usage_dict,
        sum_usage as _sum_usage,
        to_float as _to_float,
    )
else:
    from .localization_eval.cli import main, parse_args
    from .localization_eval.evaluator import evaluate_localization
    from .localization_eval.io import (
        collect_predictions as _collect_predictions,
        dedupe_prediction_rows as _dedupe_prediction_rows,
        load_rows as _load_rows,
        safe_list as _safe_list,
    )
    from .localization_eval.metrics import (
        avg as _avg,
        file_scores as _file_scores,
        hit_at_k as _hit_at_k,
        is_md_like_path as _is_md_like_path,
        micro_file_scores as _micro_file_scores,
        pred_error_stats as _pred_error_stats,
        prepare_files_for_scoring as _prepare_files_for_scoring,
        reciprocal_rank as _reciprocal_rank,
    )
    from .localization_eval.usage import (
        extract_usage_from_row as _extract_usage_from_row,
        extract_usage_from_traj as _extract_usage_from_traj,
        extract_usage_from_traj_payload as _extract_usage_from_traj_payload,
        normalize_usage_dict as _normalize_usage_dict,
        sum_usage as _sum_usage,
        to_float as _to_float,
    )


__all__ = [
    "_avg",
    "_collect_predictions",
    "_dedupe_prediction_rows",
    "_extract_usage_from_row",
    "_extract_usage_from_traj",
    "_extract_usage_from_traj_payload",
    "_file_scores",
    "_hit_at_k",
    "_is_md_like_path",
    "_load_rows",
    "_micro_file_scores",
    "_normalize_usage_dict",
    "_pred_error_stats",
    "_prepare_files_for_scoring",
    "_reciprocal_rank",
    "_safe_list",
    "_sum_usage",
    "_to_float",
    "evaluate_localization",
    "main",
    "parse_args",
]


if __name__ == "__main__":
    raise SystemExit(main())
