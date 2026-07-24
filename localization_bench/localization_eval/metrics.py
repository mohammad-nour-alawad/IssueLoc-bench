from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

MD_LIKE_EXTENSIONS = {
    ".md",
    ".markdown",
    ".mdown",
    ".mkd",
    ".mdx",
    ".txt",
    ".text",
    ".rst",
    ".adoc",
    ".asciidoc",
}


def is_md_like_path(path: str) -> bool:
    normalized = str(path or "").strip().lower()
    if not normalized:
        return False
    suffix = Path(normalized).suffix.lower()
    return suffix in MD_LIKE_EXTENSIONS


def prepare_files_for_scoring(
    pred_files: list[str],
    gold_files: list[str],
    *,
    ignore_md_changes: bool,
) -> tuple[list[str], list[str]]:
    if not ignore_md_changes:
        return pred_files, gold_files
    has_non_md_gold = any(not is_md_like_path(path) for path in gold_files)
    if not has_non_md_gold:
        return pred_files, gold_files
    filtered_pred = [path for path in pred_files if not is_md_like_path(path)]
    filtered_gold = [path for path in gold_files if not is_md_like_path(path)]
    return filtered_pred, filtered_gold


def file_scores(pred: list[str], gold: list[str]) -> dict[str, float]:
    p = set(pred)
    g = set(gold)
    tp = len(p & g)
    fp = len(p - g)
    fn = len(g - p)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact": 1.0 if p == g else 0.0,
    }


def micro_file_scores(scores: Iterable[dict[str, float]]) -> dict[str, float]:
    tp = sum(score.get("tp", 0.0) for score in scores)
    fp = sum(score.get("fp", 0.0) for score in scores)
    fn = sum(score.get("fn", 0.0) for score in scores)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def pred_error_stats(preds: list[dict[str, Any]]) -> dict[str, float]:
    error_count = 0
    for row in preds:
        err = row.get("error")
        if isinstance(err, str) and err.strip():
            error_count += 1
    total = len(preds)
    return {
        "attempted_rows": float(total),
        "error_rows": float(error_count),
        "error_rate": (error_count / total) if total else 0.0,
    }


def hit_at_k(pred: list[str], gold: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    g = set(gold)
    if not g:
        return 0.0
    return 1.0 if any(path in g for path in pred[:k]) else 0.0


def gold_file_recall_at_k(pred: list[str], gold: list[str], k: int) -> float:
    """Return the fraction of distinct gold files present in the top-k predictions."""
    if k <= 0:
        return 0.0
    g = set(gold)
    if not g:
        return 0.0
    return len(set(pred[:k]) & g) / len(g)


def reciprocal_rank(pred: list[str], gold: list[str]) -> float:
    g = set(gold)
    if not g:
        return 0.0
    for idx, path in enumerate(pred, 1):
        if path in g:
            return 1.0 / idx
    return 0.0


def avg(rows: Iterable[float]) -> float:
    values = list(rows)
    return sum(values) / len(values) if values else 0.0
