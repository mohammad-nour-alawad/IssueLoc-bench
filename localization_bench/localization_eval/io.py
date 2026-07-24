from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..common import read_json, read_jsonl


def load_rows(path: Path) -> dict[tuple[str, Optional[str]], dict[str, Any]]:
    rows = read_jsonl(path)
    out: dict[tuple[str, Optional[str]], dict[str, Any]] = {}
    for row in rows:
        key = (row.get("instance_id"), row.get("variant_id"))
        if isinstance(key[0], str):
            out[key] = row
    return out


def safe_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


def dedupe_prediction_rows(preds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple[str, Optional[str]], dict[str, Any]] = {}
    for row in preds:
        key = (str(row.get("instance_id") or ""), row.get("variant_id"))
        if not key[0]:
            continue
        latest[key] = row
    return list(latest.values())


def collect_predictions(predictions: Optional[Path], runs_dir: Optional[Path]) -> list[dict[str, Any]]:
    if predictions is not None:
        if not predictions.exists():
            raise FileNotFoundError(f"predictions file not found: {predictions}")
        return read_jsonl(predictions)

    if runs_dir is None:
        raise FileNotFoundError("either --predictions or --runs-dir is required")
    if not runs_dir.exists():
        raise FileNotFoundError(f"runs directory not found: {runs_dir}")

    rows: list[dict[str, Any]] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        result_path = child / "result.json"
        if not result_path.exists():
            continue
        payload = read_json(result_path)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows
