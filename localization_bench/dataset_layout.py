#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional


SPLIT_DATASET_DIRS: Dict[str, str] = {
    "test": "issueloc-bench-test",
    "transformed_swe_bench": "issueloc-bench-swe-bench-verified",
}

SUPPORTED_SPLITS = tuple(SPLIT_DATASET_DIRS)

DEFAULT_ISSUELOC_BENCH_DATASET_ROOT = Path("issueloc-bench-dataset")
DEFAULT_ISSUELOC_BENCH_TRANSFORMED_DATASET_ROOT = (
    DEFAULT_ISSUELOC_BENCH_DATASET_ROOT / SPLIT_DATASET_DIRS["transformed_swe_bench"]
)


def resolve_split_dataset_root(
    *,
    split: str,
    dataset_root: Optional[Path],
    transformed_dataset_root: Optional[Path] = None,
) -> Optional[Path]:
    split_norm = str(split or "").strip()

    if split_norm == "transformed_swe_bench" and transformed_dataset_root is not None:
        if transformed_dataset_root.exists():
            return transformed_dataset_root

    if dataset_root is None:
        if split_norm == "transformed_swe_bench":
            return transformed_dataset_root
        return None

    split_dir = SPLIT_DATASET_DIRS.get(split_norm)
    if split_dir:
        candidate = dataset_root / split_dir
        if candidate.exists():
            return candidate

    if split_norm == "transformed_swe_bench" and transformed_dataset_root is not None:
        return transformed_dataset_root
    return dataset_root
