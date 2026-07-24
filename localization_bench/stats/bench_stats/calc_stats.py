#!/usr/bin/env python3
"""Dataset characterization helpers for localization benchmark splits."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Tuple

DEFAULT_SPLITS = ("test", "transformed_swe_bench")
SPLIT_DATASET_DIRS: Dict[str, str] = {
    "test": "issueloc-bench-test",
    "transformed_swe_bench": "issueloc-bench-swe-bench-verified",
}

TEST_DIR_TOKENS = {
    "test",
    "tests",
    "testing",
    "__tests__",
    "spec",
    "specs",
    "e2e",
    "integration",
    "integration_test",
    "integration_tests",
    "unit",
    "unit_test",
    "unit_tests",
}
DOC_DIR_TOKENS = {
    "doc",
    "docs",
    "documentation",
    "wiki",
    "guide",
    "guides",
    "manual",
}
CONFIG_DIR_TOKENS = {
    ".github",
    ".gitlab",
    ".circleci",
    "config",
    "configs",
    "settings",
    "ci",
}
DOC_FILE_NAMES = {
    "readme",
    "readme.md",
    "changelog",
    "changelog.md",
    "changes",
    "changes.md",
    "contributing",
    "contributing.md",
    "license",
    "license.md",
    "notice",
    "notice.md",
}
CONFIG_FILE_NAMES = {
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "makefile",
    "cmakelists.txt",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "tox.ini",
    "go.mod",
    "go.sum",
    "cargo.toml",
    "cargo.lock",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
    "gradle.properties",
}
DOC_EXTENSIONS = {".md", ".markdown", ".rst", ".adoc", ".asciidoc", ".txt"}
CONFIG_EXTENSIONS = {
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".properties",
    ".lock",
    ".env",
}

EXTENSION_TO_LANGUAGE = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".go": "Go",
    ".rb": "Ruby",
    ".rs": "Rust",
    ".php": "PHP",
    ".c": "C",
    ".h": "C/C++",
    ".cc": "C++",
    ".cpp": "C++",
    ".cxx": "C++",
    ".hpp": "C++",
    ".hh": "C++",
    ".cs": "C#",
    ".swift": "Swift",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".scala": "Scala",
    ".sc": "Scala",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".fish": "Shell",
    ".ps1": "PowerShell",
    ".sql": "SQL",
    ".r": "R",
    ".jl": "Julia",
    ".lua": "Lua",
    ".dart": "Dart",
    ".elm": "Elm",
    ".ex": "Elixir",
    ".exs": "Elixir",
    ".erl": "Erlang",
    ".hrl": "Erlang",
    ".clj": "Clojure",
    ".cljs": "Clojure",
    ".groovy": "Groovy",
    ".m": "Objective-C/Matlab",
    ".mm": "Objective-C++",
    ".vue": "Vue",
    ".svelte": "Svelte",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".sass": "Sass",
    ".less": "Less",
    ".xml": "XML",
    ".json": "JSON",
    ".json5": "JSON",
    ".md": "Markdown",
    ".rst": "reStructuredText",
}
SPECIAL_NAME_TO_LANGUAGE = {
    "dockerfile": "Dockerfile",
    "makefile": "Makefile",
    "cmakelists.txt": "CMake",
    "gemfile": "Ruby",
    "rakefile": "Ruby",
}

DEFAULT_MANIFEST_ROOT = Path("issueloc_bench_manifest")
DEFAULT_DATASET_ROOT = Path("issueloc-bench-dataset")
DEFAULT_OUT_DIR = Path("localization_bench/out/reports/benchmark_characterization")
DEFAULT_OUT_JSON_NAME = "benchmark_characterization_summary.json"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _parse_splits(raw: str) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for chunk in str(raw or "").split(","):
        split = chunk.strip()
        if not split:
            continue
        if split not in SPLIT_DATASET_DIRS:
            raise ValueError(
                f"Unsupported split '{split}'. Allowed: {', '.join(sorted(SPLIT_DATASET_DIRS))}"
            )
        if split in seen:
            continue
        out.append(split)
        seen.add(split)
    if not out:
        raise ValueError("No splits selected")
    return out


def parse_splits(raw: str) -> List[str]:
    return _parse_splits(raw)


def _safe_list_str(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    out: List[str] = []
    for item in value:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _p(sorted_values: List[int], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = (len(sorted_values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    frac = idx - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _distribution(values: List[int]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": 0,
            "max": 0,
            "avg": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "stddev": 0.0,
        }
    values_sorted = sorted(values)
    n = len(values_sorted)
    total = sum(values_sorted)
    avg = total / n
    variance = sum((value - avg) ** 2 for value in values_sorted) / n
    return {
        "count": n,
        "min": values_sorted[0],
        "max": values_sorted[-1],
        "avg": round(avg, 4),
        "median": float(median(values_sorted)),
        "p90": round(_p(values_sorted, 0.90), 4),
        "p95": round(_p(values_sorted, 0.95), 4),
        "stddev": round(math.sqrt(variance), 4),
    }


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _is_test_path(path: str) -> bool:
    p = PurePosixPath(path)
    parts = [part.lower() for part in p.parts]
    name = p.name.lower()
    stem = p.stem.lower()
    if any(token in TEST_DIR_TOKENS for token in parts):
        return True
    if stem.startswith("test_") or stem.endswith("_test"):
        return True
    if ".spec." in name or ".test." in name:
        return True
    return False


def _is_docs_path(path: str) -> bool:
    p = PurePosixPath(path)
    parts = [part.lower() for part in p.parts]
    name = p.name.lower()
    suffix = p.suffix.lower()
    if any(token in DOC_DIR_TOKENS for token in parts):
        return True
    if name in DOC_FILE_NAMES:
        return True
    if suffix in DOC_EXTENSIONS:
        return True
    return False


def _is_config_path(path: str) -> bool:
    p = PurePosixPath(path)
    parts = [part.lower() for part in p.parts]
    name = p.name.lower()
    suffix = p.suffix.lower()
    if any(token in CONFIG_DIR_TOKENS for token in parts):
        return True
    if name in CONFIG_FILE_NAMES:
        return True
    if suffix in CONFIG_EXTENSIONS:
        return True
    if name.endswith(".config.js") or name.endswith(".config.ts"):
        return True
    return False


def _detect_language(path: str) -> str:
    p = PurePosixPath(path.strip().lower())
    name = p.name
    if name in SPECIAL_NAME_TO_LANGUAGE:
        return SPECIAL_NAME_TO_LANGUAGE[name]
    if name.endswith(".d.ts"):
        return "TypeScript"
    suffix = p.suffix
    if suffix in EXTENSION_TO_LANGUAGE:
        return EXTENSION_TO_LANGUAGE[suffix]
    return "Other/Unknown"


def _top_distribution(counter: Counter[str], *, top_n: int) -> Dict[str, Any]:
    total = sum(counter.values())
    rows: List[Dict[str, Any]] = []
    covered = 0
    for label, count in counter.most_common(max(0, top_n)):
        covered += count
        rows.append(
            {
                "label": label,
                "count": count,
                "ratio": round((count / total), 6) if total else 0.0,
            }
        )
    return {
        "total": total,
        "unique_labels": len(counter),
        "top": rows,
        "other_count": max(0, total - covered),
        "other_ratio": round((total - covered) / total, 6) if total else 0.0,
    }


def _portable_path(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_artifact_path(
    *,
    rel_path: Any,
    split: str,
    manifest_root: Path,
    dataset_root: Optional[Path],
) -> Optional[Path]:
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None
    rel = rel_path.strip()
    path_obj = Path(rel)
    candidates: List[Path] = []
    if path_obj.is_absolute():
        candidates.append(path_obj)
    else:
        candidates.append(manifest_root / rel)
        if dataset_root is not None:
            split_dir = SPLIT_DATASET_DIRS.get(split)
            if split_dir:
                candidates.append(dataset_root / split_dir / rel)
            candidates.append(dataset_root / rel)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_tree_paths(path: Path) -> Optional[List[str]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    raw_paths: Any
    if isinstance(payload, dict):
        raw_paths = payload.get("paths")
    elif isinstance(payload, list):
        raw_paths = payload
    else:
        return None
    return _safe_list_str(raw_paths)


def _snapshot_stats(snapshot_dir: Path) -> Optional[Tuple[int, Counter[str]]]:
    if not snapshot_dir.exists() or not snapshot_dir.is_dir():
        return None
    count = 0
    language_counter: Counter[str] = Counter()
    for item in snapshot_dir.rglob("*"):
        if not item.is_file():
            continue
        count += 1
        rel = item.relative_to(snapshot_dir).as_posix()
        language_counter[_detect_language(rel)] += 1
    return count, language_counter


def _load_instances(manifest_root: Path, splits: Iterable[str]) -> List[Dict[str, Any]]:
    selected: List[str] = []
    seen: set[str] = set()
    for split in splits:
        split_name = str(split or "").strip()
        if not split_name or split_name in seen:
            continue
        selected.append(split_name)
        seen.add(split_name)

    rows: List[Dict[str, Any]] = []
    for split in selected:
        task_rows = _read_jsonl(manifest_root / "tasks" / f"{split}.jsonl")
        label_rows = _read_jsonl(manifest_root / "labels" / f"{split}.jsonl")
        task_by_id: Dict[str, Dict[str, Any]] = {}
        for row in task_rows:
            instance_id = str(row.get("instance_id") or "").strip()
            if instance_id:
                task_by_id[instance_id] = row
        label_by_id: Dict[str, Dict[str, Any]] = {}
        for row in label_rows:
            instance_id = str(row.get("instance_id") or "").strip()
            if instance_id:
                label_by_id[instance_id] = row
        for instance_id in sorted(set(task_by_id) | set(label_by_id)):
            task = task_by_id.get(instance_id, {})
            label = label_by_id.get(instance_id, {})
            rows.append(
                {
                    "instance_id": instance_id,
                    "split": split,
                    "repo": task.get("repo") or label.get("repo"),
                    "issue_comments": task.get("issue_comments"),
                    "tree_paths_path": task.get("tree_paths_path"),
                    "snapshot_path": task.get("snapshot_path"),
                    "gold_files": label.get("gold_files"),
                }
            )
    return rows


def _repo_size_bucket(value: int) -> str:
    if value <= 100:
        return "0-100"
    if value <= 500:
        return "101-500"
    if value <= 1000:
        return "501-1000"
    if value <= 5000:
        return "1001-5000"
    if value <= 10000:
        return "5001-10000"
    return "10001+"


def analyze(
    *,
    manifest_root: Path,
    dataset_root: Optional[Path],
    splits: List[str],
    top_n_languages: int,
) -> Dict[str, Any]:
    if top_n_languages <= 0:
        raise ValueError(f"top_n_languages must be > 0, got: {top_n_languages}")

    rows = _load_instances(manifest_root, splits)

    gold_sizes: List[int] = []
    repo_sizes: List[int] = []
    comment_lengths_chars: List[int] = []
    comment_lengths_words: List[int] = []

    split_instances: Counter[str] = Counter()
    split_gold_sizes: Dict[str, List[int]] = defaultdict(list)
    split_repo_sizes: Dict[str, List[int]] = defaultdict(list)
    split_comment_non_empty: Counter[str] = Counter()

    gold_language_counts: Counter[str] = Counter()
    repo_language_counts: Counter[str] = Counter()

    gold_size_hist: Counter[int] = Counter()
    repo_size_buckets: Counter[str] = Counter()
    repo_size_source: Counter[str] = Counter()
    missing_repo_size = 0

    total_gold_files = 0
    test_gold_files = 0
    docs_gold_files = 0
    config_gold_files = 0
    exclusive_gold_buckets: Counter[str] = Counter()

    non_empty_comment_instances = 0

    tree_cache: Dict[str, Optional[Tuple[int, Counter[str]]]] = {}
    snapshot_cache: Dict[str, Optional[Tuple[int, Counter[str]]]] = {}

    for row in rows:
        split = str(row.get("split") or "unknown")
        split_instances[split] += 1

        gold_files = _safe_list_str(row.get("gold_files"))
        gold_count = len(gold_files)
        gold_sizes.append(gold_count)
        split_gold_sizes[split].append(gold_count)
        gold_size_hist[gold_count] += 1

        for gold_path in gold_files:
            total_gold_files += 1
            is_test = _is_test_path(gold_path)
            is_docs = _is_docs_path(gold_path)
            is_config = _is_config_path(gold_path)

            if is_test:
                test_gold_files += 1
            if is_docs:
                docs_gold_files += 1
            if is_config:
                config_gold_files += 1

            if is_test:
                exclusive_gold_buckets["test"] += 1
            elif is_docs:
                exclusive_gold_buckets["docs"] += 1
            elif is_config:
                exclusive_gold_buckets["config"] += 1
            else:
                exclusive_gold_buckets["other"] += 1

            gold_language_counts[_detect_language(gold_path)] += 1

        comments_text = str(row.get("issue_comments") or "").strip()
        if comments_text:
            non_empty_comment_instances += 1
            split_comment_non_empty[split] += 1
            comment_lengths_chars.append(len(comments_text))
            comment_lengths_words.append(_word_count(comments_text))

        repo_size: Optional[int] = None
        repo_langs: Optional[Counter[str]] = None
        source: Optional[str] = None

        tree_paths = _resolve_artifact_path(
            rel_path=row.get("tree_paths_path"),
            split=split,
            manifest_root=manifest_root,
            dataset_root=dataset_root,
        )
        if tree_paths is not None:
            cache_key = str(tree_paths.resolve())
            if cache_key not in tree_cache:
                loaded = _load_tree_paths(tree_paths)
                if loaded is None:
                    tree_cache[cache_key] = None
                else:
                    lang_counter: Counter[str] = Counter()
                    for path in loaded:
                        lang_counter[_detect_language(path)] += 1
                    tree_cache[cache_key] = (len(loaded), lang_counter)
            cached = tree_cache[cache_key]
            if cached is not None:
                repo_size, repo_langs = cached
                source = "tree_paths"

        if repo_size is None:
            snapshot_dir = _resolve_artifact_path(
                rel_path=row.get("snapshot_path"),
                split=split,
                manifest_root=manifest_root,
                dataset_root=dataset_root,
            )
            if snapshot_dir is not None:
                cache_key = str(snapshot_dir.resolve())
                if cache_key not in snapshot_cache:
                    snapshot_cache[cache_key] = _snapshot_stats(snapshot_dir)
                cached = snapshot_cache[cache_key]
                if cached is not None:
                    repo_size, repo_langs = cached
                    source = "snapshot"

        if repo_size is None:
            missing_repo_size += 1
        else:
            repo_sizes.append(repo_size)
            split_repo_sizes[split].append(repo_size)
            repo_size_buckets[_repo_size_bucket(repo_size)] += 1
            if source is not None:
                repo_size_source[source] += 1
            if repo_langs is not None:
                repo_language_counts.update(repo_langs)

    total_instances = len(rows)
    repo_size_coverage = (len(repo_sizes) / total_instances) if total_instances else 0.0

    per_split: Dict[str, Any] = {}
    for split in sorted(split_instances):
        split_count = split_instances[split]
        with_comments = split_comment_non_empty.get(split, 0)
        per_split[split] = {
            "instances": split_count,
            "gold_set_size_distribution": _distribution(split_gold_sizes.get(split, [])),
            "repo_size_distribution": _distribution(split_repo_sizes.get(split, [])),
            "comment_availability_rate": round((with_comments / split_count), 6) if split_count else 0.0,
        }

    summary: Dict[str, Any] = {
        "manifest_root": _portable_path(manifest_root),
        "dataset_root": _portable_path(dataset_root),
        "splits": splits,
        "instances": total_instances,
        "instances_by_split": dict(sorted(split_instances.items())),
        "gold_set_size_distribution": {
            **_distribution(gold_sizes),
            "size_counts": {str(size): count for size, count in sorted(gold_size_hist.items())},
        },
        "repo_size_distribution": {
            **_distribution(repo_sizes),
            "coverage_instances": len(repo_sizes),
            "coverage_rate": round(repo_size_coverage, 6),
            "missing_instances": missing_repo_size,
            "source_counts": dict(sorted(repo_size_source.items())),
            "bucket_counts": dict(sorted(repo_size_buckets.items())),
        },
        "language_distribution": {
            "gold_files": _top_distribution(gold_language_counts, top_n=top_n_languages),
            "repo_files": _top_distribution(repo_language_counts, top_n=top_n_languages),
            "repo_language_available": bool(repo_language_counts),
        },
        "gold_file_type_proportions": {
            "total_gold_files": total_gold_files,
            "tests": {
                "count": test_gold_files,
                "ratio": round((test_gold_files / total_gold_files), 6) if total_gold_files else 0.0,
            },
            "config": {
                "count": config_gold_files,
                "ratio": round((config_gold_files / total_gold_files), 6) if total_gold_files else 0.0,
            },
            "docs": {
                "count": docs_gold_files,
                "ratio": round((docs_gold_files / total_gold_files), 6) if total_gold_files else 0.0,
            },
            "exclusive_breakdown": dict(sorted(exclusive_gold_buckets.items())),
            "note": "tests/config/docs ratios are non-exclusive and may overlap.",
        },
        "comments": {
            "instances_with_non_empty_comments": non_empty_comment_instances,
            "comment_availability_rate": round(
                (non_empty_comment_instances / total_instances), 6
            )
            if total_instances
            else 0.0,
            "avg_comment_length_chars_non_empty": round(
                (sum(comment_lengths_chars) / len(comment_lengths_chars)), 4
            )
            if comment_lengths_chars
            else 0.0,
            "avg_comment_length_words_non_empty": round(
                (sum(comment_lengths_words) / len(comment_lengths_words)), 4
            )
            if comment_lengths_words
            else 0.0,
            "comment_length_chars_distribution_non_empty": _distribution(comment_lengths_chars),
            "comment_length_words_distribution_non_empty": _distribution(comment_lengths_words),
        },
        "per_split": per_split,
    }
    return summary


build_benchmark_characterization = analyze


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute benchmark characterization stats "
            "(gold size, repo size, language mix, test/config/docs share, comments)."
        )
    )
    parser.add_argument(
        "--manifest-root",
        type=Path,
        default=DEFAULT_MANIFEST_ROOT,
        help="Path to manifest root.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Optional dataset root used for tree_paths/snapshot lookup.",
    )
    parser.add_argument(
        "--splits",
        default=",".join(DEFAULT_SPLITS),
        help="Comma-separated splits to include.",
    )
    parser.add_argument(
        "--top-n-languages",
        type=int,
        default=20,
        help="How many top language labels to keep in distributions.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output folder for characterization artifacts.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional full output path for JSON summary. Overrides --out-dir/--out-json-name.",
    )
    parser.add_argument(
        "--out-json-name",
        default=DEFAULT_OUT_JSON_NAME,
        help="Summary file name used with --out-dir.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_root = args.manifest_root.resolve()
    if not manifest_root.exists() or not manifest_root.is_dir():
        raise FileNotFoundError(f"manifest root not found: {manifest_root}")

    dataset_root: Optional[Path] = args.dataset_root.resolve() if args.dataset_root else None
    if dataset_root is not None and not dataset_root.exists():
        dataset_root = None

    splits = parse_splits(args.splits)
    summary = analyze(
        manifest_root=manifest_root,
        dataset_root=dataset_root,
        splits=splits,
        top_n_languages=max(1, int(args.top_n_languages)),
    )

    out_path = args.out_json.resolve() if args.out_json is not None else (args.out_dir / args.out_json_name).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0


__all__ = [
    "DEFAULT_DATASET_ROOT",
    "DEFAULT_MANIFEST_ROOT",
    "DEFAULT_OUT_DIR",
    "DEFAULT_OUT_JSON_NAME",
    "DEFAULT_SPLITS",
    "SPLIT_DATASET_DIRS",
    "analyze",
    "build_benchmark_characterization",
    "parse_args",
    "parse_splits",
]


if __name__ == "__main__":
    raise SystemExit(main())
