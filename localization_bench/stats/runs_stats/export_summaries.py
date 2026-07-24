#!/usr/bin/env python3
"""Export run-level JSON/CSV summaries for benchmark runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

THIS_FILE = Path(__file__).resolve()

SPLIT_TRANSFORMED = "transformed_swe_bench"
SUPPORTED_SPLITS = ("test", SPLIT_TRANSFORMED)

DATASET_GROUP_OUR = "our_dataset"
DATASET_GROUP_TRANSFORMED = "swe_transformed"

META_KEYS_EXCLUDED = frozenset({"command", "runs_dir", "created_at", "updated_at"})


def _find_localization_dir(start: Path) -> Path:
    for candidate in start.parents:
        if (candidate / "common.py").exists() and (candidate / "evaluate.py").exists():
            return candidate
    raise RuntimeError(f"Could not locate localization_bench root from: {start}")


LOCALIZATION_DIR = _find_localization_dir(THIS_FILE)
if __package__ in {None, ""}:
    repo_root = LOCALIZATION_DIR.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from localization_bench.common import read_json  # type: ignore
    from localization_bench.evaluate import _load_rows, evaluate_localization  # type: ignore
else:
    from ...common import read_json
    from ...evaluate import _load_rows, evaluate_localization


DEFAULT_MINI_RUNS_ROOT = Path("localization_bench/out/runs/mini_agent")
DEFAULT_LABELS_ROOT = Path("issueloc_bench_manifest/labels")
DEFAULT_OUT_DIR = Path("localization_bench/out/reports/exports")


@dataclass(frozen=True)
class ReportSpec:
    name: str
    run_roots: tuple[Path, ...]
    dataset_group: str
    ignore_md_changes: bool
    out_subdir: str
    json_name: str
    csv_name: str


def _meta_path_for(run_path: Path) -> Path:
    return run_path.with_suffix(run_path.suffix + ".meta.json")


def _read_json_if_nonempty(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    payload = read_json(path)
    return payload if isinstance(payload, dict) else None


def _read_jsonl_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    bad_lines = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows, bad_lines


def _dedupe_predictions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str | None], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("instance_id") or ""), row.get("variant_id"))
        if not key[0]:
            continue
        latest[key] = row
    return list(latest.values())


def _flatten(prefix: str, payload: dict[str, Any], out: dict[str, Any]) -> None:
    for key, value in payload.items():
        clean_key = f"{prefix}{key}"
        if isinstance(value, dict):
            _flatten(f"{clean_key}.", value, out)
        elif isinstance(value, list):
            out[clean_key] = json.dumps(value, ensure_ascii=True)
        else:
            out[clean_key] = value


def _sanitize_meta(meta: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in meta.items() if key not in META_KEYS_EXCLUDED}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                columns.append(key)
                seen.add(key)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _deduce_split(path: Path) -> str:
    stem = path.stem.lower()
    for split in SUPPORTED_SPLITS:
        if split in stem:
            return split
    return "unknown"


def _deduce_provider(path: Path) -> str:
    parent = path.parent
    if parent.name and parent.name != "runs":
        return parent.name
    return "unknown"


def _resolve_runs_dir(run_path: Path, out_root: Path) -> Path | None:
    meta_path = _meta_path_for(run_path)
    if meta_path.exists():
        meta = _read_json_if_nonempty(meta_path) or {}
        runs_dir = meta.get("runs_dir")
        if isinstance(runs_dir, str) and runs_dir.strip():
            candidate = (out_root / runs_dir).resolve()
            out_root_resolved = out_root.resolve()
            if (candidate == out_root_resolved or out_root_resolved in candidate.parents) and candidate.is_dir():
                return candidate

    sibling_dir = run_path.with_suffix("")
    if sibling_dir.exists() and sibling_dir.is_dir():
        return sibling_dir
    return None


def _iter_run_paths(run_roots: tuple[Path, ...]) -> list[Path]:
    all_paths: list[Path] = []
    for root in run_roots:
        if root.exists():
            all_paths.extend(sorted(root.glob("*.jsonl")))

    unique: dict[str, Path] = {}
    for path in all_paths:
        unique[str(path.resolve())] = path
    return sorted(unique.values(), key=lambda item: str(item.resolve()))


def _include_split(dataset_group: str, split: str) -> bool:
    if dataset_group == DATASET_GROUP_OUR:
        return split == "test"
    if dataset_group == DATASET_GROUP_TRANSFORMED:
        return split == SPLIT_TRANSFORMED
    raise ValueError(f"Unsupported dataset group: {dataset_group}")


def _build_report(spec: ReportSpec, *, labels_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runs_json: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for run_path in _iter_run_paths(spec.run_roots):
        split = _deduce_split(run_path)
        if not _include_split(spec.dataset_group, split):
            continue

        run_id = run_path.name[: -len(".jsonl")]
        raw_meta = _read_json_if_nonempty(_meta_path_for(run_path)) or {}
        meta = _sanitize_meta(raw_meta)
        provider = _deduce_provider(run_path)

        preds_all, bad_jsonl_lines = _read_jsonl_records(run_path)
        preds = _dedupe_predictions(preds_all)

        out_root = run_path.parents[2]
        runs_dir = _resolve_runs_dir(run_path, out_root)

        label_path = labels_root / f"{split}.jsonl"
        labels = _load_rows(label_path) if label_path.exists() else {}
        warnings: list[str] = []
        if bad_jsonl_lines:
            warnings.append(f"bad_jsonl_lines={bad_jsonl_lines}")

        if labels:
            metrics = evaluate_localization(
                labels,
                preds,
                runs_dir=runs_dir,
                ignore_md_changes=spec.ignore_md_changes,
            )
            status = "ok"
        else:
            metrics = None
            status = "missing_labels"

        eval_warning = "; ".join(warnings) if warnings else None

        run_payload: dict[str, Any] = {
            "run_id": run_id,
            "raw_rows": len(preds_all),
            "deduped_rows": len(preds),
            "status": status,
            "split": split,
            "provider": provider,
            "ignore_md_changes": spec.ignore_md_changes,
            "eval_warning": eval_warning,
            "meta": meta,
            "metrics": metrics,
        }
        runs_json.append(run_payload)

        csv_row: dict[str, Any] = {
            "report_name": spec.name,
            "run_id": run_id,
            "raw_rows": run_payload["raw_rows"],
            "deduped_rows": run_payload["deduped_rows"],
            "status": status,
            "split": split,
            "provider": provider,
            "ignore_md_changes": spec.ignore_md_changes,
            "eval_warning": eval_warning,
            "model": meta.get("model"),
            "issue_mode": meta.get("issue_mode"),
            "timeout": meta.get("timeout"),
            "workers": meta.get("workers"),
            "resume": meta.get("resume"),
            "run_name": meta.get("run_name"),
        }
        if isinstance(metrics, dict):
            _flatten("metrics.", metrics, csv_row)
        _flatten("meta.", meta, csv_row)
        csv_rows.append(csv_row)

    payload = {
        "report_name": spec.name,
        "ignore_md_changes": spec.ignore_md_changes,
        "dataset_group": spec.dataset_group,
        "runs_count": len(runs_json),
        "runs": runs_json,
    }
    return payload, csv_rows


def build_report_specs(mini_runs_root: Path) -> list[ReportSpec]:
    specs: list[ReportSpec] = []
    provider_rows = [("mini_agent", mini_runs_root, "mini-agent")]
    dataset_rows = [
        (DATASET_GROUP_OUR, "our-dataset"),
        (DATASET_GROUP_TRANSFORMED, "swe-transformed"),
    ]

    for provider_name, run_root, provider_slug in provider_rows:
        for dataset_group, dataset_slug in dataset_rows:
            out_subdir = f"{provider_slug}-{dataset_slug}"
            base_name = f"{provider_name}_{dataset_group}"
            for ignore_md_changes in (False, True):
                suffix = "_md_ignored" if ignore_md_changes else ""
                specs.append(
                    ReportSpec(
                        name=f"{base_name}{suffix}",
                        run_roots=(run_root,),
                        dataset_group=dataset_group,
                        ignore_md_changes=ignore_md_changes,
                        out_subdir=out_subdir,
                        json_name=f"run_summary{suffix}.json",
                        csv_name=f"run_summary{suffix}.csv",
                    )
                )
    return specs


def export_reports(
    *,
    mini_runs_root: Path,
    labels_root: Path,
    out_dir: Path,
) -> Path:
    """Export all report specs and return combined md-ignored CSV path."""
    if not mini_runs_root.exists():
        raise FileNotFoundError(f"mini-agent runs root does not exist: {mini_runs_root}")

    report_specs = build_report_specs(mini_runs_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_ignored_full_rows: list[dict[str, Any]] = []
    for spec in report_specs:
        payload, csv_rows = _build_report(spec, labels_root=labels_root)
        report_dir = out_dir / spec.out_subdir
        report_dir.mkdir(parents=True, exist_ok=True)

        json_path = report_dir / spec.json_name
        csv_path = report_dir / spec.csv_name
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=True, indent=2)
        _write_csv(csv_path, csv_rows)

        if spec.ignore_md_changes:
            md_ignored_full_rows.extend(csv_rows)

        print(f"[{spec.name}] Wrote JSON: {json_path}")
        print(f"[{spec.name}] Wrote CSV : {csv_path}")

    md_ignored_full_csv = out_dir / "run_summary_md_ignored_full.csv"
    _write_csv(md_ignored_full_csv, md_ignored_full_rows)
    print(f"[md_ignored_full] Wrote CSV : {md_ignored_full_csv}")
    return md_ignored_full_csv


export_all_run_reports = export_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export run-level JSON and CSV summaries.")
    parser.add_argument(
        "--mini-runs-root",
        type=Path,
        default=DEFAULT_MINI_RUNS_ROOT,
        help="Directory containing mini-agent run files (*.jsonl + *.jsonl.meta.json).",
    )
    parser.add_argument(
        "--labels-root",
        type=Path,
        default=DEFAULT_LABELS_ROOT,
        help="Directory containing labels split files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for report files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    export_reports(
        mini_runs_root=args.mini_runs_root,
        labels_root=args.labels_root,
        out_dir=args.out_dir,
    )
    return 0


__all__ = [
    "DEFAULT_MINI_RUNS_ROOT",
    "DEFAULT_LABELS_ROOT",
    "DEFAULT_OUT_DIR",
    "ReportSpec",
    "build_report_specs",
    "export_all_run_reports",
    "export_reports",
]


if __name__ == "__main__":
    raise SystemExit(main())
