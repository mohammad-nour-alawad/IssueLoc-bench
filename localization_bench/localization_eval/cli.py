from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluator import evaluate_localization
from .io import collect_predictions, load_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate localization benchmark outputs")
    parser.add_argument("--task-file", type=Path, required=False, help="Public task JSONL file (optional sanity check)")
    parser.add_argument("--labels", type=Path, required=True, help="Private labels JSONL file")
    parser.add_argument("--predictions", type=Path, default=None, help="Prediction JSONL file")
    parser.add_argument("--runs-dir", type=Path, default=None, help="Optional runs dir with <instance_id>/result.json")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.task_file and not args.task_file.exists():
        raise FileNotFoundError(f"task file not found: {args.task_file}")

    labels = load_rows(args.labels)
    preds = collect_predictions(args.predictions, args.runs_dir)
    result = evaluate_localization(labels, preds, runs_dir=args.runs_dir)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=True, indent=2)

    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
