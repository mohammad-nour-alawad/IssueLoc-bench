from __future__ import annotations

import argparse
from pathlib import Path

from .runner import AdapterRunner

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[3]
DEFAULT_MINI_CONFIG_PATH = REPO_ROOT / "localization_bench" / "config" / "localization.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adapter to run mini agent for one localization task instance")
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--trace-file", type=Path, required=True)
    parser.add_argument("--prediction-file", type=Path, required=True)
    parser.add_argument(
        "--issue-mode",
        choices=["title_body", "title_body_comments"],
        default="title_body_comments",
    )
    parser.add_argument(
        "--mini-cmd-template",
        required=True,
        help=(
            "Command template for mini agent. Placeholders: {workspace}, {instance_id}, "
            "{issue_title}, {issue_body}, {issue_text}, {issue_comments}, {task_file}, "
            "{trace_file}, {prediction_file}, {agent_prompt}, {mini_config_path}, "
            "{q_mini_config_path}"
        ),
    )
    parser.add_argument(
        "--mini-config-path",
        type=Path,
        default=DEFAULT_MINI_CONFIG_PATH,
        help="Path to mini-swe-agent config file for localization prompts",
    )
    parser.add_argument("--agent-timeout", type=int, default=600)
    return parser.parse_args()


def resolve_mini_config_path(config_path: Path) -> Path:
    path = config_path.expanduser()
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    return path


def main() -> int:
    args = parse_args()
    mini_config_path = resolve_mini_config_path(args.mini_config_path)
    runner = AdapterRunner(args=args, mini_config_path=mini_config_path)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
