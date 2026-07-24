from __future__ import annotations

import argparse

from .parser_sections import (
    add_agent_eval_parsers,
    add_agent_run_parsers,
    add_dataset_parser,
    add_eval_parsers,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Short commands for localization_bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    add_eval_parsers(sub)
    add_agent_run_parsers(sub)
    add_agent_eval_parsers(sub)
    add_dataset_parser(sub)
    return parser
