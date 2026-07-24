from __future__ import annotations

from .env_utils import load_env_from_repo_root, normalize_mini_env
from .parser import build_parser


def main() -> int:
    load_env_from_repo_root()
    normalize_mini_env()
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))
