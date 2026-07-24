from __future__ import annotations

import os
from typing import Any, Optional

from ...common import safe_text


def safe_predicted_files(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        path = item.strip()
        if not path or path in seen:
            continue
        seen.add(path)
        out.append(path)
    return out


def to_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def env_flag(name: str, default: bool) -> bool:
    raw = safe_text(os.environ.get(name)).lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    return default


def parse_optional_float(raw: str) -> Optional[float]:
    text = safe_text(raw)
    if not text:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"invalid float value: {raw}") from exc


def parse_optional_int(raw: str) -> Optional[int]:
    text = safe_text(raw)
    if not text:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"invalid integer value: {raw}") from exc


def parse_csv_set(raw: str) -> set[str]:
    out: set[str] = set()
    for chunk in raw.split(","):
        key = safe_text(chunk)
        if key:
            out.add(key)
    return out
