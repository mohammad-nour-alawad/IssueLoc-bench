from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..common import read_json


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


def normalize_usage_dict(raw: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}

    input_tokens = to_float(raw.get("input_tokens"))
    if input_tokens is None:
        input_tokens = to_float(raw.get("prompt_tokens"))
    if input_tokens is not None:
        out["input_tokens"] = input_tokens

    output_tokens = to_float(raw.get("output_tokens"))
    if output_tokens is None:
        output_tokens = to_float(raw.get("completion_tokens"))
    if output_tokens is not None:
        out["output_tokens"] = output_tokens

    total_tokens = to_float(raw.get("total_tokens"))
    if total_tokens is not None:
        out["total_tokens"] = total_tokens
    elif "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]

    cost_usd = to_float(raw.get("cost_usd"))
    if cost_usd is not None:
        out["cost_usd"] = cost_usd

    agent_steps = to_float(raw.get("agent_steps"))
    if agent_steps is not None:
        out["agent_steps"] = agent_steps

    return out


def sum_usage(*sources: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for source in sources:
        for metric, value in source.items():
            out[metric] = out.get(metric, 0.0) + value
    return out


def extract_usage_from_traj_payload(payload: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}

    info = payload.get("info")
    if isinstance(info, dict):
        model_stats = info.get("model_stats")
        if isinstance(model_stats, dict):
            cost = to_float(model_stats.get("instance_cost"))
            if cost is not None:
                out["cost_usd"] = cost
            steps = to_float(model_stats.get("api_calls"))
            if steps is not None:
                out["agent_steps"] = steps

    messages = payload.get("messages")
    if isinstance(messages, list):
        message_usage: dict[str, float] = {}
        for message in messages:
            if not isinstance(message, dict):
                continue
            extra = message.get("extra")
            if not isinstance(extra, dict):
                continue
            response = extra.get("response")
            if not isinstance(response, dict):
                continue
            usage = response.get("usage")
            if not isinstance(usage, dict):
                continue
            message_usage = sum_usage(message_usage, normalize_usage_dict(usage))
        for key, value in message_usage.items():
            out.setdefault(key, value)

    usage_obj = payload.get("usage")
    if isinstance(usage_obj, dict):
        for key, value in normalize_usage_dict(usage_obj).items():
            out.setdefault(key, value)

    for key, value in normalize_usage_dict(payload).items():
        out.setdefault(key, value)

    return out


def extract_usage_from_traj(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(payload, dict):
        return {}
    return extract_usage_from_traj_payload(payload)


def extract_usage_from_row(row: dict[str, Any]) -> dict[str, float]:
    usage = row.get("usage")
    if isinstance(usage, dict):
        normalized = normalize_usage_dict(usage)
        if normalized:
            return normalized

    stage_usage = row.get("localization_usage")
    if isinstance(stage_usage, dict):
        normalized = normalize_usage_dict(stage_usage)
        if normalized:
            return normalized

    return normalize_usage_dict(row)
