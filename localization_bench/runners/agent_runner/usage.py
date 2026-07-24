from __future__ import annotations

from typing import Any

from .parsing import to_float


def merge_usage(*items: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            out[key] = out.get(key, 0.0) + float(value)
    return out


def extract_usage_block(payload: Any) -> dict[str, float]:
    if not isinstance(payload, dict):
        return {}

    out: dict[str, float] = {}

    input_tokens = to_float(payload.get("prompt_tokens"))
    if input_tokens is None:
        input_tokens = to_float(payload.get("input_tokens"))
    if input_tokens is not None:
        out["input_tokens"] = input_tokens

    output_tokens = to_float(payload.get("completion_tokens"))
    if output_tokens is None:
        output_tokens = to_float(payload.get("output_tokens"))
    if output_tokens is not None:
        out["output_tokens"] = output_tokens

    total_tokens = to_float(payload.get("total_tokens"))
    if total_tokens is not None:
        out["total_tokens"] = total_tokens
    elif "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]

    cost = to_float(payload.get("cost_usd"))
    if cost is not None:
        out["cost_usd"] = cost

    steps = to_float(payload.get("agent_steps"))
    if steps is not None:
        out["agent_steps"] = steps

    return out


def extract_usage_from_payload(payload: Any) -> dict[str, float]:
    if not isinstance(payload, dict):
        return {}

    out: dict[str, float] = {}

    info = payload.get("info")
    if isinstance(info, dict):
        model_stats = info.get("model_stats")
        if isinstance(model_stats, dict):
            cost = to_float(model_stats.get("instance_cost"))
            if cost is not None:
                out["cost_usd"] = cost

            api_calls = to_float(model_stats.get("api_calls"))
            if api_calls is not None:
                out["agent_steps"] = api_calls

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
            usage = extract_usage_block(response.get("usage"))
            if usage:
                message_usage = merge_usage(message_usage, usage)
        out = {**out, **{k: v for k, v in message_usage.items() if k not in out}}

    usage_obj = payload.get("usage")
    if isinstance(usage_obj, dict):
        for key, value in extract_usage_block(usage_obj).items():
            out.setdefault(key, value)

    for key, value in extract_usage_block(payload).items():
        out.setdefault(key, value)

    if "total_tokens" not in out:
        input_tokens = to_float(out.get("input_tokens"))
        output_tokens = to_float(out.get("output_tokens"))
        if input_tokens is not None and output_tokens is not None:
            out["total_tokens"] = input_tokens + output_tokens

    return {k: float(v) for k, v in out.items() if to_float(v) is not None}


def usage_complete(usage: dict[str, float]) -> bool:
    return to_float(usage.get("total_tokens")) is not None and to_float(usage.get("agent_steps")) is not None
