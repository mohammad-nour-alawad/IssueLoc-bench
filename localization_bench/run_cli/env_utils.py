from __future__ import annotations

import os

from .constants import REPO_ROOT


def load_env_from_repo_root() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return

    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


def provider_model_name(model_name: str) -> str:
    model = model_name.strip()
    if not model or "/" in model:
        return model

    provider = (os.environ.get("MSWEA_MODEL_PROVIDER") or os.environ.get("LLM_PROVIDER") or "openai").strip()
    if not provider:
        provider = "openai"
    return f"{provider}/{model}"


def normalize_mini_env() -> None:
    os.environ.setdefault("MSWEA_CONFIGURED", "1")
    os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
    if os.environ.get("LLM_MODEL"):
        os.environ.setdefault("MSWEA_MODEL_NAME", os.environ["LLM_MODEL"])

    if os.environ.get("LLM_API_KEY"):
        os.environ.setdefault("OPENAI_API_KEY", os.environ["LLM_API_KEY"])
    if os.environ.get("LLM_BASE_URL"):
        os.environ.setdefault("OPENAI_BASE_URL", os.environ["LLM_BASE_URL"])

    raw_model_name = os.environ.get("MSWEA_MODEL_NAME") or os.environ.get("LLM_MODEL")
    if raw_model_name:
        os.environ["MSWEA_MODEL_NAME"] = provider_model_name(raw_model_name)


def first_env(*names: str, default: str = "") -> str:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return default


def env_flag(primary: str, fallback: str, default: bool) -> bool:
    raw = first_env(primary, fallback).lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    return default
