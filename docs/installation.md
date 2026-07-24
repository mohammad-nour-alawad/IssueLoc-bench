# Installation

## Requirements

- Python 3.10+
- `git`
- Docker (optional; required for sandboxed agent runs)

## Editable install (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

This installs the `issueloc-bench*` console commands used by the workflow docs.

## Optional extras

- Agent workflow support:

```bash
pip install -e ".[agent]"
```

- Plotting/statistics extras:

```bash
pip install -e ".[stats]"
```

- Full development environment:

```bash
pip install -e ".[all]"
```

## Environment setup

```bash
cp .env.example .env
```

Edit `.env` and set at least:

- `LLM_BASE_URL`
- `LLM_MODEL`
- `LLM_API_KEY`

Docker sandboxing is off by default. To enable it, uncomment `LOC_REPAIR_SANDBOX_MODE=docker` in `.env` and review the remaining `LOC_REPAIR_SANDBOX_*` values for your machine.
