# Contributing to IssueLoc-Bench

## Scope
IssueLoc-Bench is a research toolkit and benchmark, not a stable general-purpose library.
Contributions should prioritize:

- reproducibility,
- CLI workflow stability,
- clear evaluation outputs,
- low-risk, incremental improvements.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[agent,stats,dev]"
```

If you do not need agent or plotting features, `pip install -e .` is sufficient.

## Before opening a PR

1. Run unit tests:

```bash
python3 -m unittest discover -s localization_bench/tests -p "test_*.py"
```

2. Verify the main CLI still works:

```bash
issueloc-bench --help
```

3. If you changed evaluation/reporting logic, include a short note about expected output changes.

## Pull request guidelines

- Keep changes focused; avoid broad refactors.
- Preserve existing command behavior unless explicitly changing it.
- Add or update docs when adding new flags, files, or workflow steps.
- Include migration notes when backward compatibility changes.

## Reporting issues

When filing an issue, include:

- command used,
- full error message,
- OS and Python version,
- relevant input files/paths.

This project contains experimental components; behavioral changes across 0.x versions are possible.
