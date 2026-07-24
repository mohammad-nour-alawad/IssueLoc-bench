# localization_bench

Core benchmark package for IssueLoc-Bench.

Primary interface is CLI-driven (`issueloc-bench`), not a stable public Python API.

## Main commands

```bash
issueloc-bench --help
```

Key subcommands:

- `build-issueloc-bench-dataset`
- `eval`
- `run-mini-agent`, `run-mini-agent-all`
- `eval-agent`, `eval-agent-all`

## Inputs

- Tasks: `issueloc_bench_manifest/tasks/<split>.jsonl`
- Labels: `issueloc_bench_manifest/labels/<split>.jsonl`

Supported splits:

- `test`
- `transformed_swe_bench`

## Common workflow

```bash
issueloc-bench build-issueloc-bench-dataset --clean-target --overwrite
issueloc-bench run-mini-agent --split test --workers 20 --resume
issueloc-bench eval-agent --split test
```

## Agent workflow

```bash
issueloc-bench run-mini-agent --split test --workers 20 --resume
issueloc-bench eval-agent --split test
```

If needed, configure Docker sandboxing with `LOC_REPAIR_SANDBOX_*` variables.

## Reporting

```bash
issueloc-bench-export-summaries
issueloc-bench-paired-stats
issueloc-bench-bench-stats
issueloc-bench-paper-figure
```

Report exports and paired comparisons read mini-agent artifacts from
`localization_bench/out/runs/mini_agent` by default. The paper figure reads the
aggregate report export.
