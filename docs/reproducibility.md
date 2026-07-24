# Reproducibility Guide

This repository separates:

- benchmark manifests (`issueloc_bench_manifest/`),
- runtime dataset artifacts (`issueloc-bench-dataset/`),
- generated outputs (`localization_bench/out/`).

## Clean setup

1. Install dependencies (see [installation.md](installation.md)).
2. Configure `.env`.
3. Build runtime artifacts:

```bash
issueloc-bench build-issueloc-bench-dataset --clean-target --overwrite
```

## Reproduce benchmark runs

```bash
issueloc-bench run-mini-agent-all --workers 20 --resume
```

This runs both the 500-task random-repository arm (`test`) and the 499-task
SWE-bench Verified-derived arm (`transformed_swe_bench`).

## Reproduce evaluations and paper artifacts

```bash
issueloc-bench eval-agent-all
issueloc-bench-export-summaries
issueloc-bench-paired-stats
issueloc-bench-bench-stats
issueloc-bench-paper-figure
```

Expected outputs are under `localization_bench/out/reports/`, including:

- `exports/run_summary_md_ignored_full.csv`
- `paired_stats/paired_differences.csv`
- `paired_stats/paired_differences.json`
- `paired_stats/paired_differences.md`
- `paired_stats/paired_differences.tex`
- `bench_stats/bench_stats_summary.json`
- `figs/cross_arm_quality_api_cost_tradeoff.png`

## Run artifacts

The runner writes per-instance trajectories and summaries under
`localization_bench/out/runs/mini_agent`. Report exports and paired comparisons
read that layout by default. If compatible summaries are stored elsewhere,
pass their location to `issueloc-bench-export-summaries --mini-runs-root`.

The paired model analysis uses evaluator-defined per-instance outcomes rather
than aggregate summary rows. Its defaults reproduce the paper analysis:
markdown/text-like paths ignored, explorer-minus-GLM-4.7-Flash differences,
10,000 paired percentile-bootstrap resamples, seed 1729, two-sided exact
McNemar tests for binary outcomes, and a repository-clustered bootstrap
sensitivity analysis. Each output row records the paired instance and
repository counts used for that comparison.

## Docker sandboxing

Agent workflows can run with per-instance sandboxing (`LOC_REPAIR_SANDBOX_MODE=docker`).

The OpenAI-compatible vLLM services used for the model comparison are
documented in [`llm_deployment/`](../llm_deployment/README.md). Each model is an
opt-in Compose profile because the recorded configurations share GPU devices.
