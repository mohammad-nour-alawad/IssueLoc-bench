# Stats

`localization_bench/stats/` contains:

- `bench_stats/`: benchmark characterization summaries.
- `runs_stats/`: run exports, paired comparisons, and the paper figure.

## Commands

```bash
issueloc-bench-export-summaries
issueloc-bench-paired-stats
issueloc-bench-bench-stats
issueloc-bench-paper-figure
```

`issueloc-bench-export-summaries` reads mini-agent runs from `localization_bench/out/runs/mini_agent` by default. Use `--mini-runs-root` when exporting runs from a different root.

## File map

- `bench_stats/calc_stats.py`: benchmark composition/statistics summary.
- `runs_stats/export_summaries.py`: JSON/CSV run summary export.
- `runs_stats/paired_model_comparisons.py`: per-instance paired bootstrap,
  repository-clustered bootstrap, and exact McNemar model comparisons.
- `runs_stats/make_model_allocation_figures.py`: paper API-cost trade-off
  figure.

## Paper model-comparison uncertainty

```bash
issueloc-bench-paired-stats
```

This command selects the latest `title_body` artifact for each paper model and
evaluation arm, reconstructs per-instance outcomes with the evaluator's metric
and usage helpers, and compares each lower-cost explorer with GLM-4.7-Flash.
Defaults are 10,000 paired percentile-bootstrap resamples, seed 1729, and 95%
intervals. Binary Hit@1/3/5 and exact-match outcomes receive two-sided exact
McNemar tests with Holm-adjusted values. Repository-clustered intervals
resample the manifest's `repo` clusters while retaining their member instances.

CSV, JSON, Markdown, and LaTeX tables are generated under
`localization_bench/out/reports/paired_stats/`. Differences are explorer minus
GLM-4.7-Flash, so negative time/token differences mean lower observed cost.
Operational metrics use pairwise-complete records.

## Paper API-cost figure

```bash
issueloc-bench-paper-figure
```

This command reads
`localization_bench/out/reports/exports/run_summary_md_ignored_full.csv` and
writes
`localization_bench/out/reports/figs/cross_arm_quality_api_cost_tradeoff.png`.
The public input/output token prices used for the API-equivalent comparison are
recorded in `runs_stats/model_allocation_data.py`.
