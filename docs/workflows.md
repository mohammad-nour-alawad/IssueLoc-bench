# Main Workflows

## 1. Build runtime dataset artifacts

```bash
issueloc-bench build-issueloc-bench-dataset --clean-target --overwrite
```

## 2. Run mini-agent workflow

```bash
issueloc-bench run-mini-agent --split test --workers 20 --resume
issueloc-bench eval-agent --split test
```

## 3. Export paper reports and figure

```bash
issueloc-bench-export-summaries
issueloc-bench-paired-stats
issueloc-bench-bench-stats
issueloc-bench-paper-figure
```

Report exports and paired comparisons read paper run artifacts from
`localization_bench/out/runs/mini_agent` by default. The figure command reads
the aggregate export and writes the API-cost trade-off figure under
`localization_bench/out/reports/figs/`.
