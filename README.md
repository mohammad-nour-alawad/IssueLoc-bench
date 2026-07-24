# IssueLoc-Bench

CLI-first research toolkit for repository-grounded, file-level issue localization benchmarking.

IssueLoc-Bench is designed for benchmark runs, artifact evaluation, and comparative analysis of agent-based localization runs. It is installable, but still experimental (`0.x`), and interfaces may evolve.

## What this repository provides

- `localization_bench/`: core benchmark workflows, evaluators, and reporting scripts.
- `issueloc_bench_manifest/`: benchmark task/label manifests (`test`, `transformed_swe_bench`).
- `llm_deployment/`: recorded OpenAI-compatible model-serving profiles.
- `docs/`: focused guides for installation, workflows, and reproducibility.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Optional extras:

```bash
pip install -e ".[agent]"   # mini-agent workflow dependencies
pip install -e ".[stats]"   # plotting/statistics dependencies
```

The `issueloc-bench*` commands below are installed by the editable install.

Configure environment:

```bash
cp .env.example .env
# edit .env
```

At minimum set:

- `LLM_BASE_URL`
- `LLM_MODEL`
- `LLM_API_KEY`

## Quickstart

Build runtime dataset artifacts and run a minimal evaluation:

```bash
issueloc-bench build-issueloc-bench-dataset --clean-target --overwrite
issueloc-bench run-mini-agent --split test --workers 20 --resume
issueloc-bench eval-agent --split test
```

## Main workflows

### Dataset/manifest build

```bash
issueloc-bench build-issueloc-bench-dataset --clean-target --overwrite
```

### Agent-based runs

```bash
issueloc-bench run-mini-agent --split test --workers 20 --resume
issueloc-bench eval-agent --split test
```

Optional Docker sandboxing is controlled by `LOC_REPAIR_SANDBOX_*` variables.

## Expected outputs

Primary generated outputs are under `localization_bench/out/`:

- run outputs: `localization_bench/out/runs/`
- report exports: `localization_bench/out/reports/exports/`
- figures: `localization_bench/out/reports/figs/`

## Reproducibility / paper artifacts

Generate the paper's aggregate exports, benchmark statistics, paired
model-comparison uncertainty, and API-cost figure:

```bash
issueloc-bench-export-summaries
issueloc-bench-paired-stats
issueloc-bench-bench-stats
issueloc-bench-paper-figure
```

`issueloc-bench-paired-stats` reads the per-instance run JSONL and label
manifests, then writes paired instance-bootstrap and repository-clustered
sensitivity results to `localization_bench/out/reports/paired_stats/`. The
figure command reads the aggregate export and reproduces
`localization_bench/out/reports/figs/cross_arm_quality_api_cost_tradeoff.png`.

See:

- [docs/reproducibility.md](docs/reproducibility.md)
- [localization_bench/stats/README.md](localization_bench/stats/README.md)

## Repository structure

```text
.
├── localization_bench/      # benchmark code and CLIs
├── issueloc_bench_manifest/ # task + label manifests
├── llm_deployment/          # recorded model-serving profiles
├── docs/                    # workflow and reproducibility guides
└── pyproject.toml           # package metadata and CLI entry points
```

## Development

```bash
pip install -e ".[all]"
python3 -m unittest discover -s localization_bench/tests -p "test_*.py"
```

## Authors

- Mohammad Nour Al Awad ([MohammadNourAlAwad@itmo.ru](mailto:MohammadNourAlAwad@itmo.ru))
- Sergey Ivanov ([svivanov@itmo.ru](mailto:svivanov@itmo.ru))
- ITMO University

## Citation

Use [CITATION.cff](CITATION.cff) for citation metadata.

## License

This project is licensed under the [MIT License](LICENSE).
