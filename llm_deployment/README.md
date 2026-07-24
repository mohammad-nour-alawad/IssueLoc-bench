# Research LLM deployment

This directory provides OpenAI-compatible vLLM endpoints for the five models
recorded in the IssueLoc-Bench experiment artifacts:

| Compose profile | Hugging Face model | Served model name | GPUs | Default URL |
| --- | --- | --- | ---: | --- |
| `glm47` | `zai-org/GLM-4.7-Flash` | `glm47` | 4 | `http://localhost:5117/v1` |
| `gemma4-e4b` | `google/gemma-4-E4B-it` | `gemma-4-E4B-it` | 4 | `http://localhost:5118/v1` |
| `qwen3-30b` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `Qwen3-30B-A3B-Instruct-2507` | 4 | `http://localhost:5119/v1` |
| `qwen3-coder-30b` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | `Qwen3-Coder-30B-A3B-Instruct` | 4 | `http://localhost:5120/v1` |
| `qwen3-4b` | `Qwen/Qwen3-4B-Instruct-2507` | `Qwen3-4B-Instruct-2507` | 4 | `http://localhost:5121/v1` |

Every service uses four-way tensor parallelism over GPUs 0–3.

The checked-in Compose manifest records the serving images, model identifiers,
tool-call parsers, GPU allocation, and runtime flags used by the experiment
setup. The benchmark package pins mini-swe-agent 1.17.5.

## Requirements

- Linux host with Docker Compose
- NVIDIA driver and NVIDIA Container Toolkit
- Four visible GPUs to reproduce the largest configurations as written
- Hugging Face access to any gated model repositories

## Start one model

Copy the environment template and add a Hugging Face token only when the model
requires one:

```bash
cd llm_deployment
cp .env.example .env
docker compose --profile qwen3-4b up -d
docker compose logs -f qwen3-4b
```

Check the OpenAI-compatible endpoint:

```bash
curl -H "Authorization: Bearer no-key" http://localhost:5121/v1/models
```

Then configure IssueLoc-Bench:

```dotenv
LLM_BASE_URL=http://localhost:5121/v1
LLM_MODEL=openai/Qwen3-4B-Instruct-2507
LLM_API_KEY=no-key
```

Stop the selected service with:

```bash
docker compose --profile qwen3-4b down
```

All services have profiles, so a plain `docker compose up` starts nothing. The
models share GPU assignments and should normally be run one at a time. Adjust
the `device_ids`, `CUDA_VISIBLE_DEVICES`, tensor-parallel size, and host ports in
`compose.yaml` if the deployment host has a different topology. Benchmark
parallelism is controlled separately by IssueLoc-Bench's `--workers` option,
whose default is 20.

## Credentials

Do not move credentials from `tmp` into this directory. If a token from that
file is still active, revoke it and create a replacement.
