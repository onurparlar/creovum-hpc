# creovum-hpc

HPC component of **Creovum Factory**, EuroHPC AI Factory Playground project `EHPC-AIF-2026PG01-2444` on MareNostrum 5 ACC (BSC).

Creovum is a software-delivery platform. A user describes a software task, a coding agent produces a change in an isolated runner, and an independent harness accepts or rejects it against fixed acceptance tests. The product runs as a SaaS on a conventional EU server. This repository holds the part that runs on the supercomputer. The platform itself is closed source.

## What runs on MareNostrum 5

```
 SaaS server (EU VPS)                     MareNostrum 5 ACC
 ────────────────────                     ──────────────────────────────
 tasks + acceptance tests ──rsync──▶ transfer*.bsc.es ──▶ /gpfs/projects
 model weights (pre-fetched)                    │
                                                ▼
                                   sbatch slurm/eval.sbatch  (acc_ehpc, 1 node, 4 GPUs)
                                     ├─ vLLM serves the model on 127.0.0.1
                                     └─ harness/run_eval.py runs each task:
                                          agent command → acceptance test → JSON line
 results.jsonl + sha256  ◀──rsync──────────────┘
```

- **Batch only.** No live customer traffic is served from the supercomputer. Jobs evaluate open-weight coding models as agents on fixed benchmark tasks.
- **Offline.** Compute nodes are treated as having no internet. Images, model weights and tasks are copied in beforehand. The container sets the Hugging Face libraries offline.
- **No customer data.** Only benchmark tasks written or licensed for this purpose are used.
- **Every attempt counts.** Failed and timed-out tasks stay in the results. Results are never overwritten.

## Layout

| Path | Purpose |
|---|---|
| `container/creovum-hpc.def` | Singularity image based on a pinned vLLM image (CUDA, Hopper SM90), with PHP 8.2, PHPUnit 9 and the coding agent in its own environment |
| `slurm/smoke.sbatch` | 15-minute `acc_debug` check: four GPUs visible, PyTorch matmul on GPU |
| `slurm/eval.sbatch` | `acc_ehpc` job: serve the model a profile names, run the manifest |
| `models/*.env` | Model profiles: Hugging Face id pinned to a commit, served name, vLLM flags |
| `harness/run_eval.py` | Standard-library task runner: agent turns with test feedback, protected acceptance tests, allowed write paths, one JSON line and one product archive per task |
| `harness/swe_agent.py` | Coding agent for one turn: Mini-SWE-Agent 2.4.6 against the model vLLM serves on `127.0.0.1` |
| `examples/` | One-task manifest that exercises the served model end to end |
| `scripts/fetch_model.py` | Download a profile's model at its commit, every file checked against Hugging Face's SHA-256, written with `SHA256SUMS` |
| `scripts/bridge.py` | From the SaaS server: copy image, model and tasks in, `sbatch`, `sacct`, pull results and products back with every digest checked |
| `scripts/transfer.sh` | `rsync` through a BSC transfer node, push or pull |
| `tests/` | Harness tests (`python -m pytest tests`) |

## Models

| Profile | Model | Size | Licence |
|---|---|---|---|
| `qwen3.8-flash-next-fp8` | Qwen3.8-Flash-Next FP8, 176B total, 6B active, TP4 with expert parallelism | 185.6 GB | Qwen Community 1.0: measured here only; serving it as a service needs a separate licence |
| `qwen3-coder-next-fp8` | Qwen3-Coder-Next FP8, 80B total, 3B active, TP2 | 80.4 GB | Apache 2.0 |

The image pins vLLM 0.32.0 on CUDA 12.9 by digest; the top of `container/creovum-hpc.def` says how to build with 0.35.0 on CUDA 13 once the nodes' driver allows it.

## Usage

On the SaaS server, with Apptainer and internet:

```bash
sudo apptainer build creovum-hpc.sif container/creovum-hpc.def      # %test runs the tests inside the image
python3 scripts/fetch_model.py models/qwen3-coder-next-fp8.env /srv/hpc/models
```

`scripts/bridge.py` reads `~/.config/creovum-hpc/bsc.env` (`BSC_USER`, `BSC_ACCOUNT`, `BSC_AREA`) and does the rest:

```bash
scripts/bridge.py prepare
scripts/bridge.py push-image creovum-hpc.sif
scripts/bridge.py smoke
scripts/bridge.py push-model /srv/hpc/models/qwen3-coder-next-fp8
scripts/bridge.py push-tasks <export> bench-1
scripts/bridge.py submit models/qwen3-coder-next-fp8.env bench-1 [--debug]
scripts/bridge.py status <job>
scripts/bridge.py collect <job> <folder>
```

`eval.sbatch` refuses a model whose files do not match its `SHA256SUMS`, waits up to forty minutes for vLLM, and writes
`results/<label>-<job>.jsonl` with its SHA-256.

A task in the manifest may set `turns` (the agent runs again after a failed test and reads the end of its output from
`$CREOVUM_FEEDBACK`), `protect` (paths put back to their originals before every test run, such as the acceptance tests)
and `write_paths` (a change anywhere else fails the task). Each task's working folder is kept as
`products/<label>-<job>/<id>.tar.gz` with its SHA-256, to be pulled back and tested again off the cluster.

A result row looks like this:

```json
{"id": "hello", "label": "<model>", "agent_exit": 0, "agent_seconds": 3.2, "timed_out": false,
 "test_exit": 0, "test_seconds": 0.1, "passed": true, "turns_used": 1, "outside": [],
 "input_tokens": 1834, "output_tokens": 96, "diff_sha256": null, "product_sha256": "…"}
```

## Acknowledgement

> We acknowledge the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC supercomputer MareNostrum 5, hosted by the Barcelona Supercomputing Center (BSC), Spain, through the EuroHPC AI Factory Playground call (project EHPC-AIF-2026PG01-2444).
