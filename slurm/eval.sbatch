#!/bin/bash
# Serve an open-weight model with vLLM on one node, then run the task manifest against it.
# Everything runs offline: the model and tasks must already be in the project area.
# Submit:
#   sbatch -A "$BSC_PROJECT" --export=ALL,MODEL_DIR=/gpfs/projects/<group>/models/<model>,\
#MANIFEST=/gpfs/projects/<group>/tasks/tasks.json,LABEL=<model-name> slurm/eval.sbatch
#SBATCH --job-name=creovum-eval
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
: "${MODEL_DIR:?set MODEL_DIR}" "${MANIFEST:?set MANIFEST}" "${LABEL:?set LABEL}"
SIF="${SIF:-$PWD/creovum-hpc.sif}"
PORT="${PORT:-8000}"
OUT="${OUT:-$PWD/results/${LABEL}-${SLURM_JOB_ID}.jsonl}"
mkdir -p "$(dirname "$OUT")" logs

module load singularity
singularity exec --nv "$SIF" vllm serve "$MODEL_DIR" \
    --served-model-name "$LABEL" --tensor-parallel-size 4 \
    --host 127.0.0.1 --port "$PORT" > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 180); do
    if singularity exec "$SIF" python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=2)" 2>/dev/null; then
        break
    fi
    kill -0 "$VLLM_PID" || { echo "vLLM exited early"; tail -50 "logs/vllm-${SLURM_JOB_ID}.log"; exit 1; }
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1" OPENAI_API_KEY=local MODEL_NAME="$LABEL"
# Each task's working folder is kept as the product, to be pulled back and tested again off the cluster.
PRODUCTS="${PRODUCTS:-$PWD/products/${LABEL}-${SLURM_JOB_ID}}"
singularity exec --nv --bind "$(dirname "$MANIFEST")" "$SIF" python3 /opt/creovum/harness/run_eval.py \
    --manifest "$MANIFEST" --out "$OUT" --label "$LABEL" --products "$PRODUCTS"
sha256sum "$OUT" "$PRODUCTS"/*.tar.gz
