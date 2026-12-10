#!/bin/bash
# Serve an open-weight model with vLLM on one node, then run the task manifest against it.
# Everything runs offline: the image, the model and the tasks must already be in the project area.
# Submit from the project area's creovum-hpc folder (scripts/bridge.py does this):
#   sbatch -A "$BSC_ACCOUNT" --export=ALL,PROFILE=models/<model>.env,MODEL_DIR=<area>/models/<label>,\
#MANIFEST=<area>/tasks/<name>/tasks.json slurm/eval.sbatch
# The profile names the model (LABEL) and its vLLM flags (SERVE_ARGS); see models/.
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
: "${PROFILE:?set PROFILE}" "${MODEL_DIR:?set MODEL_DIR}" "${MANIFEST:?set MANIFEST}"
# shellcheck source=/dev/null
. "$PROFILE"
: "${LABEL:?the profile sets LABEL}" "${SERVE_ARGS:?the profile sets SERVE_ARGS}"
SIF="${SIF:-$PWD/creovum-hpc.sif}"
PORT="${PORT:-8000}"
JOB="${SLURM_JOB_ID:?run under Slurm}"
OUT="${OUT:-$PWD/results/${LABEL}-${JOB}.jsonl}"
# Each task's working folder is kept as the product, to be pulled back and tested again off the cluster.
PRODUCTS="${PRODUCTS:-$PWD/products/${LABEL}-${JOB}}"
mkdir -p "$(dirname "$OUT")" logs
[ -f "$MODEL_DIR/SHA256SUMS" ] && (cd "$MODEL_DIR" && sha256sum --quiet -c SHA256SUMS) \
    || { echo "The model in $MODEL_DIR is missing or does not match its SHA256SUMS."; exit 1; }

module load singularity
echo "model $LABEL from $MODEL_DIR, image $(sha256sum "$SIF" | cut -c1-16)"
# shellcheck disable=SC2086 # SERVE_ARGS is a list of flags
singularity exec --nv --bind "$MODEL_DIR" "$SIF" vllm serve "$MODEL_DIR" --served-model-name "$LABEL" \
    --host 127.0.0.1 --port "$PORT" $SERVE_ARGS > "logs/vllm-${JOB}.log" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

# A large model takes a while to load; give it up to forty minutes.
started=0
for _ in $(seq 1 240); do
    if singularity exec "$SIF" python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=2)" 2>/dev/null; then
        started=1
        break
    fi
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited early"; tail -50 "logs/vllm-${JOB}.log"; exit 1; }
    sleep "${WAIT_SECONDS:-10}"
done
[ "$started" = 1 ] || { echo "vLLM did not answer in forty minutes"; tail -50 "logs/vllm-${JOB}.log"; exit 1; }
echo "vLLM is serving $LABEL"

export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1" OPENAI_API_KEY=local MODEL_NAME="$LABEL"
singularity exec --nv --bind "$(dirname "$MANIFEST")" "$SIF" python3 /opt/creovum/harness/run_eval.py \
    --manifest "$MANIFEST" --out "$OUT" --label "$LABEL" --products "$PRODUCTS"
(cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")") > "$OUT.sha256"
echo "done: $OUT"
