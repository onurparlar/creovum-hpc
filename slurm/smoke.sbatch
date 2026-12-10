#!/bin/bash
# Smoke test: the image starts, sees four GPUs, and PyTorch can use them.
# Submit: sbatch -A "$BSC_PROJECT" slurm/smoke.sbatch
#SBATCH --job-name=creovum-smoke
#SBATCH --qos=acc_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
SIF="${SIF:-$PWD/creovum-hpc.sif}"

module load singularity
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
singularity exec --nv "$SIF" python3 - <<'PY'
import torch, vllm
# A driver older than the image's CUDA needs: the default image (CUDA 12.9) runs from driver 525 on.
print("torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)
n = torch.cuda.device_count()
print("cuda devices:", n)
for i in range(n):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
x = torch.randn(8192, 8192, device="cuda")
torch.cuda.synchronize()
print("matmul ok:", float((x @ x).abs().mean()) > 0)
assert n == 4, "expected four GPUs"
PY
