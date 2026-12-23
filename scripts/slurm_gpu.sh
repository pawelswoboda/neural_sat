#!/bin/bash
# Run a command on a cluster GPU with the shared ~/.venv (CUDA torch) and nvcc on PATH.
#   sbatch scripts/slurm_gpu.sh python -m pytest -q      (or via snapshot_submit.sh)
#SBATCH --job-name=nsat
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm_%j.out
set -euo pipefail
source ~/.venv/bin/activate
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
cd "${CODE_DIR:-.}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), code: $(pwd)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec "$@"
