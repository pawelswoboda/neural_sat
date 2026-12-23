#!/bin/bash
# hindsight training of the decoder:  sbatch scripts/slurm_gpu.sh bash scripts/hindsight_gpu.sh <out> [options]
export NSAT_BACKEND=cuda
python -c "from nsat.cuda import ext; ext()"
out=$1; shift
exec python -u scripts/train_hindsight.py --out $out --device cuda "$@"
