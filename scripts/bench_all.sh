#!/bin/bash
# Full benchmark, torch-on-GPU vs CUDA backend:  sbatch scripts/slurm_gpu.sh bash scripts/bench_all.sh
set -u
TL=${TL:-60}
python -c "from nsat.cuda import ext; ext()"   # JIT-build the extension outside the timed runs
for n in 200 1000 10000; do
  python scripts/bench.py --n $n --ratio 4.26 --seeds 1 --B 64 256 1024 --d 1 16 64 --device cuda --backend torch cuda --time_limit $TL
done
python scripts/bench.py --n 100000 --ratio 3.5 --seeds 1 --B 64 256 1024 --d 1 16 64 --device cuda --backend torch cuda --time_limit $TL
