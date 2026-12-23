#!/bin/bash
# GPU throughput by number of trails and variables, heuristic and trained decoder
R=~/repo/neural_sat
for n in 250 1000 4000; do
  echo "## heuristic n=$n"; python -u scripts/bench.py --n $n --seeds 1 --B 32 256 2048 8192 --d 16 --device cuda --backend cuda --time_limit 30
  echo "## decoder n=$n";   python -u scripts/bench.py --n $n --seeds 1 --B 32 256 2048 --d 16 --device cuda --backend cuda --time_limit 30 --ckpt $R/runs/imit_large_mean.pt
done
echo finished
