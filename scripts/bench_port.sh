#!/bin/bash
# heuristic policy, CUDA backend: throughput by trails and variables
python -c "from nsat.cuda import ext; ext()"
for n in 250 1000 4000; do
  python -u scripts/bench.py --n $n --seeds 1 --B 32 256 2048 --d 16 --device cuda --backend cuda --time_limit 30 | tail -n +1
done
python -u scripts/bench.py --n 100000 --seeds 1 --B 1024 --d 16 --device cuda --backend cuda --time_limit 60
echo finished
