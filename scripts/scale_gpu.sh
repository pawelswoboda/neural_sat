#!/bin/bash
# throughput, time split and peak memory by number of trails: heuristic, then the decoder ($CKPT)
R=~/repo/neural_sat
python -c "from nsat.cuda import ext; ext()"
TL=${TL:-20}
for n in ${NS:-250 1000}; do
  echo "## heuristic n=$n"; python -u scripts/bench.py --n $n --seeds 1 --B ${HB:-32 256 1024 4096 16384} --d 16 --device cuda --backend cuda --time_limit $TL
  echo "## decoder n=$n";   python -u scripts/bench.py --n $n --seeds 1 --B ${DB:-32 128 512} --d 16 --device cuda --backend cuda --time_limit $TL --ckpt ${CKPT:-$R/runs/imit_large_mean.pt}
done
# short runs: the same trails before the clause DB has grown
echo "## heuristic n=1000, 3 s"; python -u scripts/bench.py --n 1000 --seeds 1 --B ${HB:-32 256 1024 4096 16384} --d 16 --device cuda --backend cuda --time_limit 3
echo finished
