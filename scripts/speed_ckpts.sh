#!/bin/bash
# decoder throughput of the given checkpoints on one GPU (greedy, blocks of 16)
python -c "from nsat.cuda import ext; ext()"
for c in "$@"; do for n in ${NS:-250 1000}; do
  echo "## $c n=$n"; python -u scripts/bench.py --n $n --seeds 1 --B ${DB:-32 128 512} --d 16 --device cuda --backend cuda --time_limit ${TL:-20} --ckpt $c
done; done
echo finished
