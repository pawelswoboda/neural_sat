#!/bin/bash
# conflicts to solve on held-out 3-SAT, 32 trails in cubes, blocks of 16: heuristic, then every checkpoint given
R=~/repo/neural_sat
export NSAT_BACKEND=cuda NSAT_CADICAL=$R/third_party/cadical/build/cadical
A="--family 3sat --size ${SIZES:-150 200} --seeds ${SEEDS:-6} --time_limit ${TL:-300} --device cuda --config 32:16 --cube"
echo "## heuristic + cubes"; python -u scripts/compare_cadical.py $A | tail -4
for c in "$@"; do
  echo "## $c greedy + cubes"; python -u scripts/compare_cadical.py $A --ckpt $c --greedy | tail -4
done
echo finished
