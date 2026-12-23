#!/bin/bash
# final checkpoint inside the solver against CaDiCaL and the heuristic, on the GPU
R=~/repo/neural_sat
export NSAT_BACKEND=cuda NSAT_CADICAL=$R/third_party/cadical/build/cadical
A="--family 3sat --size 150 200 250 --seeds 4 --time_limit 600 --device cuda"
echo "## decoder greedy + cubes"; python -u scripts/compare_cadical.py $A --config 32:16 --ckpt $R/runs/imit_large_mean.pt --greedy --cube
echo "## heuristic";              python -u scripts/compare_cadical.py $A --config 1:1 32:16
echo finished
