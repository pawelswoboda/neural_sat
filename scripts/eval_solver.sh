#!/bin/bash
# trained decoder inside the solver against CaDiCaL and the heuristic (CPU)
cd ~/repo/neural_sat; export OMP_NUM_THREADS=1
C=runs/eval_ep1.pt; cp runs/imit_large_mean.pt $C
for fam in "3sat 100 150 200" "strip 8 16"; do set -- $fam; f=$1; shift
  echo "## $f heuristic";            ~/.venv/bin/python scripts/compare_cadical.py --family $f --size $@ --seeds 6 --config 1:1 32:16 --time_limit 300 --workers 18 | tail -n +3
  echo "## $f decoder sampled";       ~/.venv/bin/python scripts/compare_cadical.py --family $f --size $@ --seeds 6 --config 32:16 --ckpt $C --time_limit 300 --workers 18 | tail -n +3
  echo "## $f decoder greedy + cubes"; ~/.venv/bin/python scripts/compare_cadical.py --family $f --size $@ --seeds 6 --config 32:16 --ckpt $C --greedy --cube --time_limit 300 --workers 18 | tail -n +3
done
echo finished
