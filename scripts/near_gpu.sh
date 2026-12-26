#!/bin/bash
# near-unit clause features on a GPU: counters exact with the CUDA backend, the tests, then the
# full-feature checkpoint run with near_k = 4 and 3 (no retraining): conflicts and decoder speed
R=~/repo/neural_sat
python -c "from nsat.cuda import ext; ext()"
NSAT_BACKEND=cuda python tests/chk_counters.py cuda
NSAT_BACKEND=cuda python -m pytest -q tests/test_hindsight.py 2>&1 | tail -1
for k in 4 3; do
  echo "#### near_k=$k"
  NSAT_NEAR_K=$k SEEDS=10 bash scripts/eval_ckpts.sh $R/runs/tf_seq.pt | grep -A4 "^## /"
  NSAT_NEAR_K=$k bash scripts/speed_ckpts.sh $R/runs/tf_seq.pt
done
