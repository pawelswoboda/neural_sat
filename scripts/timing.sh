#!/bin/bash
# step time and memory: mean / attention GNN x width limit of the replayed teacher clauses
R=~/repo/neural_sat
export NSAT_BACKEND=cuda
for heads in 0 4; do for mw in 8 32 1000000; do
  echo "== heads $heads max_width $mw"
  python -u scripts/train_imitation.py --data $R/data/timing --out $R/runs/timing.pt --epochs 1 --rounds 16 \
    --dim 128 --gnn_layers 4 --gnn_heads $heads --max_width $mw --device cuda --val_frac 0.2 --val_rounds 8 2>&1 | grep -E "epoch|Error|error" | tail -3
done; done
