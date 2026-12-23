#!/bin/bash
# teacher data with at most 1000 variables: random 3-SAT and strip colouring
cd ~/repo/neural_sat
export OMP_NUM_THREADS=1
rm -rf data/large; rm -f logs/gen_large*.log
~/.venv/bin/python scripts/gen_imitation_data.py --out data/large --family 3sat --num 2000 --seed 0 --n 200 1000 --k 5 --max_samples 48 --workers 16 > logs/gen_large1.log 2>&1
~/.venv/bin/python scripts/gen_imitation_data.py --out data/large --family strip --num 1000 --seed 5000 --w 8 16 --c 4.3 4.7 --k 5 --max_samples 48 --workers 16 > logs/gen_large2.log 2>&1
echo done > logs/gen_large.done
