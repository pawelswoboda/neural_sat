#!/bin/bash
# GPU test run:  sbatch scripts/slurm_gpu.sh bash scripts/test_gpu.sh
python -c "from nsat.cuda import ext; ext()"
echo "== reference suite, CUDA backend (NSAT_BACKEND=cuda)"
NSAT_BACKEND=cuda python -m pytest -q tests/test_engine.py 2>&1 | tail -4
echo "== CUDA differential + DB tests"
python -m pytest -q tests/test_cuda_backend.py tests/test_clausedb.py 2>&1 | tail -3
echo "== whole suite, default (torch) backend"
python -m pytest -q 2>&1 | tail -2
