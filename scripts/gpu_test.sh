#!/bin/bash
# build the kernels, then the CUDA differential tests and the suite on both backends
set -o pipefail
python -c "from nsat.cuda import ext; ext()" 2>&1 | grep -E "error|Error" -B2 -A12 | head -80
echo "== CUDA differential + DB tests"
python -m pytest -q -x tests/test_cuda_backend.py tests/test_clausedb.py 2>&1 | tail -${TAIL:-30}
echo "== reference suite, CUDA backend"
NSAT_BACKEND=cuda python -m pytest -q -x tests/test_engine.py 2>&1 | tail -15
echo "== whole suite, torch backend"
python -m pytest -q 2>&1 | tail -3
