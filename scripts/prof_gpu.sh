#!/bin/bash
# where the non-propagation time of a round goes (heuristic policy, CUDA backend)
export NSAT_BACKEND=cuda CUDA_LAUNCH_BLOCKING=1
python -c "from nsat.cuda import ext; ext()"
for cfg in "1000 2048" "1000 256" "100000 1024"; do set -- $cfg
python - <<PY
import cProfile, pstats, sys, torch
sys.path.insert(0, ".")
from nsat.cnf import random_ksat
from nsat.solver import solve
n, B = $1, $2
cl = random_ksat(n, int(4.26 * n), 3, seed=0)
pr = cProfile.Profile(); pr.enable()
r = solve(n, cl, B=B, d=16, device="cuda", time_limit=30)
pr.disable()
print(f"## n={n} B={B} rounds {r.rounds} conflicts {r.stats['conflicts']} learned {r.stats['learned']}")
st = pstats.Stats(pr); st.sort_stats("cumtime")
import io; s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumtime").print_stats(r"nsat/|method|built-in", 28)
print("\n".join(l[:150] for l in s.getvalue().splitlines()[6:]))
PY
done
