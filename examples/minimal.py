"""Minimal end-to-end example: one small instance, several trails, block decisions,
batched conflict analysis, shared learned clauses. No clause deletion, no restarts.

    .venv/bin/python examples/minimal.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nsat.cnf import lit_to_dimacs, random_ksat  # noqa: E402
from nsat.decide import CausalDecoderPolicy, HeuristicPolicy  # noqa: E402
from nsat.solver import solve  # noqa: E402

n, B, d = 50, 8, 16
clauses = random_ksat(n, int(4.3 * n), 3, seed=1)


def show(eng, an):
    """Print the first few learned clauses of every round (DIMACS literals)."""
    lits, pos = an.flat.tolist(), 0
    for k, b in enumerate(an.trails.tolist()[:3]):
        w = int(an.lengths[k])
        cl = [lit_to_dimacs(l) for l in lits[pos : pos + w]]
        pos += w
        print(f"  trail {b}: conflict level {int(an.conflict_level[k])} -> learned {cl}, "
              f"backjump to {int(an.backjump[k])}")


for name, fac in [("heuristic", lambda e: HeuristicPolicy(e, repulsion=0.5)),
                  ("causal decoder (untrained)", lambda e: CausalDecoderPolicy(e, n_cand=32))]:
    print(f"== {name}")
    res = solve(n, clauses, B=B, d=d, policy_factory=fac, analysis_hook=show, max_rounds=200)
    print(f"-> {res.status} after {res.rounds} rounds, stats {res.stats}\n")
