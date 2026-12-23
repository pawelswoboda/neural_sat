#!/bin/bash
# where the time of a decoder call goes: formula GNN, per-trail features, candidate keys, decoding loop
export NSAT_BACKEND=cuda
python -c "from nsat.cuda import ext; ext()"
for cfg in "250 128" "1000 128" "1000 512"; do set -- $cfg
python - <<PY
import sys, time, torch
sys.path.insert(0, ".")
import nsat.gnn as G, nsat.decide as D
from nsat.cnf import random_ksat
from nsat.imitate import load_policy
from nsat.solver import solve
T = dict(gnn=0.0, feat=0.0, cell=0.0, topk=0.0, run=0.0)
def timed(fn, key):
    def wrap(*a, **k):
        torch.cuda.synchronize(); t = time.time(); r = fn(*a, **k); torch.cuda.synchronize()
        T[key] += time.time() - t
        return r
    return wrap
G.FormulaGNN.forward = timed(G.FormulaGNN.forward, "gnn")
G.trail_literal_features = timed(G.trail_literal_features, "feat")
torch.nn.GRUCell.forward = timed(torch.nn.GRUCell.forward, "cell")
D.CausalDecoderPolicy._run = timed(D.CausalDecoderPolicy._run, "run")
n, B = $1, $2
cl = random_ksat(n, int(4.26 * n), 3, seed=0)
def fac(e):
    pol = load_policy("${CKPT:-$HOME/repo/neural_sat/runs/imit_large_mean.pt}", e).eval()
    pol.decide = lambda eng, trails, d, _f=pol.decide: _f(eng, trails, d, greedy=True)
    return pol
torch.cuda.reset_peak_memory_stats()
r = solve(n, cl, B=B, d=16, policy_factory=fac, device="cuda", time_limit=20)
other = T["run"] - T["gnn"] - T["feat"] - T["cell"]
print(f"n={n} B={B}: rounds {r.rounds} learned {r.stats['learned']} total {r.seconds:.1f}s | decoder {T['run']:.1f}s = "
      f"GNN {T['gnn']:.1f} + trail features {T['feat']:.1f} + GRU cell {T['cell']:.1f} + rest of the loop, keys, ranks {other:.1f}"
      f" | peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
PY
done
echo finished
