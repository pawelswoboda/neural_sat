#!/bin/bash
# time of the per-trail features on the states of one run: all clauses / near-unit clauses / no clause
# features, measured at every decoder call of a run that itself uses the default (near-unit) features
export NSAT_BACKEND=cuda
python -c "from nsat.cuda import ext; ext()"
for cfg in ${CFGS:-"250 32" "250 512" "1000 32" "1000 128" "1000 512" "1000 2048"}; do set -- $cfg
python - <<PY
import sys, time, torch
sys.path.insert(0, ".")
import nsat.gnn as G, nsat.decide as D
from nsat.cnf import random_ksat
from nsat.imitate import load_policy
from nsat.solver import solve
feat = G.trail_literal_features
T = dict(all=0.0, near=0.0, none=0.0, run=0.0, calls=0, pairs=0, lits=0, dense=0)
def clock(f):
    torch.cuda.synchronize(); t = time.time(); f(); torch.cuda.synchronize(); return time.time() - t
def probe(eng, trails, clause_feats=True, near_k=0):
    T["none"] += clock(lambda: feat(eng, trails, False))
    T["near"] += clock(lambda: feat(eng, trails, True, 4))
    if trails.numel() * eng.db.nnz < 1.2e9:                      # the dense pass needs ~5 floats per entry
        T["all"] += clock(lambda: feat(eng, trails, True, 0)); T["dense"] += 1
    db = eng.db
    r, c = (eng.fcnt[trails, : db.m] >= (db.width - 4)[None]).nonzero(as_tuple=True)
    T["calls"] += 1; T["pairs"] += r.numel(); T["lits"] += int(db.width[c].sum()); T["E"] = T.get("E", 0) + trails.numel() * db.nnz
    return feat(eng, trails, clause_feats, near_k)
G.trail_literal_features = probe
run = D.CausalDecoderPolicy._run
def timed_run(*a, **k):
    t0 = T["all"] + T["near"] + T["none"]
    T["run"] += clock(lambda: timed_run.out.__setitem__(0, run(*a, **k))) - (T["all"] + T["near"] + T["none"] - t0)
    return timed_run.out[0]
timed_run.out = [None]
D.CausalDecoderPolicy._run = timed_run
n, B = $1, $2
def fac(e):
    pol = load_policy("$HOME/repo/neural_sat/runs/tf_seq.pt", e).eval()
    pol.decide = lambda eng, trails, d, _f=pol.decide: _f(eng, trails, d, greedy=True)
    return pol
r = solve(n, random_ksat(n, int(4.26 * n), 3, seed=0), B=B, d=16, policy_factory=fac, device="cuda", time_limit=${TL:-30})
c = T["calls"]; ms = lambda x, k=c: 1000 * x / max(k, 1)
print(f"n={n} B={B}: calls {c} learned {r.stats['learned']} | per call: decoder {ms(T['run']):.2f} ms, of it features {ms(T['near']):.2f} ms"
      f" | features all clauses {ms(T['all'], T['dense']):.2f} ms ({T['dense']} calls), near-unit {ms(T['near']):.2f} ms, no clause part {ms(T['none']):.2f} ms"
      f" | literals read per call {T['lits'] / max(c, 1):.3g} of {T['E'] / max(c, 1):.3g} ({T['E'] / max(T['lits'], 1):.0f}x fewer)")
PY
done
echo finished
