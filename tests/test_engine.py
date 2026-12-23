import pytest
import torch

from nsat.cnf import random_ksat, to_internal
from nsat.decide import CausalDecoderPolicy, HeuristicPolicy
from nsat.solver import solve

from reference import brute_force_sat, is_rup, ref_1uip


def _check_proof(n, clauses, res):
    db = to_internal(clauses)
    for c in res.learned:
        assert is_rup(db, c), f"learned clause not RUP: {c}"
        db.append(c)
    if res.status == "UNSAT":
        assert is_rup(db, []), "empty clause not RUP at the end"


@pytest.mark.parametrize("d", [1, 4, 64])
@pytest.mark.parametrize("seed", range(12))
def test_small_vs_bruteforce(d, seed):
    n = 16
    clauses = random_ksat(n, int(4.3 * n), 3, seed=seed)
    res = solve(n, clauses, B=8, d=d, log_proof=True, max_rounds=5000)
    assert res.status in ("SAT", "UNSAT")
    assert (res.status == "SAT") == brute_force_sat(n, to_internal(clauses))
    if res.status == "SAT":
        model = set(res.model)
        assert all(any(x in model for x in c) for c in clauses)
    _check_proof(n, clauses, res)


@pytest.mark.parametrize("d", [1, 8, 64])
@pytest.mark.parametrize("seed", range(4))
def test_proofs_medium(d, seed):
    n = 40
    clauses = random_ksat(n, int(4.4 * n), 3, seed=100 + seed)
    res = solve(n, clauses, B=16, d=d, log_proof=True, max_rounds=5000)
    assert res.status in ("SAT", "UNSAT")
    _check_proof(n, clauses, res)


@pytest.mark.parametrize("d", [1, 5, 64])
def test_analysis_matches_sequential_1uip(d):
    """Without minimisation the batched cut must equal MiniSat's sequential 1UIP walk on the
    same (virtual-level) implication graph, and the clause must be asserting."""
    n = 40
    checked = [0]

    def hook(eng, an):
        db = eng.db
        lits = an.flat.tolist()
        pos = 0
        for k, b in enumerate(an.trails.tolist()):
            w = int(an.lengths[k])
            cl = lits[pos : pos + w]
            pos += w
            lvl = eng.level[b].tolist()
            uip, low = ref_1uip(lvl, eng.reason[b].tolist(), eng.wave[b].tolist(), db.clause,
                                db.clause(int(eng.conflict[b])))
            assert cl[0] >> 1 == uip
            assert {l >> 1 for l in cl[1:]} == low
            L = int(an.conflict_level[k])
            assert sum(lvl[l >> 1] == L for l in cl) == 1
            assert all(lvl[l >> 1] < L for l in cl[1:])
            checked[0] += 1

    for seed in range(6):
        clauses = random_ksat(n, int(4.3 * n), 3, seed=200 + seed)
        solve(n, clauses, B=8, d=d, minimize=False, analysis_hook=hook, max_rounds=300)
    assert checked[0] > 50


def test_neural_cut_hook_stays_sound():
    n = 30
    clauses = random_ksat(n, int(4.4 * n), 3, seed=7)
    gen = torch.Generator().manual_seed(0)
    expand = lambda eng, trails, ci, cv: (torch.rand(ci.shape, generator=gen) < 0.5).to(ci.device)
    res = solve(n, clauses, B=8, d=16, log_proof=True, expand_fn=expand, max_rounds=5000)
    assert res.status in ("SAT", "UNSAT")
    _check_proof(n, clauses, res)


def test_random_uip_choice_stays_sound():
    n = 30
    clauses = random_ksat(n, int(4.4 * n), 3, seed=8)
    gen = torch.Generator().manual_seed(0)

    def uip_fn(eng, trails, node_i, node_v, node_w, is_uip):
        dev = node_i.device
        score = torch.rand(node_i.shape, generator=gen).to(dev).masked_fill(~is_uip, -1.0)
        best = torch.full((trails.numel(),), -1.0, device=dev).scatter_reduce(0, node_i, score, "amax")
        sel = is_uip & (score == best[node_i])
        out = torch.zeros(trails.numel(), dtype=torch.long, device=dev)
        out[node_i[sel]] = sel.nonzero(as_tuple=True)[0]
        return out

    res = solve(n, clauses, B=8, d=16, log_proof=True, uip_fn=uip_fn, max_rounds=5000)
    assert res.status in ("SAT", "UNSAT")
    _check_proof(n, clauses, res)


@pytest.mark.parametrize("cube", [0, 3])
def test_policies_run_and_are_sound(cube):
    n = 30
    clauses = random_ksat(n, int(4.3 * n), 3, seed=9)
    for fac in (lambda e: HeuristicPolicy(e, repulsion=0.5, cube_vars=cube),
                lambda e: CausalDecoderPolicy(e, n_cand=16, prior=HeuristicPolicy(e, cube_vars=cube))):
        res = solve(n, clauses, B=8, d=16, policy_factory=fac, log_proof=True, max_rounds=5000)
        assert res.status in ("SAT", "UNSAT")
        _check_proof(n, clauses, res)
