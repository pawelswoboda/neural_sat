"""Differential tests: torch reference and CUDA kernels side by side on the same decisions.

After every propagate the full state (assign, level, reason, wave, fcnt, conflict, counters,
stats) must be identical and the pending lists equal as multisets; every analysis must be
identical field by field (the expanded reasons as a multiset)."""
import pytest
import torch

from nsat.clausedb import ClauseDB
from nsat.cnf import random_ksat, to_internal
from nsat.decide import HeuristicPolicy
from nsat.engine import BatchedCDCL
from nsat.solver import solve

from reference import is_rup

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _multiset(b, c):
    return torch.sort(b * (1 << 32) + c)[0]


def _same_state(a, b):
    for name in ("assign", "level", "reason", "wave", "conflict", "dl", "phase", "_claim"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    m = a.db.m
    assert torch.equal(a.fcnt[:, :m], b.fcnt[:, :m]), "fcnt"
    assert a.wave_ctr == b.wave_ctr and a.stats == b.stats, (a.stats, b.stats)
    assert torch.equal(_multiset(a._pend_b, a._pend_c), _multiset(b._pend_b, b._pend_c)), "pending"


def _same_analysis(x, y):
    assert x.unsat == y.unsat
    for f in ("trails", "flat", "lengths", "backjump", "conflict_level"):
        assert torch.equal(getattr(x, f), getattr(y, f)), f
    assert torch.equal(_multiset(x.expanded_seg, x.expanded_reasons), _multiset(y.expanded_seg, y.expanded_reasons))


def _uip_last(eng, trails, node_i, node_v, node_w, is_uip):
    """deterministic non-default UIP choice: the UIP with the smallest wave (= the decision)"""
    w = torch.where(is_uip, node_w, torch.full_like(node_w, 1 << 50))
    best = torch.full((trails.numel(),), 1 << 50, device=w.device).scatter_reduce(0, node_i, w, "amin")
    sel = is_uip & (w == best[node_i])
    out = torch.zeros(trails.numel(), dtype=torch.long, device=w.device)
    out[node_i[sel]] = sel.nonzero(as_tuple=True)[0]
    return out


def _expand_odd(eng, trails, ci, cv):
    return (cv % 2) == 1


def drive(n, clauses, B, d, mode, rounds, seed=0, tiny_bfs=False, tiny=False, **an_kw):
    internal = to_internal(clauses)
    ref = BatchedCDCL(ClauseDB(n, internal, "cuda"), B, backend="torch")
    cu = BatchedCDCL(ClauseDB(n, internal, "cuda"), B, backend="cuda", cuda_mode=mode)
    pol = HeuristicPolicy(ref, seed=seed)
    dev = ref.device
    units = (ref.db.width == 1).nonzero(as_tuple=True)[0]
    cands = [(torch.arange(B, device=dev).repeat_interleave(units.numel()), units.repeat(B))] * 2
    e = torch.empty(0, dtype=torch.long, device=dev)
    fb, fl = e, e
    n_conf = 0
    for _ in range(rounds):
        for eng, (cb, cc) in zip((ref, cu), cands):
            eng.propagate(fb, fl, cb, cc)
        _same_state(ref, cu)
        cands = [(e, e)] * 2
        conf = (ref.conflict >= 0).nonzero(as_tuple=True)[0]
        busy = torch.zeros(B, dtype=torch.bool, device=dev)
        if conf.numel():
            n_conf += conf.numel()
            if tiny_bfs:  # force the overflow + retry path of the BFS kernel
                cu._bfs_buf = [torch.empty(c, dtype=torch.long, device=dev) for c in [8 * B * n] * 3 + [1] * 6]
            if tiny:  # force the overflow + retry paths of the analysis, backjump and counter kernels
                cu._an_cap, cu._an_buf = [1, 1, 1, 1], None
                cu._bj_buf = [torch.empty(1, dtype=torch.long, device=dev) for _ in range(2)]
                cu._ac_buf = [torch.empty(1, dtype=torch.long, device=dev) for _ in range(2)]
            an = [eng.analyze(conf, **an_kw) for eng in (ref, cu)]
            _same_analysis(*an)
            if an[0].unsat:
                return "UNSAT", n_conf
            cands = []
            for eng, a in zip((ref, cu), an):
                b1, c1 = eng.backjump(conf, a.backjump)
                ids, b2, c2 = eng.add_clauses(a.flat, a.lengths, conf)
                eng.conflict[conf] = -1
                b3, c3 = eng.take_pending()
                cands.append((torch.cat([b1, b2, b3]), torch.cat([c1, c2, c3])))
            _same_state(ref, cu)
            assert torch.equal(ref.db.lits, cu.db.lits) and torch.equal(ref.db.width, cu.db.width)
            assert torch.equal(_multiset(*cands[0]), _multiset(*cands[1]))
            pol.on_learned(ref, an[0])
            busy[conf] = True
        if bool(((ref.assign >= 0).all(1) & ~busy).any()):
            return "SAT", n_conf
        dec = (~busy & (ref.assign < 0).any(1)).nonzero(as_tuple=True)[0]
        if dec.numel():
            lits = pol.decide(ref, dec, d)
            fb, fl = ref.decide(dec, lits)
            cu.decide(dec, lits)
        else:
            fb, fl = e, e
    return "UNKNOWN", n_conf


@pytest.mark.parametrize("mode", [0, 1, 3])
@pytest.mark.parametrize("d", [1, 8, 64])
@pytest.mark.parametrize("seed", range(3))
def test_differential_small(mode, d, seed):
    n = 60
    status, n_conf = drive(n, random_ksat(n, int(4.26 * n), 3, seed=seed), B=16, d=d, mode=mode,
                           rounds=400, seed=seed)
    assert n_conf > 0


@pytest.mark.parametrize("d", [1, 16])
def test_differential_medium(d):
    n = 300
    _, n_conf = drive(n, random_ksat(n, int(4.26 * n), 3, seed=5), B=64, d=d, mode=0, rounds=150)
    assert n_conf > 100


@pytest.mark.parametrize("k,ratio", [(2, 1.0), (4, 9.5), (5, 20.0)])
def test_differential_other_widths(k, ratio):
    n = 50
    drive(n, random_ksat(n, int(ratio * n), k, seed=11), B=8, d=4, mode=0, rounds=300)


def test_differential_with_units_and_hooks():
    n = 60
    cl = random_ksat(n, int(4.2 * n), 3, seed=3) + [[1], [-7], [12]]
    drive(n, cl, B=16, d=8, mode=0, rounds=300, uip_fn=_uip_last, expand_fn=_expand_odd)
    drive(n, cl, B=16, d=8, mode=0, rounds=300, minimize=False)


def test_differential_bfs_overflow():
    n = 60
    drive(n, random_ksat(n, int(4.26 * n), 3, seed=4), B=16, d=8, mode=0, rounds=150, tiny_bfs=True)


def test_differential_kernel_overflows():
    n = 60
    _, n_conf = drive(n, random_ksat(n, int(4.26 * n), 3, seed=6), B=16, d=8, mode=0, rounds=150, tiny=True)
    assert n_conf > 0
    drive(n, random_ksat(n, int(4.26 * n), 3, seed=7), B=16, d=8, mode=0, rounds=150, tiny=True, minimize=False)


def _occ_pairs(db):
    lit = torch.repeat_interleave(torch.arange(2 * db.n, device=db.device), db.occ_len)
    return lit, db.occ


@pytest.mark.parametrize("seed", range(3))
def test_add_cuda_matches_add(seed):
    """ClauseDB.add_cuda against add on batches with fresh clauses, permuted DB clauses and
    in-batch repeats, also when the two are mixed on one DB."""
    import random
    rng = random.Random(seed)
    n = 14
    rand_clause = lambda: rng.sample(range(2 * n), rng.choice([1, 2, 3, 3, 4, 9, 20]))
    orig = [sorted(rand_clause()) for _ in range(30)]
    a, b, c = (ClauseDB(n, orig, "cuda") for _ in range(3))
    for step in range(30):
        batch = []
        for _ in range(rng.randint(1, 60)):
            r = rng.random()
            if r < 0.3:
                cl = list(a.clause(rng.randrange(a.m)))
            elif r < 0.45 and batch:
                cl = list(rng.choice(batch))
            else:
                cl = rand_clause()
            rng.shuffle(cl)
            batch.append(cl)
        flat = torch.tensor([l for cl in batch for l in cl], device="cuda")
        lens = torch.tensor([len(cl) for cl in batch], device="cuda")
        ia, na = a.add(flat, lens)
        ib, nb = b.add_cuda(flat, lens)
        ic, nc = (c.add if step % 3 == 0 else c.add_cuda)(flat, lens)
        for x, ix, nx in ((b, ib, nb), (c, ic, nc)):
            assert torch.equal(ia, ix) and torch.equal(na, nx) and a.m == x.m
            assert torch.equal(a.lits, x.lits) and torch.equal(a.width, x.width) and torch.equal(a.start, x.start)
            assert torch.equal(a.occ_len, x.occ_len)
            assert torch.equal(_multiset(*_occ_pairs(a)), _multiset(*_occ_pairs(x)))


def _proof_ok(n, clauses, res):
    db = to_internal(clauses)
    for c in res.learned:
        assert is_rup(db, c)
        db.append(c)
    if res.status == "UNSAT":
        assert is_rup(db, [])


@pytest.mark.parametrize("seed", range(4))
def test_solve_cuda_backend(monkeypatch, seed):
    monkeypatch.setenv("NSAT_BACKEND", "cuda")
    n = 40
    cl = random_ksat(n, int(4.4 * n), 3, seed=300 + seed)
    res = solve(n, cl, B=16, d=8, log_proof=True, max_rounds=5000, device="cuda", uip_fn=_uip_last)
    assert res.status in ("SAT", "UNSAT")
    _proof_ok(n, cl, res)


def test_pending_overflow_stays_sound(monkeypatch):
    """A tiny pending buffer forces the superset fallback; the solver must stay sound."""
    orig = BatchedCDCL._propagate_cuda
    seen = []

    def small(self, *a):
        if self._cu is not None:
            self._cu["pend"] = self._cu["pend"][:2]
        orig(self, *a)
        seen.append(self.pend_overflows)

    monkeypatch.setattr(BatchedCDCL, "_propagate_cuda", small)
    monkeypatch.setenv("NSAT_BACKEND", "cuda")
    n = 40
    cl = random_ksat(n, int(4.4 * n), 3, seed=17)
    res = solve(n, cl, B=16, d=16, log_proof=True, max_rounds=5000, device="cuda")
    assert res.status in ("SAT", "UNSAT") and seen[-1] > 0
    _proof_ok(n, cl, res)


def test_random_uip_choice_stays_sound_cuda(monkeypatch):
    """test_engine.test_random_uip_choice_stays_sound with its random scores on the GPU (the
    original builds CPU tensors inside uip_fn, which cannot mix with the CUDA engine's)."""
    monkeypatch.setenv("NSAT_BACKEND", "cuda")
    n = 30
    clauses = random_ksat(n, int(4.4 * n), 3, seed=8)
    gen = torch.Generator(device="cuda").manual_seed(0)

    def uip_fn(eng, trails, node_i, node_v, node_w, is_uip):
        score = torch.where(is_uip, torch.rand(node_i.shape, generator=gen, device="cuda"), -1.0)
        best = torch.full((trails.numel(),), -1.0, device="cuda").scatter_reduce(0, node_i, score, "amax")
        sel = is_uip & (score == best[node_i])
        out = torch.zeros(trails.numel(), dtype=torch.long, device="cuda")
        out[node_i[sel]] = sel.nonzero(as_tuple=True)[0]
        return out

    res = solve(n, clauses, B=8, d=16, log_proof=True, uip_fn=uip_fn, max_rounds=5000, device="cuda")
    assert res.status in ("SAT", "UNSAT")
    _proof_ok(n, clauses, res)
