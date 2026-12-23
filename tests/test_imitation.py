import pytest
import torch

from nsat.cnf import random_ksat, to_internal
from nsat.decide import CausalDecoderPolicy, CubePolicy, HeuristicPolicy
from nsat.imitate import Replay, block_overlap, imitation_loss
from nsat.solver import make_engine, solve
from nsat.teacher import cube_literals, cube_vars, ensure_tracer, make_instance

from reference import is_rup


@pytest.fixture(scope="module")
def tracer():
    try:
        ensure_tracer()
    except Exception as e:  # no git / compiler / network
        pytest.skip(f"cannot build the CaDiCaL tracer: {e}")


def _instance(seed, n=60, **kw):
    clauses = random_ksat(n, int(4.26 * n), 3, seed=seed)
    return make_instance(n, clauses, k=2, d=8, max_samples=None, **kw)


@pytest.mark.parametrize("seed", range(3))
def test_blocks_and_learned_clauses(tracer, seed):
    inst = _instance(seed, max_width=10 ** 6)
    assert sum(len(r["samples"]) for r in inst["runs"]) > 0
    for b, run in enumerate(inst["runs"]):
        cube = cube_literals(inst["cube"], b)
        blocks = 0
        for stack, target, stop, n_learned, act, n_conf, rank, phase in run["samples"]:
            assert 1 <= len(target) <= inst["d"]
            assert set(stack[:len(cube)]) <= set(cube)       # cube first (minus implied ones)
            vs = [l >> 1 for l in stack + target]
            assert len(set(vs)) == len(vs)                   # one consistent decision sequence
            assert 0 <= n_learned <= len(run["learned"])
            assert rank.shape == phase.shape == (inst["n"],) and 0 <= rank.min() and rank.max() < inst["n"]
            blocks += len(target)
        assert blocks == run["decisions"]                    # every decision is in some block
        # the cube is an assumption: what a run learns follows from the formula alone
        db = to_internal(inst["clauses"])
        for c in run["learned"]:
            assert is_rup(db, c)
            db.append(c)


@pytest.mark.parametrize("learned", [False, True])
def test_replay_reaches_teacher_states(tracer, learned):
    inst = _instance(5)
    rp = Replay(inst, learned=learned)
    prior = HeuristicPolicy(rp.eng)
    have = active = 0
    for r in range(rp.rounds):
        got = rp.load(r, prior)
        if got is None:
            break
        trails, target, stop = got
        have += sum(r < len(run["samples"]) for run in inst["runs"])
        active += trails.numel()
        assert bool((rp.eng.conflict[trails] < 0).all())
        t = target.clamp_min(0) >> 1
        assert bool(((target < 0) | (rp.eng.assign[trails[:, None].expand_as(t), t] < 0)).all())
    assert have > 20
    last = [run["samples"][-1] for run in inst["runs"] if len(run["samples"]) == rp.rounds]
    assert float(prior.activity.max()) >= 1.0 or all(s[5] == 0 for s in last)
    if not learned:      # with the original clauses only, the engine derives less than the teacher
        assert active == have
    else:
        assert active > 0.5 * have


@pytest.mark.parametrize("decoder", ["transformer", "gru"])
def test_teacher_forcing_matches_sampling(decoder):
    n = 40
    eng = make_engine(n, random_ksat(n, int(4.0 * n), 3, seed=1), 8)
    policy = CausalDecoderPolicy(eng, n_cand=n, decoder=decoder)
    trails = torch.arange(8)
    with torch.no_grad():
        fb, fl = eng.decide(trails, policy.decide(eng, trails, 3))
        eng.propagate(fb, fl)
        trails = (eng.conflict < 0).nonzero(as_tuple=True)[0]
        out, logp, stopped, _, _ = policy._run(eng, trails, 6)
        logp2, nact, _ = policy.log_prob(eng, trails, out, stopped)
    assert torch.allclose(logp, logp2, atol=1e-4)
    assert bool((nact == (out >= 0).sum(1) + stopped).all())


def test_imitation_overfits(tracer):
    inst = _instance(7)
    rp = Replay(inst, learned=False)
    policy = CausalDecoderPolicy(rp.eng, dim=32, n_cand=60)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    trails, target, stop = rp.load(0)
    losses = []
    for _ in range(60):
        loss, _ = imitation_loss(policy, rp.eng, trails, target, stop)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.8 * losses[0]


def test_block_overlap():
    same = torch.tensor([[0, 2, 4], [1, 3, 5]])
    apart = torch.tensor([[0, 2, -1], [4, 6, 8]])
    assert block_overlap(same, 6) == 1.0
    assert block_overlap(apart, 6) == 0.0


def test_cube_policy_is_sound():
    n = 30
    clauses = random_ksat(n, int(4.3 * n), 3, seed=9)
    cube = cube_vars(n, clauses, 3)
    seen = {}

    def fac(e):
        seen["eng"] = e
        return CubePolicy(HeuristicPolicy(e), cube)

    res = solve(n, clauses, B=8, d=16, policy_factory=fac, log_proof=True, max_rounds=5000)
    assert res.status in ("SAT", "UNSAT")
    db = to_internal(clauses)
    for c in res.learned:
        assert is_rup(db, c)
        db.append(c)
    # first block of every trail starts with its cube
    eng = make_engine(n, clauses, 8)
    pol = CubePolicy(HeuristicPolicy(eng), cube)
    lits = pol.decide(eng, torch.arange(8), 16)
    for b in range(8):
        assert lits[b, :3].tolist() == cube_literals(cube, b)


def test_gat_gnn():
    """Attention variant: finite output, attention weights of a node sum to one (a constant
    message is passed through unchanged), gradients reach every parameter."""
    from nsat.cnf import random_ksat
    from nsat.gnn import EdgeAttention, FormulaGNN
    from nsat.solver import make_engine
    torch.manual_seed(0)
    eng = make_engine(30, random_ksat(30, 120, 3, seed=1), 2)
    gnn = FormulaGNN(32, 2, heads=4)
    hl, hc = gnn(eng.db)
    assert hl.shape == (60, 32) and hc.shape == (eng.db.m, 32) and bool(torch.isfinite(hl).all())
    (hl.sum() + hc.sum()).backward()
    assert all(p.grad is not None for p in gnn.parameters())
    att = EdgeAttention(8, 2)
    torch.nn.init.zeros_(att.src.weight)
    src, dst = torch.tensor([0, 1, 2, 2]), torch.tensor([0, 0, 0, 2])
    out = att(torch.randn(3, 8), torch.randn(3, 8), src, dst, torch.zeros(4, 8), 3)
    assert torch.allclose(out[0], att.src.bias, atol=1e-5) and torch.allclose(out[2], att.src.bias, atol=1e-5)
    assert float(out[1].abs().sum()) == 0


def test_transformer_decoder_is_causal_and_trains(tmp_path):
    """The step-by-step decoder with cached keys equals one pass over the whole block with a
    causal mask; old checkpoints (no `decoder` entry) load as GRU models."""
    from nsat.imitate import load_policy
    torch.manual_seed(0)
    n = 40
    eng = make_engine(n, random_ksat(n, int(4.0 * n), 3, seed=2), 6)
    policy = CausalDecoderPolicy(eng, dim=32, n_cand=n)
    assert policy.decoder == "transformer" and not hasattr(policy, "cell")
    layer = policy.layers[0]
    x, mem = torch.randn(6, 5, 32), torch.randn(6, 9, 32)
    kv = layer.ca.kv(mem)
    cache, steps = [], []
    for t in range(5):
        steps.append(layer.step(x[:, t:t + 1], cache, kv, None))
    y = layer.ln1(x)
    causal = torch.ones(5, 5, dtype=torch.bool).tril()
    full = x + layer.sa(y, *layer.sa.kv(y), mask=causal)
    full = full + layer.ca(layer.ln2(full), *kv)
    full = full + layer.ff(layer.ln3(full))
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)
    # gradients reach every parameter of the decoder
    trails = torch.arange(6)
    with torch.no_grad():
        out, _, stopped, _, _ = policy._run(eng, trails, 5)
    logp, _, _ = policy.log_prob(eng, trails, out, stopped)
    (-logp.sum()).backward()
    assert all(p.grad is not None for l in policy.layers for p in l.parameters())
    # checkpoint round trips
    for dec, args in (("gru", dict(dim=32, n_cand=n)), ("transformer", dict(dim=32, n_cand=n, decoder="transformer"))):
        ref = CausalDecoderPolicy(eng, dim=32, n_cand=n, decoder=dec)
        torch.save(dict(model=ref.state_dict(), model_args=args), tmp_path / "ck.pt")
        assert load_policy(str(tmp_path / "ck.pt"), eng).decoder == dec
