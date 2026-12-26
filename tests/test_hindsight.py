import torch

from nsat.cnf import random_ksat
from nsat.decide import CausalDecoderPolicy
from nsat.hindsight import Recorder, hindsight_loss, relabel
from nsat.solver import solve


def _episode(seed, n=50, B=8, d=6, rounds=60, heuristic=False, **kw):
    box = {}

    def fac(eng):
        box["eng"] = eng
        box["policy"] = pol = CausalDecoderPolicy(eng, dim=32, n_cand=n, gnn_layers=2)
        box["rec"] = Recorder(pol.prior if heuristic else pol, pol.prior, **kw)
        return box["rec"]

    r = solve(n, random_ksat(n, int(4.26 * n), 3, seed=seed), B=B, d=d, policy_factory=fac, max_rounds=rounds)
    return r, box["eng"], box["policy"], box["rec"]


def test_labels_come_from_the_trails_future():
    torch.manual_seed(0)
    r, eng, policy, rec = _episode(3, n=90, every=2)
    d, window = 6, 4
    data = relabel(rec, eng, d, window=window, gamma=0.5)
    assert len(data) > 3
    for s, trails, target, stop in data:
        assert set(trails.tolist()) <= set(s["trails"].tolist())
        for b, tg, st in zip(trails.tolist(), target.tolist(), stop.tolist()):
            lits = [l for l in tg if l >= 0]
            assert lits and tg[:len(lits)] == lits and st == (len(lits) < d)
            vs = [l >> 1 for l in lits]
            assert len(set(vs)) == len(vs)
            assert all(int(s["assign"][b, v]) < 0 for v in vs)             # free in the state
            # the next `window` clauses of the trail after the state
            fut = []
            for c, tr, flat, lens in rec.rec:
                off = 0
                for t, w in zip(tr.tolist(), lens.tolist()):
                    if t == b and c > s["c"]:
                        fut.append(flat[off:off + w].tolist())
                    off += w
            fut = fut[:window]
            true = {l ^ 1 for c in fut for l in c}
            assert all(l in true for l in lits)
            # the variable with the highest weight comes first
            wt = {}
            for k, c in enumerate(fut):
                for l in c:
                    if int(s["assign"][b, l >> 1]) < 0:
                        wt[l >> 1] = wt.get(l >> 1, 0.0) + 0.5 ** k / len(c)
            assert abs(wt[vs[0]] - max(wt.values())) < 1e-6
            assert len(lits) == min(d, len(wt))


def test_model_gives_the_phases():
    torch.manual_seed(0)
    for seed in range(20):
        r, eng, policy, rec = _episode(seed, n=40, rounds=400, heuristic=True, every=1)
        if r.status == "SAT":
            break
    assert r.status == "SAT"
    true = {2 * (abs(x) - 1) + (x < 0) for x in r.model}
    data = relabel(rec, eng, 6, model=r.model)
    assert data
    for s, trails, target, stop in data:
        assert all(l in true for l in target[target >= 0].tolist())


def test_hindsight_loss_trains_on_stored_states():
    torch.manual_seed(0)
    r, eng, policy, rec = _episode(5, every=3)
    data = relabel(rec, eng, 6)
    m_end = eng.db.m
    assert data[0][0]["m"] < m_end                       # the states see the DB of their time
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    first = last = None
    for _ in range(60):
        tot = 0.0
        for s, trails, target, stop in data[:4]:
            loss, acc = hindsight_loss(policy, eng, s, trails, target, stop)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        first = tot if first is None else first
        last = tot
    assert last < 0.8 * first
    assert policy.prior.activity.shape == (eng.B, eng.n)   # the tracker is back in place


def test_order_free_likelihood():
    """A set of one literal is the sequence; a larger set is at least as likely as any of its
    orders, and the likelihood does not depend on the order the set is given in."""
    torch.manual_seed(0)
    r, eng, policy, rec = _episode(5, every=3)
    from nsat.hindsight import state_view
    import types
    s, trails, target, stop = relabel(rec, eng, 6)[0]
    policy.prior = types.SimpleNamespace(activity=s["activity"])
    view = state_view(eng, s)

    def lp(tg, st, free):
        policy.gen.manual_seed(1)
        with torch.no_grad():
            return policy.log_prob(view, trails, tg, st, order_free=free)

    one = torch.where(torch.arange(6, device=target.device)[None] == 0, target, torch.full_like(target, -1))
    st = torch.ones_like(stop)
    assert torch.allclose(lp(one, st, True)[0], lp(one, st, False)[0], atol=1e-4)
    a, na, _ = lp(target, stop, True)
    b, nb, _ = lp(target, stop, False)
    assert bool((a >= b - 1e-4).all()) and bool((na == nb).all())
    n_t = (target >= 0).sum(1)
    perm = target.clone()
    for i in range(target.shape[0]):
        k = int(n_t[i])
        perm[i, :k] = target[i, :k].flip(0)
    assert torch.allclose(lp(perm, stop, True)[0], a, atol=1e-4)


def test_decoder_without_clause_features():
    """clause_feats=False: the two clause features are zero, the others unchanged, and the
    decoder decides and trains without them."""
    from nsat.gnn import trail_literal_features
    torch.manual_seed(0)
    r, eng, policy, rec = _episode(5, every=3)
    tr = torch.arange(eng.B)
    full, lean = trail_literal_features(eng, tr), trail_literal_features(eng, tr, clause_feats=False)
    assert float(full[..., 3:5].abs().sum()) > 0 and float(lean[..., 3:5].abs().sum()) == 0
    keep = [0, 1, 2, 5, 6, 7]
    assert torch.equal(full[..., keep], lean[..., keep])
    pol = CausalDecoderPolicy(eng, dim=32, n_cand=eng.n, gnn_layers=2, clause_feats=False)
    s, trails, target, stop = relabel(rec, eng, 6)[0]
    loss, _ = hindsight_loss(pol, eng, s, trails, target, stop, order_free=False)
    loss.backward()
    assert torch.isfinite(loss) and pol.key.weight.grad is not None


def test_near_unit_clause_features():
    """near_k, checked at every decision of a run (where the engine's counters are exact for the
    deciding trails): the counter-based sparse pass equals the dense pass restricted to the same
    clauses, the open-binary count is exact, Jeroslow-Wang is a lower bound that reaches the
    exact value when near_k covers every clause."""
    import types
    from nsat.decide import HeuristicPolicy
    from nsat.gnn import trail_literal_features
    seen = {"calls": 0, "learned": 0}

    def fac(eng):
        pol = HeuristicPolicy(eng)
        inner = pol.decide

        def decide(e, tr, d):
            view = types.SimpleNamespace(db=e.db, B=e.B, n=e.n, device=e.device, assign=e.assign,
                                         phase=e.phase, level=e.level, dl=e.dl)
            full = trail_literal_features(e, tr)
            for k in (2, 4):
                sp, de = trail_literal_features(e, tr, near_k=k), trail_literal_features(view, tr, near_k=k)
                assert torch.allclose(sp, de, atol=1e-5)
                assert torch.allclose(sp[..., 4], full[..., 4], atol=1e-5)
                assert bool((sp[..., 3] <= full[..., 3] + 1e-5).all())
            assert torch.allclose(trail_literal_features(e, tr, near_k=int(e.db.width.max())), full, atol=1e-5)
            seen["calls"] += 1
            seen["learned"] = e.db.m - e.db.num_original
            return inner(e, tr, d)

        pol.decide = decide
        return pol

    n = 60
    solve(n, random_ksat(n, int(4.26 * n), 3, seed=5), B=8, d=6, policy_factory=fac, max_rounds=60)
    assert seen["calls"] > 20 and seen["learned"] > 20
