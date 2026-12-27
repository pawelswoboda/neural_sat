"""Decision policies: produce an ordered block of up to d literals per trail.

Order matters: decision i of a block gets virtual level dl+1+i, so the block is a short
causal sequence. Both policies decode all trails in parallel.

Diversity across trails comes from
  * per-trail state: own assignment, own saved phases, own activities (bumped only by the
    trail's own conflicts), so trails drift apart as they learn different clauses;
  * stochastic decoding (Gumbel / temperature) -> exact log-probs for RL;
  * cross-trail repulsion: penalty on literals many trails picked recently;
  * optional cube prefixes: the first k decisions are forced to the bits of the trail id,
    partitioning the search space between trails (CubePolicy wraps any policy).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .engine import Analysis, BatchedCDCL


def _gumbel_like(x: torch.Tensor, gen: Optional[torch.Generator]) -> torch.Tensor:
    u = torch.rand(x.shape, generator=gen, device=x.device).clamp_(1e-10, 1 - 1e-10)
    return -torch.log(-torch.log(u))


class HeuristicPolicy:
    """Per-trail VSIDS-style activities + saved phases, sampled with Gumbel-top-d
    (= Plackett-Luce sampling without replacement)."""

    def __init__(self, eng: BatchedCDCL, tau: float = 0.3, phase_flip: float = 0.02,
                 decay: float = 0.95, repulsion: float = 0.0, cube_vars: int = 0, seed: int = 0):
        db, B, n, dev = eng.db, eng.B, eng.n, eng.device
        self.tau, self.phase_flip, self.decay = tau, phase_flip, decay
        self.repulsion, self.cube_vars = repulsion, cube_vars
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        # Jeroslow-Wang initial scores
        cl_of = torch.repeat_interleave(torch.arange(db.m, device=dev), db.width)
        jw = torch.zeros(n, device=dev).index_add_(0, db.lits >> 1, 2.0 ** -db.width[cl_of].float())
        jw = jw / jw.max().clamp_min(1e-12)
        self.activity = jw[None].repeat(B, 1) + 1e-3 * torch.rand((B, n), generator=self.gen, device=dev)
        self.inc = torch.ones(B, device=dev)
        self.usage = torch.zeros(n, device=dev)
        self.cube = torch.argsort(jw, descending=True)[:cube_vars]

    def scores(self, eng: BatchedCDCL, trails: torch.Tensor) -> torch.Tensor:
        """Log-activity per (trail, var); -inf for assigned variables."""
        s = torch.log(self.activity[trails] + 1e-30) - self.repulsion * self.usage[None]
        return s.masked_fill(eng.assign[trails] >= 0, -math.inf)

    def polarity(self, eng: BatchedCDCL, trails, v):
        """Saved phase with random flips; returns literals."""
        ph = eng.phase[trails[:, None].expand_as(v), v].long()
        flip = torch.rand(v.shape, generator=self.gen, device=v.device) < self.phase_flip
        ph = torch.where(flip, 1 - ph, ph)
        return 2 * v + (1 - ph)

    def decide(self, eng: BatchedCDCL, trails: torch.Tensor, d: int) -> torch.Tensor:
        s = self.scores(eng, trails)
        noisy = s / self.tau + _gumbel_like(s, self.gen)
        k = min(d, eng.n)
        val, v = torch.topk(noisy, k, dim=1)
        lits = self.polarity(eng, trails, v)
        if self.cube_vars:
            lits = self._apply_cube(eng, trails, lits, val)
        lits = torch.where(torch.isfinite(val), lits, torch.full_like(lits, -1))
        self._update_usage(lits, eng.n)
        return lits

    def _apply_cube(self, eng, trails, lits, val):
        """Put still-unassigned cube variables first, with polarity = bits of the trail id."""
        R, k = lits.shape
        cv = self.cube[None].expand(R, -1)
        bits = (trails[:, None] >> torch.arange(cv.shape[1], device=lits.device)) & 1
        free = eng.assign[trails[:, None].expand_as(cv), cv] < 0
        forced = torch.where(free, 2 * cv + bits, torch.full_like(cv, -1))
        # drop forced vars from the sampled block, then prepend
        dup = ((lits[:, :, None] >> 1) == cv[:, None, :]).any(-1)
        rest = torch.where(dup, torch.full_like(lits, -1), lits)
        rest_val = torch.where(dup, torch.full_like(val, -math.inf), val)
        allv = torch.cat([forced, rest], 1)
        allval = torch.cat([torch.where(free, 0.0, -math.inf).to(val.dtype), rest_val], 1)
        order = torch.argsort(torch.isfinite(allval).long(), dim=1, descending=True, stable=True)
        val[:] = allval.gather(1, order)[:, :k]
        return allv.gather(1, order)[:, :k]

    def _update_usage(self, lits, n):
        v = lits[lits >= 0] >> 1
        cnt = torch.bincount(v, minlength=n).float() / max(1, lits.shape[0])
        self.usage.mul_(0.9).add_(0.1 * cnt)

    def on_learned(self, eng: BatchedCDCL, an: Analysis):
        seg = torch.repeat_interleave(torch.arange(an.trails.numel(), device=eng.device), an.lengths)
        b = an.trails[seg]
        self.activity.index_put_((b, an.flat >> 1), self.inc[b], accumulate=True)
        self.inc[an.trails] /= self.decay
        big = self.inc > 1e20
        if bool(big.any()):
            self.activity[big] *= 1e-20
            self.inc[big] *= 1e-20


class CubePolicy:
    """Wraps a policy so that trail b keeps cube b: whenever one of the cube variables is free,
    it is decided first, with the polarity given by the bits of b (bit set = false). The
    cubes split the search space between the trails (teacher.cube_literals)."""

    def __init__(self, inner, cube):
        self.inner = inner
        self.cube = torch.as_tensor(cube, dtype=torch.long)

    def decide(self, eng: BatchedCDCL, trails: torch.Tensor, d: int) -> torch.Tensor:
        lits = self.inner.decide(eng, trails, d)
        cv = self.cube.to(eng.device)[None].expand(trails.numel(), -1)
        bits = (trails[:, None] >> torch.arange(cv.shape[1], device=eng.device)) & 1
        free = eng.assign[trails[:, None].expand_as(cv), cv] < 0
        forced = torch.where(free, 2 * cv + bits, torch.full_like(cv, -1))
        dup = ((lits[:, :, None] >> 1) == cv[:, None, :]).any(-1)
        allv = torch.cat([forced, torch.where(dup, torch.full_like(lits, -1), lits)], 1)
        order = torch.argsort((allv >= 0).long(), dim=1, descending=True, stable=True)
        return allv.gather(1, order)[:, :d]

    def on_learned(self, eng: BatchedCDCL, an: Analysis):
        self.inner.on_learned(eng, an)


class _Attention(nn.Module):
    """Multi-head attention with the key / value projections split off, so the projections of a
    fixed memory are computed once per block and not at every step."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))

    def _split(self, x):                                          # [R, S, D] -> [R, H, S, D/H]
        return x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    def kv(self, mem):
        return self._split(self.k(mem)), self._split(self.v(mem))

    def forward(self, x, k, v, mask=None):
        y = nn.functional.scaled_dot_product_attention(self._split(self.q(x)), k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(x.shape))


class _DecoderLayer(nn.Module):
    """Pre-norm transformer decoder layer: self-attention over the tokens of the block so far,
    cross-attention over the trail's candidate literals, feed-forward."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.sa, self.ca = _Attention(dim, heads), _Attention(dim, heads)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)

    def step(self, x, cache, mem_kv, mem_mask):
        """x: [R, 1, D] the newest token. cache: keys / values of the earlier tokens of this
        layer (extended here), so a step costs one token, and no causal mask is needed."""
        y = self.ln1(x)
        k, v = self.sa.kv(y)
        if cache:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        cache[:] = [k, v]
        x = x + self.sa(y, k, v)
        x = x + self.ca(self.ln2(x), *mem_kv, mask=mem_mask)
        return x + self.ff(self.ln3(x))


class CausalDecoderPolicy(nn.Module):
    """Coordinated autoregressive decoding of the decision block, all trails in parallel.

    Shared weights for all trails; trails differ through
      * their state: per-trail literal features (gnn.trail_literal_features) + VSIDS order,
      * a code z_b per trail slot (the bits of b, i.e. its cube under CubePolicy), fed into
        the initial state and the queries,
      * coordination: at step t every candidate sees the fraction of trails that picked it
        (or its negation) at steps < t of this block -- one cross-trail reduction per step.
    What makes trails actually *different* is the training signal: imitation of teacher
    trails that differ (imitate.py), later a set-level reward.

    Step t: decoder state -> query, pointer attention over the trail's 2K candidate literals
    (top-K variables by a cheap per-trail score), sample, feed the chosen literal back.
    An optional stop action ends a block early.

    decoder="transformer" (default): the block is a token sequence -- a start token made of
    the trail summary, then the keys of the literals picked so far, with position embeddings.
    `dec_layers` pre-norm decoder layers (self-attention over the tokens, cross-attention over
    the candidates) give the state of the step. decoder="gru": the state is a GRU cell fed
    with the picked keys (the first version; checkpoints without a `decoder` entry are GRU).

    The weights do not depend on the instance; bind() attaches the policy to an engine.
    """

    def __init__(self, eng: BatchedCDCL, dim: int = 64, n_cand: int = 256, tau: float = 1.0,
                 max_d: int = 256, stop_action: bool = True, prior: Optional[HeuristicPolicy] = None,
                 gnn=None, gnn_layers: int = 3, gnn_heads: int = 0, refresh_every: int = 8, latent_dim: int = 8,
                 coordinate: bool = True, seed: int = 0, decoder: str = "transformer", dec_layers: int = 2,
                 dec_heads: int = 4, clause_feats: bool = True, near_k: int = 4):
        super().__init__()
        from .gnn import N_TRAIL_FEAT, FormulaGNN
        self.dim, self.n_cand, self.tau, self.stop_action = dim, n_cand, tau, stop_action
        self.refresh_every, self.coordinate = refresh_every, coordinate
        self.latent_dim, self.seed = latent_dim, seed
        self.near_k = near_k                  # > 0: these two from clauses with <= near_k non-false literals
        self.clause_feats = clause_feats      # False: no residual Jeroslow-Wang / open-binary inputs
        self.gnn = gnn or FormulaGNN(dim, gnn_layers, gnn_heads)
        self.lit_score = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.feat_score = nn.Linear(N_TRAIL_FEAT + 2, 1)          # + two channels of the activity rank
        self.key = nn.Linear(dim + N_TRAIL_FEAT + 2, dim)
        self.init = nn.Sequential(nn.Linear(2 * dim + latent_dim + 2, dim), nn.ReLU(), nn.Linear(dim, dim))
        assert decoder in ("transformer", "gru"), decoder
        self.decoder = decoder
        if decoder == "gru":
            self.cell = nn.GRUCell(dim, dim)
        else:
            self.layers = nn.ModuleList(_DecoderLayer(dim, dec_heads) for _ in range(dec_layers))
            self.tok = nn.Linear(dim, dim)
            self.ln_out = nn.LayerNorm(dim)
        self.query = nn.Linear(dim + latent_dim, dim)
        self.pos = nn.Embedding(max_d, dim)
        self.stop = nn.Linear(dim, 1)
        self.w_coord = nn.Parameter(torch.tensor([-1.0, -1.0]))   # same literal / its negation
        self.bind(eng, prior)

    def bind(self, eng: BatchedCDCL, prior: Optional[HeuristicPolicy] = None):
        """Attach to an engine: fresh VSIDS activity tracker, trail codes, no cached embedding."""
        self.prior = prior or HeuristicPolicy(eng, seed=self.seed)
        self.gen = self.prior.gen
        ar = torch.arange(eng.B, device=eng.device)
        bits = (ar[:, None] >> torch.arange(self.latent_dim, device=eng.device)) & 1
        self.z = bits.float() * 2 - 1
        self._emb, self._calls = None, 0
        self.to(eng.device)
        return self

    @torch.no_grad()
    def refresh(self, eng: BatchedCDCL):
        """Rerun the formula GNN on the current (extended) clause DB, warm-started."""
        self._emb = tuple(x.detach() for x in self.gnn(eng.db, warm=self._emb))

    def decide(self, eng: BatchedCDCL, trails: torch.Tensor, d: int, greedy: bool = False):
        lits, _ = self.decode(eng, trails, d, greedy)
        return lits

    def decode(self, eng: BatchedCDCL, trails: torch.Tensor, d: int, greedy: bool = False):
        """Sample a block per trail. Returns (lits [R, d], -1 padded; log-prob [R])."""
        out, logp, _, _, _ = self._run(eng, trails, d, greedy)
        return out, logp

    def log_prob(self, eng: BatchedCDCL, trails: torch.Tensor, target: torch.Tensor, stop: torch.Tensor,
                 order_free: bool = False):
        """Teacher forcing with gradients through the GNN. target: [R, d] literals on free
        variables, -1 padded at the end; stop[R]: the block ends with the stop action.
        Returns (log-prob [R], number of actions [R], number of decisions the argmax gets
        right [R]).

        order_free: the target is a set. Every step is scored by the probability of picking any
        target literal that is still left, and the one the decoder likes best is fed back (the
        result is then the log-probability of that order with the set as the event of each
        step, not of one fixed sequence)."""
        _, logp, _, nact, ncorrect = self._run(eng, trails, target.shape[1], target=target, stop=stop,
                                               order_free=order_free)
        return logp, nact, ncorrect

    def _run(self, eng, trails, d, greedy=False, target=None, stop=None, order_free=False):
        from .gnn import trail_literal_features
        forced = target is not None
        if forced:
            H = self.gnn(eng.db)[0]
        else:
            if self._emb is None or self._calls % self.refresh_every == 0:
                self.refresh(eng)
            self._calls += 1
            H = self._emb[0]                                      # [2n, D]
        R, n, dev = trails.numel(), eng.n, eng.device
        F = trail_literal_features(eng, trails, self.clause_feats, self.near_k)   # [R, 2n, Ft]
        # position of every variable among the trail's free variables in the order of the
        # activity tracker (0 = the variable VSIDS would decide next)
        act = self.prior.activity[trails].masked_fill(eng.assign[trails] >= 0, -math.inf)
        rank = torch.empty_like(act)
        rank.scatter_(1, act.argsort(1, descending=True),
                      torch.arange(n, device=dev, dtype=act.dtype)[None].expand(R, -1))
        act = torch.stack([1 / (1 + rank), 1 - torch.log1p(rank) / math.log1p(n)], -1)
        F = torch.cat([F, act.repeat_interleave(2, 1)], -1)

        # cheap per-(trail, literal) score -> top-K candidate variables per trail
        s = self.lit_score(H).squeeze(-1)[None] + self.feat_score(F).squeeze(-1)   # [R, 2n]
        vs = torch.logaddexp(s[:, 0::2], s[:, 1::2]).masked_fill(eng.assign[trails] >= 0, -math.inf)
        K = min(self.n_cand, n)
        noisy = vs.detach() + self.tau * _gumbel_like(vs, self.gen)
        if forced:                                                # the targets are always candidates
            assert K >= d, "n_cand must be at least the block length"
            tr, tc = (target >= 0).nonzero(as_tuple=True)
            noisy[tr, target[tr, tc] >> 1] = 1e9
            tlen = (target >= 0).sum(1)
        pv, cv = torch.topk(noisy, K, dim=1)
        avail = torch.isfinite(pv)
        cand = torch.cat([2 * cv, 2 * cv + 1], 1)                 # [R, 2K]
        rr = torch.arange(R, device=dev)[:, None]
        if forced and order_free:                                 # target literals still to be picked
            rem = (cand[:, :, None] == target[:, None, :]).any(-1)
        E = self.key(torch.cat([H[cand], F[rr, cand]], -1))       # [R, 2K, D]
        bias = s[rr, cand]
        mask = torch.cat([avail, avail], 1)

        z = self.z[trails]
        tru = F[..., 0]
        fre = F[..., 2]
        nt, nf = tru.sum(1, keepdim=True), fre.sum(1, keepdim=True)
        h = self.init(torch.cat([tru @ H / nt.clamp_min(1), fre @ H / nf.clamp_min(1), z,
                                 nt / (2 * n), eng.dl[trails, None].float() / n], 1))
        out = torch.full((R, d), -1, dtype=torch.long, device=dev)
        logp = torch.zeros(R, device=dev)
        alive = torch.ones(R, dtype=torch.bool, device=dev)
        stopped = torch.zeros(R, dtype=torch.bool, device=dev)
        nact = torch.zeros(R, dtype=torch.long, device=dev)
        ncorrect = torch.zeros(R, dtype=torch.long, device=dev)
        rows = torch.arange(R, device=dev)
        picked = torch.zeros(2 * n, device=dev)                   # cross-trail counts this block
        scale = 1.0 / math.sqrt(self.dim)
        tf = self.decoder == "transformer"
        if tf:
            mem_kv = [l.ca.kv(E) for l in self.layers]             # once per block
            mem_mask = (mask | ~mask.any(1, keepdim=True))[:, None, None, :]
            caches = [[] for _ in self.layers]
            x, h0 = h, h                                           # start token: the trail summary
        for t in range(d):
            if forced:
                has = t < tlen
                alive = has | (stop & (tlen == t)) if self.stop_action else has
            else:
                alive = alive & mask.any(1)
            if not bool(alive.any()):
                break
            pe = self.pos.weight[min(t, self.pos.num_embeddings - 1)]
            if tf:
                y = (x + pe)[:, None]
                for layer, cache, kv in zip(self.layers, caches, mem_kv):
                    y = layer.step(y, cache, kv, mem_mask)
                h = self.ln_out(y[:, 0])
                q = self.query(torch.cat([h, z], 1))
            else:
                q = self.query(torch.cat([h + pe, z], 1))
            logits = torch.einsum("rkd,rd->rk", E, q) * scale + bias
            if self.coordinate:
                logits = logits + (self.w_coord[0] * picked[cand] + self.w_coord[1] * picked[cand ^ 1]) / R
            logits = logits.masked_fill(~mask, -math.inf)
            if self.stop_action:
                st = self.stop(h) if t > 0 else torch.full((R, 1), -math.inf, device=dev)
                logits = torch.cat([logits, st], 1)
            logits = logits / self.tau
            lsm = torch.log_softmax(logits.masked_fill(~alive[:, None], 0.0), 1)
            step_lp = None
            if forced and order_free:
                lr = lsm[:, :2 * K].masked_fill(~rem, -math.inf)
                j = torch.where(has, lr.detach().argmax(1), torch.full_like(rows, 2 * K if self.stop_action else 0))
                am = lsm.argmax(1)
                ncorrect += has & (am < 2 * K) & rem[rows, am.clamp_max(2 * K - 1)]
                step_lp = torch.where(has, torch.logsumexp(lr.masked_fill(~has[:, None], 0.0), 1), lsm[rows, j])
                rem[rows[has], j[has]] = False
            elif forced:
                j = (cand == target[:, t, None]).long().argmax(1)  # position of the target literal
                j = torch.where(has, j, torch.full_like(j, 2 * K if self.stop_action else 0))
                ncorrect += has & (lsm.argmax(1) == j)
            else:
                j = logits.argmax(1) if greedy else (logits + _gumbel_like(logits, self.gen)).argmax(1)
            nact += alive
            logp = logp + torch.where(alive, lsm[rows, j] if step_lp is None else step_lp, torch.zeros_like(logp))
            take = alive & (j < 2 * K)
            stopped |= alive & ~take
            jj = torch.where(take, j, torch.zeros_like(j))
            lt = cand[rows[take], jj[take]]
            out[take, t] = lt
            picked.index_add_(0, lt, torch.ones_like(lt, dtype=picked.dtype))
            slot = jj % K
            mask[rows[take], slot[take]] = False
            mask[rows[take], slot[take] + K] = False
            x = torch.where(take[:, None], E[rows, jj], torch.zeros_like(h))
            if tf:
                x = self.tok(x) + h0                               # next token: the pick, in its trail
            else:
                h = torch.where(alive[:, None], self.cell(x, h), h)
            alive = take
        return out, logp, stopped, nact, ncorrect

    def on_learned(self, eng: BatchedCDCL, an: Analysis):
        self.prior.on_learned(eng, an)
