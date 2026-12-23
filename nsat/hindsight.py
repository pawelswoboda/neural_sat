"""Hindsight relabelling for the block decoder: train on the solver's own runs, no teacher.

An episode is one run of the solver with some behaviour policy (the decoder itself or the
heuristic). A Recorder around the policy stores the state of all trails at some decision rounds
and every clause the trails learn. After the episode each stored state gets the block the
trail should have decided, read off what happened afterwards:

  * variables: those of the next `window` clauses the trail learned after the state, weighted
    by gamma^k / width (k = 0 for the next clause; short clauses count more), restricted to the
    variables that were free in the state, best first;
  * polarity: the value the variable had in those conflicts (the negation of its literal in
    the learned clause), so the block walks straight into the conflicts the trail reached only
    after a detour. If the episode found a model, the polarity is the model's instead;
  * stop: the block ends early when fewer than d variables qualify.

The decoder is then teacher-forced on these blocks exactly as in imitation (decide.log_prob).
The clause DB only grows, so the DB of a stored state is a prefix of the final one and the
states need no replay.
"""
from __future__ import annotations

import types
from typing import List, Optional

import torch

from .decide import CausalDecoderPolicy


class Recorder:
    """Policy wrapper: snapshots of the trail states every `every` decision rounds (starting at
    `offset`, at most `max_snaps`) and all learned clauses with the round they came from.
    prior: the activity tracker whose order the decoder sees (HeuristicPolicy)."""

    def __init__(self, inner, prior, every: int = 4, offset: int = 0, max_snaps: int = 10 ** 9):
        self.inner, self.prior = inner, prior
        self.every, self.offset, self.max_snaps = every, offset, max_snaps
        self.calls = 0
        self.snaps: List[dict] = []
        self.rec = []                     # (decision round, trails, flat literals, lengths)

    def decide(self, eng, trails, d):
        if self.calls % self.every == self.offset % self.every and len(self.snaps) < self.max_snaps:
            self.snaps.append(dict(c=self.calls, m=eng.db.m, nnz=eng.db.nnz, trails=trails.clone(),
                                   assign=eng.assign.clone(), phase=eng.phase.clone(),
                                   level=eng.level.to(torch.int32), dl=eng.dl.clone(),
                                   activity=self.prior.activity.clone()))
        self.calls += 1
        return self.inner.decide(eng, trails, d)

    def on_learned(self, eng, an):
        self.rec.append((self.calls, an.trails.clone(), an.flat.clone(), an.lengths.clone()))
        self.inner.on_learned(eng, an)


def relabel(rec: Recorder, eng, d: int, window: int = 8, gamma: float = 0.7,
            model: Optional[List[int]] = None):
    """Hindsight blocks for the snapshots of an episode.

    Returns a list of (snapshot, trails [R], target [R, d] (-1 padded), stop [R]); snapshots
    without any labelled trail are dropped. model: DIMACS literals of a model the episode found."""
    dev, B, n = eng.device, eng.B, eng.n
    if rec.rec:
        ct = torch.cat([r[1] for r in rec.rec])
        cidx = torch.cat([torch.full_like(r[1], r[0]) for r in rec.rec])
        flat = torch.cat([r[2] for r in rec.rec])
        lens = torch.cat([r[3] for r in rec.rec])
    else:
        ct = cidx = flat = lens = torch.empty(0, dtype=torch.long, device=dev)
    K = ct.numel()
    seg = torch.repeat_interleave(torch.arange(K, device=dev), lens)
    # position of every clause among the clauses of its trail (the records are in time order)
    o = torch.argsort(ct, stable=True)
    cnt = torch.bincount(ct, minlength=B)
    ordn = torch.empty_like(ct)
    ordn[o] = torch.arange(K, device=dev) - (torch.cumsum(cnt, 0) - cnt)[ct[o]]
    val = None
    if model is not None:
        val = torch.zeros(n, dtype=torch.long, device=dev)
        for x in model:
            val[abs(x) - 1] = int(x > 0)
    out = []
    for s in rec.snaps:
        past = torch.bincount(ct[cidx <= s["c"]], minlength=B)   # learned before the snapshot
        k = ordn - past[ct]
        use = (k >= 0) & (k < window)
        w = torch.where(use, gamma ** k.clamp_min(0).float() / lens.float(), torch.zeros(K, device=dev))
        score = torch.zeros((B, 2 * n), device=dev)
        score.index_put_((ct[seg], flat ^ 1), w[seg], accumulate=True)   # the literal that was true
        s0, s1 = score[:, 0::2], score[:, 1::2]
        var = s0 + s1
        if val is None:
            neg = (s1 > s0).long()
        else:
            neg = (1 - val)[None].expand(B, -1)
            # trails without later conflicts still get the model's phases, in activity order
            var = var + 1e-6 * s["activity"] / s["activity"].max().clamp_min(1e-30)
        var = var.masked_fill(s["assign"] >= 0, 0.0)
        top, v = torch.topk(var, min(d, n), dim=1)
        target = torch.where(top > 0, 2 * v + neg.gather(1, v), torch.full_like(v, -1))
        if target.shape[1] < d:
            target = torch.cat([target, target.new_full((B, d - target.shape[1]), -1)], 1)
        nt = (target >= 0).sum(1)
        tr = s["trails"][nt[s["trails"]] > 0]
        if tr.numel():
            out.append((s, tr, target[tr], nt[tr] < d))
    return out


class _DBView:
    """The clause DB as it was when it had m clauses (the DB is append-only)."""

    def __init__(self, db, m: int, nnz: int):
        self.n, self.device, self.num_original, self.m = db.n, db.device, db.num_original, m
        self.lits, self.width, self.start = db._lits[:nnz], db._width[:m], db._start[:m]


def state_view(eng, s: dict):
    """What the decoder reads of an engine, for the stored state s."""
    return types.SimpleNamespace(db=_DBView(eng.db, s["m"], s["nnz"]), B=eng.B, n=eng.n, device=eng.device,
                                 assign=s["assign"], phase=s["phase"], level=s["level"], dl=s["dl"])


def hindsight_loss(policy: CausalDecoderPolicy, eng, s: dict, trails, target, stop, order_free: bool = True):
    """Negative log-likelihood per action of the hindsight blocks in the stored state s, and
    the fraction of steps at which the decoder's argmax is a decision of the block.
    order_free: the block counts as a set (decide.log_prob); the order of a hindsight block
    carries little information and costs about two nats per step to fit."""
    prior = policy.prior
    policy.prior = types.SimpleNamespace(activity=s["activity"])
    try:
        logp, nact, ncorrect = policy.log_prob(state_view(eng, s), trails, target, stop, order_free)
    finally:
        policy.prior = prior
    return -logp.sum() / nact.sum().clamp_min(1), float(ncorrect.sum() / (target >= 0).sum().clamp_min(1))
