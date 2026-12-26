"""Imitation of the cube teacher (teacher.py): replay the teacher's states in the engine and
teacher-force the block decoder on its next decisions.

Round r puts sample r of every cube run on its trail, so the B trails of a step are the B
different teacher trails, and the coordination input of the decoder (who picked what earlier
in the block) comes from the teacher's joint block. The clauses the runs had learned by then
are added to the shared DB first, as they would be in the solver.
"""
from __future__ import annotations

import os

import torch

from .decide import CausalDecoderPolicy
from .solver import make_engine


class Replay:
    """Engine with one trail per cube run of a teacher instance."""

    def __init__(self, inst: dict, device="cpu", learned: bool = True, max_width: int = 10 ** 9):
        self.inst, self.learned, self.max_width = inst, learned, max_width
        self.runs = inst["runs"]
        self.B, self.d = len(self.runs), inst["d"]
        self.eng = eng = make_engine(inst["n"], inst["clauses"], self.B, device)
        units = (eng.db.width == 1).nonzero(as_tuple=True)[0]
        self._cand = (torch.arange(self.B, device=eng.device).repeat_interleave(units.numel()),
                      units.repeat(self.B))
        self._done = [0] * self.B        # clauses of run b already in the DB
        self.rounds = max(len(r["samples"]) for r in self.runs)
        self.dead = False                # the added clauses refute the formula at level 0

    def load(self, r: int, prior=None):
        """Put sample r of every run on its trail (rounds must be visited in increasing
        order). Returns (trails, target [R, d], stop [R]) for the trails that have the sample
        and reach it without a conflict, or None once the formula is refuted. prior: the
        policy's activity tracker (HeuristicPolicy); its activities are set to the
        teacher's decision order; the saved phases of the engine are set to the teacher's
        phases.

        The engine propagates with the original clauses and the shared short learned clauses,
        the teacher with its own learned clauses, so a few states differ: literals of the
        stack or of the target that are already assigned are dropped."""
        eng, B, d = self.eng, self.B, self.d
        if self.dead:
            return None
        dev = eng.device
        allb = torch.arange(B, device=dev)
        cb, cc = eng.backjump(allb, torch.zeros(B, dtype=torch.long, device=dev))
        eng.conflict[:] = -1
        pb, pc = eng.take_pending()
        cand_b, cand_c = [self._cand[0], cb, pb], [self._cand[1], cc, pc]
        self._cand = (cb[:0], cc[:0])
        samples = [run["samples"][r] if r < len(run["samples"]) else None for run in self.runs]
        if self.learned:
            flat, lens, own = [], [], []
            for b, (run, s) in enumerate(zip(self.runs, samples)):
                upto = max(self._done[b], s[3]) if s is not None else self._done[b]
                for c in run["learned"][self._done[b]:upto]:
                    if len(c) > self.max_width:          # only shorter clauses are shared
                        continue
                    flat += c
                    lens.append(len(c))
                    own.append(b)
                self._done[b] = upto
            if lens:
                _, b2, c2 = eng.add_clauses(torch.tensor(flat, device=dev), torch.tensor(lens, device=dev),
                                            torch.tensor(own, device=dev))
                cand_b.append(b2)
                cand_c.append(c2)
        e = cb[:0]
        eng.propagate(e, e, torch.cat(cand_b), torch.cat(cand_c))
        if bool((eng.conflict >= 0).any()):
            self.dead = True
            return None

        has = torch.tensor([s is not None for s in samples], device=dev)
        L = max([len(s[0]) for s in samples if s is not None] + [1])
        lits = torch.full((B, L), -1, dtype=torch.long)
        tgt = torch.full((B, d), -1, dtype=torch.long)
        stop = torch.zeros(B, dtype=torch.bool)
        for b, s in enumerate(samples):
            if s is not None:
                lits[b, :len(s[0])] = torch.tensor(s[0], dtype=torch.long)
                tgt[b, :len(s[1])] = torch.tensor(s[1][:d], dtype=torch.long)
                stop[b] = s[2]
        lits, tgt, stop = lits.to(dev), tgt.to(dev), stop.to(dev)
        if prior is not None:
            for b, s in enumerate(samples):
                if s is not None:
                    prior.activity[b] = (eng.n - torch.from_numpy(s[6].astype("float32"))).to(dev)

        def value(x):                    # assignment of the variables of x ([B, *], -1 padded)
            return eng.assign[allb[:, None].expand_as(x), x.clamp_min(0) >> 1].long()

        a = value(lits)
        bad = ((lits >= 0) & (a == (lits & 1))).any(1)             # stack contradicts level 0
        lits = torch.where((lits >= 0) & (a < 0), lits, torch.full_like(lits, -1))
        fb, fl = eng.decide(allb, lits)
        eng.propagate(fb, fl)
        for b, s in enumerate(samples):
            if s is not None:
                eng.phase[b] = torch.from_numpy(s[7]).to(dev)
        free = (tgt >= 0) & (value(tgt) < 0)
        tgt = torch.where(free, tgt, torch.full_like(tgt, -1))
        order = torch.argsort(free.long(), dim=1, descending=True, stable=True)
        tgt = tgt.gather(1, order)
        trails = (has & ~bad & (eng.conflict < 0) & free.any(1)).nonzero(as_tuple=True)[0]
        return trails, tgt[trails], stop[trails]


def imitation_loss(policy: CausalDecoderPolicy, eng, trails, target, stop):
    """Mean negative log-likelihood per action (decision or stop), and the fraction of the
    teacher's decisions that are the decoder's argmax."""
    logp, nact, ncorrect = policy.log_prob(eng, trails, target, stop)
    return -logp.sum() / nact.sum().clamp_min(1), float(ncorrect.sum() / (target >= 0).sum().clamp_min(1))


def block_overlap(lits: torch.Tensor, n: int) -> float:
    """Mean pairwise Jaccard overlap of the variable sets of the blocks ([R, d], -1 padded):
    0 = the trails decide on disjoint variables, 1 = all on the same."""
    R = lits.shape[0]
    if R < 2:
        return 0.0
    M = torch.zeros((R, n + 1), device=lits.device)
    M.scatter_(1, torch.where(lits >= 0, lits >> 1, torch.full_like(lits, n)), 1.0)
    M = M[:, :n]
    inter = M @ M.T
    size = M.sum(1)
    jac = inter / (size[:, None] + size[None] - inter).clamp_min(1)
    off = ~torch.eye(R, dtype=torch.bool, device=lits.device)
    return float(jac[off].mean())


def load_policy(path: str, eng) -> CausalDecoderPolicy:
    """Decoder from a checkpoint of scripts/train_imitation.py, bound to eng."""
    ck = torch.load(path, map_location=eng.device, weights_only=False)
    args = {"decoder": "gru", **ck["model_args"]}                # old checkpoints: GRU
    if os.environ.get("NSAT_NEAR_K"):                            # run a checkpoint with other clause features
        args["near_k"] = int(os.environ["NSAT_NEAR_K"])
    policy = CausalDecoderPolicy(eng, **args)
    policy.load_state_dict(ck["model"])
    return policy
