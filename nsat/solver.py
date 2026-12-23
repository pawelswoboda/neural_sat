"""Round-based driver: propagate all trails -> analyse conflicts -> backjump + share clauses
-> decide a block for every trail at fixpoint."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

from .clausedb import ClauseDB
from .cnf import to_internal
from .engine import BatchedCDCL


@dataclass
class SolveResult:
    status: str                       # SAT / UNSAT / UNKNOWN
    model: Optional[List[int]] = None  # DIMACS literals
    rounds: int = 0
    seconds: float = 0.0
    stats: dict = field(default_factory=dict)
    learned: Optional[List[List[int]]] = None  # internal literals, in derivation order


def make_engine(n: int, clauses: List[List[int]], B: int, device="cpu"):
    internal = to_internal(clauses)
    if internal is None:
        return None
    return BatchedCDCL(ClauseDB(n, internal, device), B)


def solve(n: int, clauses: List[List[int]], B: int = 64, d: int = 64,
          policy_factory: Optional[Callable] = None, device="cpu", max_rounds: int = 100000,
          time_limit: Optional[float] = None, minimize: bool = True, uip_fn=None, expand_fn=None,
          log_proof: bool = False, analysis_hook: Optional[Callable] = None) -> SolveResult:
    t0 = time.time()
    eng = make_engine(n, clauses, B, device)
    if eng is None:
        return SolveResult("UNSAT", learned=[] if log_proof else None)
    db, dev = eng.db, eng.device
    from .decide import HeuristicPolicy
    policy = policy_factory(eng) if policy_factory else HeuristicPolicy(eng)
    learned = [] if log_proof else None
    orig = (db.lits.clone(), db.start.clone(), db.width.clone())

    def result(status, model=None, rnd=0):
        return SolveResult(status, model, rnd, time.time() - t0, dict(eng.stats), learned)

    units = (db.width == 1).nonzero(as_tuple=True)[0]
    cand_b = torch.arange(B, device=dev).repeat_interleave(units.numel())
    cand_c = units.repeat(B)
    e = torch.empty(0, dtype=torch.long, device=dev)
    fb, fl = e, e
    rnd = 0
    for rnd in range(max_rounds):
        if time_limit is not None and time.time() - t0 > time_limit:
            break
        eng.propagate(fb, fl, cand_b, cand_c)
        cand_b, cand_c = e, e
        conf = (eng.conflict >= 0).nonzero(as_tuple=True)[0]
        busy = torch.zeros(B, dtype=torch.bool, device=dev)
        if conf.numel():
            an = eng.analyze(conf, uip_fn=uip_fn, expand_fn=expand_fn, minimize=minimize)
            if an.unsat:
                return result("UNSAT", rnd=rnd)
            if analysis_hook is not None:
                analysis_hook(eng, an)
            b1, c1 = eng.backjump(conf, an.backjump)
            m_before = db.m
            _, b2, c2 = eng.add_clauses(an.flat, an.lengths, conf)
            if log_proof:
                learned.extend(db.clause(c) for c in range(m_before, db.m))
            eng.conflict[conf] = -1
            b3, c3 = eng.take_pending()
            policy.on_learned(eng, an)
            cand_b, cand_c = torch.cat([b1, b2, b3]), torch.cat([c1, c2, c3])
            busy[conf] = True
        full = ((eng.assign >= 0).all(1) & ~busy).nonzero(as_tuple=True)[0]
        for b in full.tolist():
            if _satisfies(eng.assign[b], *orig):
                a = eng.assign[b].tolist()
                return result("SAT", [(v + 1) if a[v] == 1 else -(v + 1) for v in range(n)], rnd)
        dec = (~busy & (eng.assign < 0).any(1)).nonzero(as_tuple=True)[0]
        if dec.numel():
            with torch.no_grad():
                lits = policy.decide(eng, dec, d)
            fb, fl = eng.decide(dec, lits)
        else:
            fb, fl = e, e
    return result("UNKNOWN", rnd=rnd)


def _satisfies(assign_row, lits, start, width) -> bool:
    a = assign_row[lits >> 1].long()
    true = (a >= 0) & (a == 1 - (lits & 1))
    cl = torch.repeat_interleave(torch.arange(width.numel(), device=lits.device), width)
    sat = torch.zeros(width.numel(), dtype=torch.long, device=lits.device).index_add_(0, cl, true.long())
    return bool((sat > 0).all())
