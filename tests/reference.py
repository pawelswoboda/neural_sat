"""Slow, obviously-correct reference implementations used as test oracles."""
from __future__ import annotations

import itertools
from typing import List, Optional

import numpy as np


def brute_force_sat(n: int, clauses_internal: List[List[int]]) -> bool:
    assert n <= 22
    for chunk_start in range(0, 1 << n, 1 << 16):
        x = np.arange(chunk_start, min(1 << n, chunk_start + (1 << 16)), dtype=np.int64)
        ok = np.ones(x.shape, dtype=bool)
        for c in clauses_internal:
            sat = np.zeros(x.shape, dtype=bool)
            for l in c:
                bit = (x >> (l >> 1)) & 1
                sat |= bit == (0 if l & 1 else 1)
            ok &= sat
            if not ok.any():
                break
        if ok.any():
            return True
    return False


def unit_propagate(clauses: List[List[int]], assumptions: List[int]) -> bool:
    """True iff UP from the assumption literals derives a conflict."""
    val = {}
    for l in assumptions:
        if val.get(l >> 1, l & 1 ^ 1) != (l & 1 ^ 1):
            return True
        val[l >> 1] = l & 1 ^ 1  # 1 = var true
    changed = True
    while changed:
        changed = False
        for c in clauses:
            free, sat = [], False
            for l in c:
                v = val.get(l >> 1)
                if v is None:
                    free.append(l)
                elif v == (l & 1 ^ 1):
                    sat = True
                    break
            if sat:
                continue
            if not free:
                return True
            if len(free) == 1:
                val[free[0] >> 1] = free[0] & 1 ^ 1
                changed = True
    return False


def is_rup(clauses: List[List[int]], clause: List[int]) -> bool:
    return unit_propagate(clauses, [l ^ 1 for l in clause])


def ref_1uip(level, reason, wave, clause_of, conflict: List[int]):
    """Sequential MiniSat-style 1UIP on one trail (dicts/lists indexed by var).
    Returns (uip_var, set of lower-level vars) -- no minimisation, level-0 vars dropped."""
    L = max(level[l >> 1] for l in conflict)
    trailL = sorted((v for v in range(len(level)) if level[v] == L), key=lambda v: -wave[v])
    seen, low, path = set(), set(), [0]

    def process(cl, skip):
        for l in cl:
            v = l >> 1
            if v == skip or v in seen or level[v] == 0:
                continue
            seen.add(v)
            if level[v] == L:
                path[0] += 1
            else:
                low.add(v)

    process(conflict, None)
    for v in trailL:
        if v not in seen:
            continue
        path[0] -= 1
        if path[0] == 0:
            return v, low
        process(clause_of(reason[v]), v)
    raise AssertionError("no UIP found")
