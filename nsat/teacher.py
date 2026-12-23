"""CaDiCaL as imitation teacher: one run per cube, decisions logged as block targets.

The 2^k cubes over the k highest-scoring variables split the search space, so the B = 2^k
teacher trails are guaranteed to differ; trail b gets the cube given by the bits of b. Cubes
are passed as assumptions, so every clause a run learns follows from the formula alone and
can be shared with all trails.

A run is cut into the blocks the student has to produce: a block starts at the teacher's
decision stack and holds its next decisions (made with propagation in between) until it has
d of them or the search backtracks. A block that ends in a conflict ends with the stop action.

The teacher decides by its conflict history, which the formula and the trail do not show. Each
block therefore carries the teacher's decision state at that point: the position of every
variable in its decision order and the phase it would get.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import List, Optional

import numpy as np

from .cnf import write_dimacs

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TRACE_BIN = os.path.join(ROOT, "tools", "bin", "cadical_trace")


def ensure_tracer() -> str:
    if not os.path.exists(TRACE_BIN):
        subprocess.run(["bash", os.path.join(ROOT, "tools", "build_cadical_trace.sh")], check=True)
    return TRACE_BIN


def _internal(x: int) -> int:
    return 2 * (abs(x) - 1) + (x < 0)


def cube_vars(n: int, clauses: List[List[int]], k: int) -> List[int]:
    """The k variables (0-based) with the highest Jeroslow-Wang score."""
    jw = [0.0] * n
    for c in clauses:
        for x in c:
            jw[abs(x) - 1] += 2.0 ** -len(c)
    return sorted(range(n), key=lambda v: -jw[v])[:k]


def cube_literals(cube: List[int], b: int) -> List[int]:
    """Internal literals of cube b: bit i of b set = variable cube[i] is false (the same
    convention as decide.CubePolicy)."""
    return [2 * v + ((b >> i) & 1) for i, v in enumerate(cube)]


def trace(cnf: str, assumptions: List[int], conflicts: int, seed: int,
          max_width: int = 10 ** 9) -> np.ndarray:
    """Event stream [E, 2] of one CaDiCaL run (see tools/cadical_trace.cpp)."""
    fd, out = tempfile.mkstemp(suffix=".trace")
    os.close(fd)
    try:
        subprocess.run([ensure_tracer(), cnf, out, str(conflicts), str(seed), str(max_width)]
                       + [str(a) for a in assumptions], check=True)
        return np.fromfile(out, dtype=np.int32).reshape(-1, 2)
    finally:
        os.remove(out)


def blocks(events: np.ndarray, n: int, k: int, d: int, max_width: int = 8, decay: float = 0.95) -> dict:
    """Cut a run (traced with all learned clauses) into samples
    (stack, target, stop, n_learned, activity, n_conflicts, rank, phase): the decision stack at the start
    of the block (internal literals, cube included), the next <= d decisions, whether the
    block was ended by a conflict, how many clauses of width <= max_width the run had learned
    before it (those are shared with the other trails), None (formerly a bump activity), the
    number of conflicts so far, and the teacher's decision state: the
    position of every variable in its decision order (int16 [n], 0 = first) and the phase it
    would give it (int8 [n], 1 = true)."""
    levels: List[int] = []       # decision literal per level (DIMACS; 0 = pseudo level)
    samples, learned, cur = [], [], []
    start: List[int] = []
    tgt: List[int] = []
    n_learned = decisions = n_conf = n_conf0 = 0
    conflict = False             # a clause was learned since the last backtrack
    is_state = events[:, 0] == 5  # decision states: one record per variable, n in a row
    states = events[is_state, 1].reshape(-1, n)
    n_states = np.cumsum(is_state) // n
    rest = np.nonzero(~is_state)[0]
    snap = 0                     # number of states written before the block started
    status = 0

    def emit(stop):
        if snap:
            x = states[snap - 1]
            rank, phase = (np.abs(x) - 1).astype(np.int16), (x > 0).astype(np.int8)
        else:
            rank, phase = np.zeros(n, dtype=np.int16), np.ones(n, dtype=np.int8)
        samples.append(([_internal(x) for x in start], [_internal(x) for x in tgt], stop, n_learned,
                        None, n_conf0, rank, phase))

    for i, (t, v) in zip(n_states[rest].tolist(), events[rest].tolist()):
        if t == 0:
            levels.append(v)
            if len(levels) > k and v:           # the first k levels are the cube
                decisions += 1
                if not tgt:
                    start, n_learned = [x for x in levels[:-1] if x], len(learned)
                    snap, n_conf0 = i, n_conf
                tgt.append(v)
                if len(tgt) == d:
                    emit(False)
                    tgt = []
        elif t == 1:
            if tgt:
                emit(conflict)                  # a restart cuts the block without a stop
                tgt = []
            del levels[v:]
            conflict = False
        elif t == 2:
            if v:
                cur.append(_internal(v))
            else:
                n_conf += 1
                if len(cur) <= max_width:
                    learned.append(cur)
                cur = []
        elif t == 3:
            conflict = True
        else:
            status = v
    if tgt:
        emit(status != 0)
    return dict(status=status, samples=samples, learned=learned, decisions=decisions)


def make_instance(n: int, clauses: List[List[int]], k: int = 4, d: int = 16, conflicts: int = 2000,
                  seed: int = 0, max_width: int = 8, max_samples: Optional[int] = 64,
                  decay: float = 0.95) -> dict:
    """Teacher data of one formula: 2^k cube runs, each cut into blocks. max_samples keeps
    that many evenly spaced blocks per run (in order)."""
    cube = cube_vars(n, clauses, k)
    fd, cnf = tempfile.mkstemp(suffix=".cnf")
    os.close(fd)
    runs = []
    try:
        write_dimacs(cnf, n, clauses)
        for b in range(1 << k):
            assume = [-(l >> 1) - 1 if l & 1 else (l >> 1) + 1 for l in cube_literals(cube, b)]
            run = blocks(trace(cnf, assume, conflicts, seed), n, k, d, max_width, decay)
            s = run["samples"]
            if max_samples and len(s) > max_samples:
                keep = np.linspace(0, len(s) - 1, max_samples).round().astype(int).tolist()
                run["samples"] = [s[i] for i in keep]
            runs.append(run)
    finally:
        os.remove(cnf)
    return dict(n=n, clauses=clauses, cube=cube, d=d, decay=decay, runs=runs)
