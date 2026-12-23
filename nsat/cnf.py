"""DIMACS I/O, random instances and conversion to the internal literal encoding."""
from __future__ import annotations

import random
from typing import List, Optional, Tuple


def parse_dimacs(path: str) -> Tuple[int, List[List[int]]]:
    n, clauses, cur = 0, [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "c%":
                continue
            if line[0] == "p":
                n = int(line.split()[2])
                continue
            for tok in line.split():
                x = int(tok)
                if x == 0:
                    clauses.append(cur)
                    cur = []
                else:
                    cur.append(x)
                    n = max(n, abs(x))
    if cur:
        clauses.append(cur)
    return n, clauses


def write_dimacs(path: str, n: int, clauses: List[List[int]]) -> None:
    with open(path, "w") as f:
        f.write(f"p cnf {n} {len(clauses)}\n")
        for c in clauses:
            f.write(" ".join(map(str, c)) + " 0\n")


def random_ksat(n: int, m: int, k: int = 3, seed: Optional[int] = None) -> List[List[int]]:
    rng = random.Random(seed)
    return [[v * rng.choice((1, -1)) for v in rng.sample(range(1, n + 1), k)] for _ in range(m)]


def to_internal(clauses: List[List[int]]) -> Optional[List[List[int]]]:
    """DIMACS ints -> internal literals; drops tautologies and duplicate literals.
    Returns None if the formula contains an empty clause."""
    out = []
    for c in clauses:
        lits = sorted({2 * (abs(x) - 1) + (x < 0) for x in c})
        if not lits:
            return None
        if any((l ^ 1) in lits for l in lits):
            continue
        out.append(lits)
    return out


def lit_to_dimacs(l: int) -> int:
    return -((l >> 1) + 1) if l & 1 else (l >> 1) + 1
