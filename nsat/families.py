"""Synthetic instance families (DIMACS clauses)."""
from __future__ import annotations

from typing import List, Sequence, Tuple


def strip_graph(w: int, L: int, c: float, rng) -> List[Tuple[int, int]]:
    """Vertices on a w x L grid; pairs in the same or in adjacent columns are edges with the
    probability that gives average degree c."""
    pairs = [((x, y), (x2, y2)) for x in range(L) for y in range(w)
             for x2 in (x, x + 1) if x2 < L for y2 in range(w) if (x2, y2) > (x, y)]
    prob = c * w * L / 2 / len(pairs)
    return [(a[0] * w + a[1], b[0] * w + b[1]) for a, b in pairs if rng.random() < prob]


def er_graph(nv: int, c: float, rng) -> List[Tuple[int, int]]:
    edges = set()
    while len(edges) < int(c * nv / 2):
        a, b = rng.sample(range(nv), 2)
        edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def colouring_cnf(nv: int, edges, order: Sequence[int]) -> List[List[int]]:
    """3-colouring; variable 3 * order[v] + k + 1: vertex v has colour k."""
    var = lambda v, k: 3 * order[v] + k + 1
    cl = []
    for v in range(nv):
        cl.append([var(v, k) for k in range(3)])
        cl += [[-var(v, a), -var(v, b)] for a in range(3) for b in range(a + 1, 3)]
    for a, b in edges:
        cl += [[-var(a, k), -var(b, k)] for k in range(3)]
    return cl
