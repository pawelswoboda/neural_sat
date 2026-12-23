"""How much does the decision order matter for 3-colouring of narrow random graphs?

Graph: vertices on a w x L grid, each pair in the same or in adjacent columns is an edge with
the probability that gives average degree c (pathwidth < 2w). Other graphs with the same
number of vertices and average degree: geo = random geometric graph on a w x L strip (vertices
numbered by their position along the strip), er = Erdos-Renyi (no locality, the control).
CaDiCaL is run as
  full     default configuration (with inprocessing), random variable numbering
  plain    CDCL only, random variable numbering
  plain+   CDCL only, variables numbered along the strip (only the initial order differs)
  sweep    CDCL only, no bumping: decisions follow the strip from one end to the other
  static   CDCL only, no bumping, random variable numbering (a fixed bad order)

python scripts/measure_coloring.py --w 3 4 6 8 --L 60 --c 4.2 4.6 5.0 --seeds 12
"""
import argparse
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nsat.cnf import write_dimacs  # noqa: E402

CADICAL = os.path.join(os.path.dirname(__file__), "..", "third_party", "cadical", "build", "cadical")
PLAIN = ["--inprocessing=0", "--lucky=0", "--walk=0"]
STATIC = PLAIN + ["--bump=0", "--stabilize=0"]
CONFIGS = [("full", [], False), ("plain", PLAIN, False), ("plain+", PLAIN, True),
           ("sweep", STATIC, True), ("static", STATIC, False)]

p = argparse.ArgumentParser()
p.add_argument("--w", type=int, nargs="+", default=[3, 4, 6, 8])
p.add_argument("--L", type=int, nargs="+", default=[60])
p.add_argument("--c", type=float, nargs="+", default=[4.2, 4.6, 5.0])
p.add_argument("--seeds", type=int, default=12)
p.add_argument("--graph", choices=["strip", "geo", "er"], default="strip")
p.add_argument("--limit", type=int, default=2000000, help="conflict limit")
p.add_argument("--workers", type=int, default=12)
args = p.parse_args()


def strip_graph(w, L, c, rng):
    pairs = [((x, y), (x2, y2)) for x in range(L) for y in range(w)
             for x2 in (x, x + 1) if x2 < L for y2 in range(w) if (x2, y2) > (x, y)]
    prob = c * w * L / 2 / len(pairs)
    return [(a[0] * w + a[1], b[0] * w + b[1]) for a, b in pairs if rng.random() < prob]


def geo_graph(w, L, c, rng):
    pts = sorted((rng.uniform(0, L), rng.uniform(0, w)) for _ in range(w * L))
    r2 = c / math.pi
    return [(i, j) for i in range(len(pts)) for j in range(i + 1, len(pts))
            if (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2 < r2]


def er_graph(nv, c, rng):
    edges = set()
    while len(edges) < int(c * nv / 2):
        a, b = rng.sample(range(nv), 2)
        edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def colouring_cnf(nv, edges, order):
    """Variable 3 * order[v] + k + 1: vertex v has colour k."""
    var = lambda v, k: 3 * order[v] + k + 1
    cl = []
    for v in range(nv):
        cl.append([var(v, k) for k in range(3)])
        cl += [[-var(v, a), -var(v, b)] for a in range(3) for b in range(a + 1, 3)]
    for a, b in edges:
        cl += [[-var(a, k), -var(b, k)] for k in range(3)]
    return cl


def run(cnf, opts):
    out = subprocess.run([CADICAL, "-n", "-c", str(args.limit)] + opts + [cnf],
                         capture_output=True, text=True).stdout
    status = re.search(r"^s (\w+)", out, re.M)
    conf = re.search(r"^c conflicts:\s+(\d+)", out, re.M)
    return (status.group(1) if status else "UNKNOWN"), int(conf.group(1)) if conf else 0


def job(task):
    w, L, c, seed = task
    rng = random.Random(hash((w, L, round(c * 100), seed)) & 0xFFFFFFF)
    nv = w * L
    edges = {"strip": lambda: strip_graph(w, L, c, rng), "geo": lambda: geo_graph(w, L, c, rng),
             "er": lambda: er_graph(nv, c, rng)}[args.graph]()
    ident = list(range(nv))
    shuffled = ident[:]
    rng.shuffle(shuffled)
    res = {}
    fd, cnf = tempfile.mkstemp(suffix=".cnf")
    os.close(fd)
    try:
        for name, opts, along in CONFIGS:
            write_dimacs(cnf, 3 * nv, colouring_cnf(nv, edges, ident if along else shuffled))
            res[name] = run(cnf, opts)
    finally:
        os.remove(cnf)
    return task, res


if __name__ == "__main__":
    tasks = [(w, L, c, s) for w in args.w for L in args.L for c in args.c for s in range(args.seeds)]
    with Pool(args.workers) as pool:
        results = pool.map(job, tasks, chunksize=1)
    names = [n for n, _, _ in CONFIGS]
    print(f"{'w':>3} {'L':>4} {'c':>4} {'unsat':>6} | median conflicts on the UNSAT instances "
          f"('>' = limit hit in most runs)")
    print(" " * 21 + "| " + " ".join(f"{n:>9}" for n in names))
    for w in args.w:
        for L in args.L:
            for c in args.c:
                rows = [r for t, r in results if t[:3] == (w, L, c)]
                unsat = [r for r in rows if any(v[0] == "UNSATISFIABLE" for v in r.values())]
                cells = []
                for n in names:
                    vals = [r[n][1] if r[n][0] != "UNKNOWN" else args.limit for r in unsat]
                    med = statistics.median(vals) if vals else float("nan")
                    cells.append(f"{'>' if vals and med >= args.limit else ''}{med:.0f}".rjust(9))
                print(f"{w:>3} {L:>4} {c:>4} {len(unsat):>3}/{len(rows):<2} | " + " ".join(cells), flush=True)
