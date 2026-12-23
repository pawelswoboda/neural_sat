"""Conflicts to solve: the batched engine against CaDiCaL (CDCL only) on the same instances.

Families: strip = 3-colouring of a w x 20 strip graph (size = w), 3sat = random 3-SAT at
ratio 4.26 (size = n). Engine configurations are B:d (trails : decisions per block) with the
heuristic policy, or with a trained decoder (--ckpt). `conflicts` of the engine is the sum over
all trails, `rounds` the number of driver rounds (the parallel depth).

python scripts/compare_cadical.py --family strip --size 8 16 24 --seeds 6
"""
import argparse
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from nsat.cnf import random_ksat, write_dimacs  # noqa: E402
from nsat.decide import CubePolicy, HeuristicPolicy  # noqa: E402
from nsat.families import colouring_cnf, strip_graph  # noqa: E402
from nsat.solver import solve  # noqa: E402
from nsat.teacher import cube_vars  # noqa: E402

CADICAL = os.environ.get("NSAT_CADICAL") or os.path.join(os.path.dirname(__file__), "..", "third_party", "cadical",
                                                         "build", "cadical")

p = argparse.ArgumentParser()
p.add_argument("--family", choices=["strip", "3sat"], default="strip")
p.add_argument("--size", type=int, nargs="+", default=[8, 16, 24])
p.add_argument("--c", type=float, default=4.4, help="average degree (strip)")
p.add_argument("--seeds", type=int, default=6)
p.add_argument("--config", nargs="+", default=["1:1", "16:1", "16:16"], help="B:d")
p.add_argument("--tau", type=float, default=0.3)
p.add_argument("--ckpt", default=None, help="decoder checkpoint (scripts/train_imitation.py)")
p.add_argument("--greedy", action="store_true", help="decoder takes the argmax instead of sampling")
p.add_argument("--cube", action="store_true", help="keep trail b in cube b (as the teacher's trails)")
p.add_argument("--device", default="cpu", help="cuda: the instances are solved one after another")
p.add_argument("--time_limit", type=float, default=120)
p.add_argument("--workers", type=int, default=12)
args = p.parse_args()


def instance(size, seed):
    rng = random.Random(1000 * size + seed)
    if args.family == "3sat":
        return size, random_ksat(size, int(4.26 * size), 3, seed=rng.random())
    nv = size * 20
    order = list(range(nv))
    rng.shuffle(order)
    return 3 * nv, colouring_cnf(nv, strip_graph(size, 20, args.c, rng), order)


def cadical(n, cl):
    fd, cnf = tempfile.mkstemp(suffix=".cnf")
    os.close(fd)
    try:
        write_dimacs(cnf, n, cl)
        out = subprocess.run([CADICAL, "-n", "--inprocessing=0", "--lucky=0", "--walk=0", cnf],
                             capture_output=True, text=True).stdout
    finally:
        os.remove(cnf)
    return re.search(r"^s (\w+)", out, re.M).group(1)[:5], int(re.search(r"^c conflicts:\s+(\d+)", out, re.M).group(1))


class Greedy:
    def __init__(self, policy):
        self.policy, self.on_learned = policy, policy.on_learned

    def decide(self, eng, trails, d):
        return self.policy.decide(eng, trails, d, greedy=True)


def factory(n, cl):
    def make(eng):
        if args.ckpt:
            from nsat.imitate import load_policy
            policy = load_policy(args.ckpt, eng).eval()
            policy = Greedy(policy) if args.greedy else policy
        else:
            policy = HeuristicPolicy(eng, tau=args.tau)
        if args.cube and eng.B > 1:
            policy = CubePolicy(policy, cube_vars(n, cl, eng.B.bit_length() - 1))
        return policy
    return make


def job(task):
    size, seed = task
    torch.set_num_threads(1)
    n, cl = instance(size, seed)
    res = {"cadical": cadical(n, cl) + (0,)}
    for cfg in args.config:
        B, d = map(int, cfg.split(":"))
        r = solve(n, cl, B=B, d=d, policy_factory=factory(n, cl), device=args.device, time_limit=args.time_limit)
        res[cfg] = (r.status, r.stats["conflicts"], r.rounds)
    return task, res


if __name__ == "__main__":
    tasks = [(s, k) for s in args.size for k in range(args.seeds)]
    if args.device == "cpu":
        with Pool(args.workers) as pool:
            results = pool.map(job, tasks, chunksize=1)
    else:
        results = []
        for t in tasks:
            results.append(job(t))
            print(t, results[-1][1], flush=True)
    names = ["cadical"] + args.config
    print(f"{'size':>5} | per configuration: solved, median conflicts, median rounds (solved runs)")
    print(" " * 6 + "| " + " ".join(f"{n:>20}" for n in names))
    for s in args.size:
        rows = [r for t, r in results if t[0] == s]
        cells = []
        for n in names:
            ok = [r[n] for r in rows if r[n][0] != "UNKNOWN"]
            cells.append((f"{len(ok)}/{len(rows)} {statistics.median(v[1] for v in ok):.0f} "
                          f"{statistics.median(v[2] for v in ok):.0f}" if ok else f"0/{len(rows)} - -").rjust(20))
        print(f"{s:>5} | " + " ".join(cells), flush=True)
