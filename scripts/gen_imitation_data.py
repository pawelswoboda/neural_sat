"""Teacher data for imitation: CaDiCaL runs under 2^k cubes, cut into decision blocks.

python scripts/gen_imitation_data.py --out data/imit --num 200 --n 100 200
python scripts/gen_imitation_data.py --out data/imit_strip --family strip --w 16 64
python scripts/gen_imitation_data.py --out data/imit_struct --cnf path/to/*.cnf

--family: 3sat = random 3-SAT, strip = 3-colouring of a w x 20 strip graph (nsat.families)
with average degree in --c, mix = both in turn.

One file per formula (see nsat.teacher.make_instance). Formulas with fewer than --min_blocks
blocks in total are skipped: the teacher solves them almost without deciding.
"""
import argparse
import os
import random
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from nsat.cnf import parse_dimacs, random_ksat  # noqa: E402
from nsat.families import colouring_cnf, strip_graph  # noqa: E402
from nsat.teacher import ensure_tracer, make_instance  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--cnf", nargs="*", default=None, help="DIMACS files instead of random 3-SAT")
p.add_argument("--num", type=int, default=100)
p.add_argument("--n", type=int, nargs=2, default=[100, 200], help="range of the number of variables")
p.add_argument("--ratio", type=float, default=4.26)
p.add_argument("--family", choices=["3sat", "strip", "mix"], default="3sat")
p.add_argument("--w", type=int, nargs=2, default=[16, 48], help="range of the strip width")
p.add_argument("--c", type=float, nargs=2, default=[4.2, 4.8], help="range of the average degree")
p.add_argument("--k", type=int, default=4, help="cube variables, 2^k trails")
p.add_argument("--d", type=int, default=16, help="block length")
p.add_argument("--conflicts", type=int, default=2000, help="conflict limit per cube")
p.add_argument("--max_width", type=int, default=10 ** 9,
               help="longest learned clause that is stored (train_imitation.py --max_width limits the replay)")
p.add_argument("--max_samples", type=int, default=64, help="blocks kept per cube run")
p.add_argument("--min_blocks", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=8)
args = p.parse_args()


def job(i):
    if args.cnf:
        name = os.path.splitext(os.path.basename(args.cnf[i]))[0]
        n, clauses = parse_dimacs(args.cnf[i])
    elif args.family == "strip" or (args.family == "mix" and i % 2):
        seed = args.seed + i
        rng = random.Random(seed)
        w, c = rng.randint(*args.w), rng.uniform(*args.c)
        order = list(range(20 * w))
        rng.shuffle(order)
        n, name = 60 * w, f"strip_w{w}_s{seed}"
        clauses = colouring_cnf(20 * w, strip_graph(w, 20, c, rng), order)
    else:
        seed = args.seed + i
        n = random.Random(seed).randint(*args.n)
        name = f"r3_n{n}_s{seed}"
        clauses = random_ksat(n, int(args.ratio * n), 3, seed=seed)
    inst = make_instance(n, clauses, args.k, args.d, args.conflicts, args.seed, args.max_width,
                         args.max_samples)
    blocks = sum(len(r["samples"]) for r in inst["runs"])
    if blocks >= args.min_blocks:
        torch.save(inst, os.path.join(args.out, name + ".pt"))
    status = "".join({10: "S", 20: "U"}.get(r["status"], "?") for r in inst["runs"])
    return name, n, blocks, status


if __name__ == "__main__":
    ensure_tracer()
    os.makedirs(args.out, exist_ok=True)
    total = len(args.cnf) if args.cnf else args.num
    kept = 0
    with Pool(args.workers) as pool:
        for name, n, blocks, status in pool.imap_unordered(job, range(total)):
            kept += blocks >= args.min_blocks
            print(f"{name:>24} n={n:<6} blocks={blocks:<6} cubes={status}", flush=True)
    print(f"kept {kept} of {total} formulas in {args.out}")
