"""Throughput / behaviour benchmark of the batched engine on random 3-SAT.

python scripts/bench.py --n 200 --B 256 --d 1 8 64 --device cpu
python scripts/bench.py --n 1000 --B 64 256 --d 1 16 --device cuda --backend torch cuda

prop_s / an_s / bj_s / add_s / dec_s: seconds inside propagate, analyze, backjump, add_clauses and the
policy (synchronised); memGB: peak GPU memory of the run. prop_s and an_s are the parts the CUDA
backend replaces; the rest of `sec` is decisions, backjumps, clause sharing and the driver.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from nsat.cnf import parse_dimacs, random_ksat  # noqa: E402
from nsat.decide import CausalDecoderPolicy, HeuristicPolicy  # noqa: E402
from nsat.engine import BatchedCDCL  # noqa: E402
from nsat.solver import solve  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--cnf", default=None)
p.add_argument("--n", type=int, default=200)
p.add_argument("--ratio", type=float, default=4.26)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--B", type=int, nargs="+", default=[64])
p.add_argument("--d", type=int, nargs="+", default=[1, 8, 64])
p.add_argument("--policy", choices=["heuristic", "decoder"], default="heuristic")
p.add_argument("--ckpt", default=None, help="trained decoder (scripts/train_imitation.py), greedy")
p.add_argument("--device", default="cpu")
p.add_argument("--backend", nargs="+", default=["torch"], choices=["torch", "cuda"])
p.add_argument("--cuda_mode", type=int, default=0, help="0: persistent kernel, k>0: host loop, sync every k waves")
p.add_argument("--time_limit", type=float, default=120)
p.add_argument("--max_rounds", type=int, default=100000)
args = p.parse_args()

if args.cnf:
    insts = [parse_dimacs(args.cnf)]
else:
    insts = [(args.n, random_ksat(args.n, int(args.ratio * args.n), 3, seed=s)) for s in range(args.seeds)]

# time spent in the two engine hot spots
timers = dict(prop=0.0, an=0.0, dec=0.0, bj=0.0, add=0.0)
sync = torch.cuda.synchronize if args.device.startswith("cuda") else (lambda: None)


def timed(fn, key):
    def wrap(*a, **k):
        sync()
        t = time.time()
        r = fn(*a, **k)
        sync()
        timers[key] += time.time() - t
        return r
    return wrap


BatchedCDCL.propagate = timed(BatchedCDCL.propagate, "prop")
BatchedCDCL.analyze = timed(BatchedCDCL.analyze, "an")
BatchedCDCL.backjump = timed(BatchedCDCL.backjump, "bj")
BatchedCDCL.add_clauses = timed(BatchedCDCL.add_clauses, "add")
HeuristicPolicy.decide = timed(HeuristicPolicy.decide, "dec")
CausalDecoderPolicy.decide = timed(CausalDecoderPolicy.decide, "dec")
os.environ["NSAT_CUDA_MODE"] = str(args.cuda_mode)

def fac(e):
    if args.ckpt:
        from nsat.imitate import load_policy
        pol = load_policy(args.ckpt, e).eval()
        pol.decide = lambda eng, trails, d, _f=pol.decide: _f(eng, trails, d, greedy=True)
        return pol
    return HeuristicPolicy(e) if args.policy == "heuristic" else CausalDecoderPolicy(e)


print(f"{'inst':>4} {'n':>6} {'backend':>7} {'B':>5} {'d':>3} {'status':>7} {'rounds':>6} {'sec':>7} "
      f"{'prop_s':>7} {'an_s':>6} {'dec_s':>6} {'bj_s':>6} {'add_s':>6} {'memGB':>6} {'conflicts':>9} {'learned':>7} {'props/s':>10} {'confl/s':>8} {'res/s':>8}")
for k, (n, cl) in enumerate(insts):
    for B in args.B:
        for d in args.d:
            for be in args.backend:
                os.environ["NSAT_BACKEND"] = be
                timers.update(prop=0.0, an=0.0, dec=0.0, bj=0.0, add=0.0)
                if args.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                try:
                    r = solve(n, cl, B=B, d=d, policy_factory=fac, device=args.device,
                              time_limit=args.time_limit, max_rounds=args.max_rounds)
                except torch.OutOfMemoryError:
                    print(f"{k:>4} {n:>6} {be:>7} {B:>5} {d:>3}     OOM", flush=True)
                    torch.cuda.empty_cache()
                    continue
                s = r.stats
                sec = max(r.seconds, 1e-9)
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if args.device.startswith("cuda") else 0.0
                print(f"{k:>4} {n:>6} {be:>7} {B:>5} {d:>3} {r.status:>7} {r.rounds:>6} {sec:>7.2f} "
                      f"{timers['prop']:>7.2f} {timers['an']:>6.2f} {timers['dec']:>6.2f} {timers['bj']:>6.2f} {timers['add']:>6.2f} {mem:>6.2f} {s['conflicts']:>9} {s['learned']:>7} "
                      f"{s['props'] / sec:>10.0f} {s['conflicts'] / sec:>8.0f} {s['resolutions'] / sec:>8.0f}",
                      flush=True)
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
