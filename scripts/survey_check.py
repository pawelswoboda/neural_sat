"""Survey message passing (nsat/survey.py): cost per iteration, and whether the biases of the
untrained messages point to a satisfying assignment found by CaDiCaL (random 3-SAT).

python scripts/survey_check.py --n 300 --ratio 4.0 --seeds 8
python scripts/survey_check.py --n 100000 --ratio 4.2 --seeds 1 --device cuda --no_model
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from nsat.clausedb import ClauseDB  # noqa: E402
from nsat.cnf import random_ksat, to_internal, write_dimacs  # noqa: E402
from nsat.survey import SurveyMP  # noqa: E402

CADICAL = os.environ.get("NSAT_CADICAL") or os.path.join(os.path.dirname(__file__), "..", "third_party", "cadical",
                                                         "build", "cadical")
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=300)
p.add_argument("--ratio", type=float, default=4.0)
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--iters", type=int, default=100)
p.add_argument("--channels", type=int, default=4)
p.add_argument("--device", default="cpu")
p.add_argument("--no_model", action="store_true", help="timing only")
args = p.parse_args()


def model(n, cl):
    fd, cnf = tempfile.mkstemp(suffix=".cnf")
    os.close(fd)
    try:
        write_dimacs(cnf, n, cl)
        out = subprocess.run([CADICAL, "-q", "-t", "60", cnf], capture_output=True, text=True).stdout
    finally:
        os.remove(cnf)
    if "s SATISFIABLE" not in out:
        return None
    val = torch.zeros(n, dtype=torch.bool)
    for x in map(int, re.findall(r"-?\d+", " ".join(l[1:] for l in out.splitlines() if l.startswith("v")))):
        if x:
            val[abs(x) - 1] = x > 0
    return val


sync = torch.cuda.synchronize if args.device.startswith("cuda") else (lambda: None)
mp = SurveyMP(args.channels).to(args.device)
rho = torch.sigmoid(mp.rho).tolist()
print("rho per channel:", " ".join(f"{r:.2f}" for r in rho))
for seed in range(args.seeds):
    cl = random_ksat(args.n, int(args.ratio * args.n), 3, seed=seed)
    db = ClauseDB(args.n, to_internal(cl), args.device)
    with torch.no_grad():
        mp(db, iters=2)
        sync()
        t = time.time()
        bias, eta, delta = mp(db, iters=args.iters)
        sync()
        dt = (time.time() - t) / args.iters
    msg = f"seed {seed}: {db.nnz} edges, {1e3 * dt:.2f} ms per iteration, last change {float(delta):.1e}"
    val = None if args.no_model else model(args.n, cl)
    if val is not None:
        k = args.channels
        pos = bias[0::2].cpu()                       # positive literals: [n, 3k]
        for j in range(k):
            margin = pos[:, j] - pos[:, k + j]       # forced true minus forced false
            order = margin.abs().argsort(descending=True)
            agree = (margin > 0) == val
            top = order[: max(1, args.n // 5)]
            msg += f" | ch{j}: top 20% agree {float(agree[top].float().mean()):.2f}, all {float(agree.float().mean()):.2f}"
    elif not args.no_model:
        msg += " | no model found"
    print(msg, flush=True)
