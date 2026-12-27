"""Hindsight training of the block decoder on the solver's own runs (nsat/hindsight.py).

python scripts/train_hindsight.py --out runs/hind.pt --hours 3 --device cuda            # from scratch
python scripts/train_hindsight.py --out runs/hind_ft.pt --init runs/imit_large_mean.pt   # fine-tune

Loop: solve a fresh random 3-SAT formula for a bounded number of rounds with the behaviour
policy (the current decoder, sampled; with probability --p_heur the heuristic), relabel the
stored states in hindsight, take gradient steps on some of them. Every --eval_every episodes
the decoder solves a fixed held-out set (greedy, cubes): solved runs and conflicts are the
measure, the likelihood of the labels is not. Checkpoints have the format of train_imitation.py
(<out> = last, <out>.best = fewest conflicts on the held-out set).
"""
import argparse
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from nsat.cnf import random_ksat  # noqa: E402
from nsat.decide import CausalDecoderPolicy, CubePolicy, HeuristicPolicy  # noqa: E402
from nsat.hindsight import Recorder, hindsight_loss, relabel  # noqa: E402
from nsat.solver import make_engine, solve  # noqa: E402
from nsat.teacher import cube_vars  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", default="runs/hind.pt")
p.add_argument("--init", default=None, help="checkpoint to start from (else random weights)")
p.add_argument("--hours", type=float, default=3.0, help="wall-clock budget")
p.add_argument("--episodes", type=int, default=10 ** 9)
p.add_argument("--n", type=int, nargs=2, default=[100, 250], help="range of the number of variables")
p.add_argument("--B", type=int, default=32)
p.add_argument("--d", type=int, default=16)
p.add_argument("--rounds", type=int, nargs=2, default=[60, 400], help="range of the episode length")
p.add_argument("--snap_every", type=int, default=4)
p.add_argument("--steps", type=int, default=24, help="gradient steps per episode (stored states)")
p.add_argument("--p_heur", type=float, default=0.3, help="episodes run by the heuristic")
p.add_argument("--p_cube", type=float, default=0.5, help="episodes with one cube per trail")
p.add_argument("--window", type=int, default=8)
p.add_argument("--gamma", type=float, default=0.7)
p.add_argument("--ordered", action="store_true", help="score the hindsight block as a sequence, not as a set")
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--dim", type=int, default=128)
p.add_argument("--gnn_layers", type=int, default=4)
p.add_argument("--n_cand", type=int, default=256)
p.add_argument("--decoder", choices=["transformer", "gru"], default="transformer")
p.add_argument("--dec_layers", type=int, default=2)
p.add_argument("--near_k", type=int, default=4,
               help="clause features from clauses with at most this many non-false literals (0: all clauses)")
p.add_argument("--no_clause_feats", action="store_true",
               help="decoder without the residual Jeroslow-Wang and open-binary features")
p.add_argument("--eval_every", type=int, default=60)
p.add_argument("--eval_n", type=int, nargs="+", default=[150])
p.add_argument("--eval_seeds", type=int, default=6)
p.add_argument("--eval_rounds", type=int, default=1500)
p.add_argument("--eval_time", type=float, default=90)
p.add_argument("--device", default="cpu")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

rng = random.Random(args.seed)
torch.manual_seed(args.seed)
dev = args.device


def formula(n, seed):
    return random_ksat(n, int(4.26 * n), 3, seed=seed)


def held_out(size, seed):          # the instances of scripts/compare_cadical.py
    return formula(size, random.Random(1000 * size + seed).random())


class Greedy:
    def __init__(self, policy):
        self.policy, self.on_learned = policy, policy.on_learned

    def decide(self, eng, trails, d):
        return self.policy.decide(eng, trails, d, greedy=True)


model_args = dict(dim=args.dim, gnn_layers=args.gnn_layers, gnn_heads=0, n_cand=args.n_cand,
                  decoder=args.decoder, dec_layers=args.dec_layers, clause_feats=not args.no_clause_feats, near_k=args.near_k)
state = None
if args.init:
    ck = torch.load(args.init, map_location=dev, weights_only=False)
    model_args, state = {"decoder": "gru", **ck["model_args"]}, ck["model"]
policy = CausalDecoderPolicy(make_engine(20, formula(20, 0), args.B, dev), **model_args)
if state is not None:
    policy.load_state_dict(state)
opt = torch.optim.Adam(policy.parameters(), lr=args.lr)


def evaluate(decoder: bool):
    """Held-out formulas with B trails in cubes: solved runs, median conflicts (sum over the
    trails; unsolved runs count with what they used), median rounds."""
    conf, rounds, solved = [], [], 0
    for size in args.eval_n:
        for k in range(args.eval_seeds):
            cl = held_out(size, k)

            def fac(eng):
                pol = Greedy(policy.bind(eng)) if decoder else HeuristicPolicy(eng)
                return CubePolicy(pol, cube_vars(size, cl, eng.B.bit_length() - 1))

            r = solve(size, cl, B=args.B, d=args.d, policy_factory=fac, device=dev,
                      max_rounds=args.eval_rounds, time_limit=args.eval_time)
            solved += r.status != "UNKNOWN"
            conf.append(r.stats["conflicts"])
            rounds.append(r.rounds)
    return solved, statistics.median(conf), statistics.median(rounds)


def save(path, ep, ev):
    torch.save(dict(model=policy.state_dict(), model_args=model_args, args=vars(args), epoch=ep, eval=ev),
               path + ".tmp")
    os.replace(path + ".tmp", path)


def show(tag, ev):
    return f"{tag} solved {ev[0]}/{len(args.eval_n) * args.eval_seeds} conflicts {ev[1]:.0f} rounds {ev[2]:.0f}"


os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
t0 = time.time()
print(show("held-out, heuristic:", evaluate(False)), flush=True)
best = evaluate(True)
print(show("held-out, decoder at start:", best), flush=True)
tot = dict(nll=0.0, acc=0.0, steps=0, snaps=0, conf=0, oom=0, sat=0, heur=0)
ep = 0
while ep < args.episodes and time.time() - t0 < 3600 * args.hours:
    n = rng.randint(*args.n)
    cl = formula(n, 10 ** 6 + args.seed * 10 ** 7 + ep)
    heur, cube = rng.random() < args.p_heur, rng.random() < args.p_cube
    box = {}

    def fac(eng):
        box["eng"] = eng
        policy.bind(eng)
        inner = policy.prior if heur else policy
        if cube:
            inner = CubePolicy(inner, cube_vars(n, cl, eng.B.bit_length() - 1))
        box["rec"] = Recorder(inner, policy.prior, args.snap_every, rng.randrange(args.snap_every))
        return box["rec"]

    r = solve(n, cl, B=args.B, d=args.d, policy_factory=fac, device=dev,
              max_rounds=rng.randint(*args.rounds), time_limit=120)
    ep += 1
    if "eng" not in box:
        continue
    eng, rec = box["eng"], box["rec"]
    data = relabel(rec, eng, args.d, args.window, args.gamma, r.model if r.status == "SAT" else None)
    tot["snaps"] += len(data)
    tot["conf"] += r.stats["conflicts"]
    tot["sat"] += r.status == "SAT"
    tot["heur"] += heur
    for s, trails, target, stop in rng.sample(data, min(args.steps, len(data))):
        try:
            loss, acc = hindsight_loss(policy, eng, s, trails, target, stop, not args.ordered)
            opt.zero_grad()
            loss.backward()
        except torch.OutOfMemoryError:
            opt.zero_grad()
            torch.cuda.empty_cache()
            tot["oom"] += 1
            continue
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        tot["nll"] += float(loss.detach())
        tot["acc"] += acc
        tot["steps"] += 1
    del eng, rec, data, box
    if ep % 10 == 0:
        st = max(tot["steps"], 1)
        print(f"episode {ep:>5}  nll {tot['nll'] / st:.3f} acc {tot['acc'] / st:.3f}  steps {tot['steps']} "
              f"states {tot['snaps']} conflicts {tot['conf']} sat {tot['sat']} heuristic {tot['heur']} "
              f"oom {tot['oom']}  ({time.time() - t0:.0f}s)", flush=True)
        tot = dict.fromkeys(tot, 0)
        tot["nll"] = tot["acc"] = 0.0
    if ep % args.eval_every == 0:
        ev = evaluate(True)
        msg = show(f"episode {ep:>5}  held-out, decoder:", ev)
        if (-ev[0], ev[1]) < (-best[0], best[1]):
            best = ev
            save(args.out + ".best", ep, ev)
            msg += "  (best)"
        print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)
        save(args.out, ep, ev)
ev = evaluate(True)
print(show(f"episode {ep:>5}  held-out, decoder:", ev), flush=True)
if (-ev[0], ev[1]) < (-best[0], best[1]):
    save(args.out + ".best", ep, ev)
save(args.out, ep, ev)
print(f"saved {args.out}")
