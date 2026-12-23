"""Imitation training of the block decoder on cube-teacher data.

python scripts/gen_imitation_data.py --out data/imit --num 200
python scripts/train_imitation.py --data data/imit --out runs/imit.pt

Per epoch and formula, --rounds teacher rounds are replayed (a round = one block of every
cube trail). Reported: negative log-likelihood per action (decision or stop), the fraction of
teacher decisions that are the decoder's argmax, and the mean
pairwise overlap of the blocks of a round for the teacher and for blocks sampled from the
student in the same states (lower = more different trails).
"""
import argparse
import glob
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from nsat.decide import CausalDecoderPolicy  # noqa: E402
from nsat.imitate import Replay, block_overlap, imitation_loss  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", default="runs/imit.pt")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--rounds", type=int, default=8, help="teacher rounds per formula and epoch")
p.add_argument("--val_rounds", type=int, default=16, help="teacher rounds per validation formula")
p.add_argument("--val_max", type=int, default=100, help="at most this many validation formulas")
p.add_argument("--resume", action="store_true", help="continue from --out if it exists")
p.add_argument("--val_frac", type=float, default=0.1)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--dim", type=int, default=64)
p.add_argument("--gnn_layers", type=int, default=3)
p.add_argument("--gnn_heads", type=int, default=0, help="> 0: GATv2 attention with this many heads")
p.add_argument("--n_cand", type=int, default=256)
p.add_argument("--decoder", choices=["transformer", "gru"], default="transformer")
p.add_argument("--dec_layers", type=int, default=2)
p.add_argument("--max_width", type=int, default=10 ** 9, help="longest teacher clause that is replayed")
p.add_argument("--no_learned", action="store_true", help="replay on the original clauses only")
p.add_argument("--device", default="cpu")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

rng = random.Random(args.seed)
torch.manual_seed(args.seed)
files = sorted(glob.glob(os.path.join(args.data, "*.pt")))
assert files, f"no teacher data in {args.data}"
rng.shuffle(files)
n_val = min(args.val_max, max(1, int(args.val_frac * len(files)))) if len(files) > 1 else 0
val, train = files[:n_val], files[n_val:]
model_args = dict(dim=args.dim, gnn_layers=args.gnn_layers, gnn_heads=args.gnn_heads, n_cand=args.n_cand,
                  decoder=args.decoder, dec_layers=args.dec_layers)


def replay(path):
    return Replay(torch.load(path, weights_only=False), args.device, learned=not args.no_learned,
                  max_width=args.max_width)


policy = CausalDecoderPolicy(replay(files[0]).eng, **model_args)
opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, args.lr * 0.05)
first = 0
if args.resume and os.path.exists(args.out):
    ck = torch.load(args.out, map_location=args.device, weights_only=False)
    policy.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    first = ck["epoch"] + 1
    print(f"resumed {args.out} after epoch {ck['epoch']}")


def epoch(paths, train_mode):
    tot = dict(nll=0.0, acc=0.0, teacher=0.0, student=0.0, steps=0, dec=0, oom=0)
    for i, path in enumerate(paths):
        if train_mode and i and i % 200 == 0:
            print(f"  {i}/{len(paths)} formulas  nll {tot['nll'] / max(tot['dec'], 1):.3f} "
                  f"acc {tot['acc'] / max(tot['dec'], 1):.3f}", flush=True)
        rp = replay(path)
        policy.bind(rp.eng)
        k = args.rounds if train_mode else args.val_rounds
        for r in sorted(rng.sample(range(rp.rounds), min(k, rp.rounds))):
            got = rp.load(r, policy.prior)
            if got is None:
                break
            trails, target, stop = got
            if trails.numel() == 0:
                continue
            if train_mode:
                try:
                    loss, acc = imitation_loss(policy, rp.eng, trails, target, stop)
                    opt.zero_grad()
                    loss.backward()
                except torch.OutOfMemoryError:             # clause DB too large for this GPU
                    del got
                    opt.zero_grad()
                    torch.cuda.empty_cache()
                    tot["oom"] += 1
                    break
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
            else:
                with torch.no_grad():
                    loss, acc = imitation_loss(policy, rp.eng, trails, target, stop)
                    sample, _ = policy.decode(rp.eng, trails, rp.d)
                tot["teacher"] += block_overlap(target, rp.eng.n)
                tot["student"] += block_overlap(sample, rp.eng.n)
            w = int((target >= 0).sum())               # weight by the number of decisions
            tot["nll"] += float(loss.detach()) * w
            tot["acc"] += acc * w
            tot["dec"] += w
            tot["steps"] += 1
    s, w = max(tot["steps"], 1), max(tot["dec"], 1)
    return dict(nll=tot["nll"] / w, acc=tot["acc"] / w, teacher=tot["teacher"] / s, student=tot["student"] / s,
                steps=tot["steps"], oom=tot["oom"])


print(f"{len(train)} training and {len(val)} validation formulas")
for ep in range(first, args.epochs):
    t0 = time.time()
    rng.shuffle(train)
    tr = epoch(train, True)
    msg = f"epoch {ep:>3}  train nll {tr['nll']:.3f} acc {tr['acc']:.3f}"
    if val:
        va = epoch(val, False)
        msg += (f"  val nll {va['nll']:.3f} acc {va['acc']:.3f}  "
                f"overlap teacher {va['teacher']:.3f} student {va['student']:.3f}")
    msg += f"  steps {tr['steps']} oom {tr['oom']}"
    if args.device.startswith("cuda"):
        msg += f" mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G"
    print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sched.step()
    torch.save(dict(model=policy.state_dict(), model_args=model_args, args=vars(args), epoch=ep,
                    opt=opt.state_dict(), sched=sched.state_dict()), args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
print(f"saved {args.out}")
