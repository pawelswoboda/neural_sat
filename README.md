# neural_sat

Batched CDCL over many trails at once, built for neural decision and cut policies and for a
later CUDA port. The engine has two backends: a vectorised PyTorch reference (CPU/MPS/CUDA) whose every
step is one of the GPU kernel patterns (ragged expansion, atomic counters, scatter-min/max,
sorted search), and fused CUDA kernels (`backend="cuda"`) that reproduce it exactly; the
reference is the test oracle.

## Pieces

| file | what |
|---|---|
| `nsat/clausedb.py` | shared clause DB on device: capacity buffers, incremental occurrence lists with slack, sort+hash dedup |
| `nsat/engine.py` | `BatchedCDCL`: B trails, block decisions with virtual levels, wave propagation, backjump, batched conflict analysis; `backend="torch"\|"cuda"` (default `$NSAT_BACKEND`) |
| `nsat/cuda/` | JIT-built kernels: propagation (all waves in one cooperative kernel), conflict analysis (first UIP for all conflicts, minimisation, clause output), backjump, deduplicating clause append with a hash table, counters of new clauses; a backward-BFS kernel serves analysis with hooks |
| `nsat/gnn.py` | `FormulaGNN` (NeuroSAT-style, run once for all trails on original + learned clauses, warm-started) and `trail_literal_features` (exact per-trail features: value, JW on the remaining formula, open binaries, phase, level, fraction of trails where the literal is true) |
| `nsat/decide.py` | `HeuristicPolicy` (per-trail VSIDS + phases, Gumbel-top-d) and `CausalDecoderPolicy` (coordinated autoregressive block decoder: shared weights, a latent code per trail, cross-trail pick counts at every step, all trails in parallel; a transformer decoder over the literals picked so far with cross-attention to the trail's candidate literals, or the earlier GRU with `decoder="gru"`) |
| `nsat/teacher.py`, `tools/cadical_trace.cpp` | imitation teacher: CaDiCaL (rel-1.9.5, built by `tools/build_cadical_trace.sh`) run under 2^k cubes as assumptions; its decisions, backtracks and learned clauses are traced and cut into decision blocks |
| `nsat/imitate.py` | `Replay` puts the teacher's states on the engine's trails (one trail per cube), teacher-forced loss of the decoder, block-overlap metric |
| `nsat/hindsight.py` | training without a teacher: states of the solver's own runs are relabelled with the block that leads straight to the clauses the trail learned afterwards |
| `nsat/solver.py` | round loop: propagate → analyse → backjump + share clauses → decide |
| `tests/` | brute force, RUP check of every learned clause, sequential 1UIP oracle; `test_cuda_backend.py` runs torch and CUDA engines side by side and asserts identical state |
| `scripts/bench.py` | throughput on random 3-SAT (`--backend torch cuda`) |
| `scripts/compare_cadical.py` | conflicts to solve, engine (heuristic or `--ckpt` decoder) against CaDiCaL; `scripts/measure_coloring.py`: CaDiCaL configurations on 3-colouring (`nsat/families.py`) |
| `scripts/gen_imitation_data.py`, `scripts/train_imitation.py` | teacher data and imitation training of the decoder |
| `scripts/train_hindsight.py` | hindsight training of the decoder (solve, relabel, train, check on held-out formulas); `scripts/eval_ckpts.sh` compares checkpoints with the heuristic and CaDiCaL |
| `examples/minimal.py` | minimal end-to-end run (no clause deletion, no restarts) |

## Key ideas

**Block decisions with virtual levels.** A trail places up to d decisions in one wave;
decision i gets level `dl+1+i`. An implied literal gets `level = max(level of antecedents)`
(the highest bit of the OR of decision dependency masks), so d is not limited to 64. Sorting
by `(level, wave)` is a topological order, decision L is a UIP of level L, and 1UIP analysis
and backjumping apply unchanged. Differences from sequential CDCL: a literal may get a reason
that depends on a higher decision, and lower-level conflicts can be missed. Clauses stay valid,
the conflict with the lowest level is analysed, and repropagation after a backjump repairs the
missed implications.

**Propagation.** Per-trail false-literal counters `fcnt[B, m]`. Each wave expands the
occurrence lists of newly falsified literals of all trails into one flat list, adds to the
counters, and turns count `w-1` into an implication and count `w` into a conflict. If several
clauses imply the same variable, the smallest clause id wins (scatter-min). A trail stops at its
first conflicting wave; the clause with the lowest level is kept and the others are rechecked
after the backjump.

**CUDA kernels.** A propagation wave is six grid-wide phases: scan of the occurrence counts
of the frontier, load-balanced expansion with `atomicAdd` on the counters, classification by
the final counts (conflict → `atomicMin` on `(level, clause)` per trail; unit → claim
`(trail, var)` with `atomicMin` on `(clause, item)`), then winners assign and losers / stopped
trails go to the pending list, then per-trail bookkeeping. Items are re-derived in each phase
rather than stored, so memory does not scale with the expansion. All waves of a `propagate`
run in one cooperative kernel (`grid.sync()` between phases; `cuda_mode=k` runs them as
separate launches instead). The whole level-L closure of analysis is one kernel too; the host
restores the reference node order with one sort. Only the order of the pending list differs
from the reference (same multiset).

**Conflict analysis, batched over all trails.** (1) A backward BFS over the conflict level
collects the edges u→(successor wave). (2) **All UIPs come from one scan**: a node is open at
wave p if `start ≤ p < last successor`, and v is a UIP iff exactly one node is open at its wave
(two `searchsorted` calls). (3) The cut is the chosen UIP (`uip_fn`, 1UIP by default) plus the
lower-level antecedents, optionally expanded further by a neural `expand_fn`; the clause stays
asserting. (4) MiniSat local minimisation. All of it runs on flat `(trail, var)` lists.

**Imitation.** The teacher is CaDiCaL, and its trails differ because every trail gets its own
cube: the 2^k sign patterns of the k variables with the highest Jeroslow-Wang score, passed as
assumptions (so learned clauses stay valid for the formula and are shared). A teacher run is
cut into the blocks the student has to produce: from the decision stack, the next decisions
up to the first conflict (then the block ends with the stop action) or up to d. Round r of
training places block r of all cube runs on the B trails, so the decoder's coordination input
comes from the teacher's joint block. The tracer also writes the teacher's decision state
after every backtrack: the position of every variable in its decision order (VMTF queue, or
scores in stable mode) and the phase it would get. In training these take the place of the
solver's own activity order and saved phases, which the decoder sees as inputs (rank among the
trail's free variables, saved phase). `CubePolicy` keeps trail b in cube b
at solving time. The tracer reads the decision literal from CaDiCaL's control stack, because
IPASIR-UP never reports a decision whose propagation runs straight into a conflict.

**Hindsight.** An episode is a bounded run of the solver with the current decoder (sometimes
the heuristic). Stored trail states get as target the free variables of the next clauses the
trail learned, nearest and shortest first, with the value they had in those conflicts (or the
model's value if the episode found one), and the decoder is teacher-forced on these blocks.
The clause DB only grows, so a stored state needs no replay. Scoring the block as a sequence
worked better than scoring it as a set.

## Run

```
python3 -m venv .venv && .venv/bin/pip install torch numpy pytest
.venv/bin/python -m pytest -q
.venv/bin/python scripts/bench.py --n 150 --B 64 --d 1 8 64
# imitation (builds the CaDiCaL tracer on first use; needs git, make, g++)
python scripts/gen_imitation_data.py --out data/imit --num 200 --n 100 200
python scripts/train_imitation.py --data data/imit --out runs/imit.pt
# hindsight training on the solver's own runs (no teacher data)
python scripts/train_hindsight.py --out runs/hind.pt --ordered --hours 2 --device cuda
# on a GPU node (nvcc on PATH; the extension is JIT-built on first use)
NSAT_BACKEND=cuda python -m pytest -q tests/test_engine.py
python -m pytest -q tests/test_cuda_backend.py
python scripts/bench.py --n 1000 --B 256 --d 16 --device cuda --backend torch cuda
```

## Next

- Throughput is now bound by the occurrence lists (propagation and backjump kernels: work per
  assignment = clauses of the literal, which grow with every learned clause) and, on large
  formulas, by the dense per-trail scans of the decision policy. Clause deletion comes first.
- `nsat/survey.py`: survey / belief propagation with a few learned scalars as a light formula
  network (3.5 ms per iteration at 100k variables against 124 ms for one GNN forward); the
  per-trail conditioning pass and the readout are still to be written.
- Clause deletion, restarts.
- Imitation: train on GPU, then DAgger on the student's own states.
- UIP and cut heads (imitation of 1UIP), then RL with per-clause rewards.
