# QuoridorZero

An **AlphaZero-style self-play agent for Quoridor**, built for speed: the game
engine and the entire Monte-Carlo Tree Search run in C++ (via pybind11), and
Python is used *only* for batched neural-network inference and training. Search
is **Gumbel AlphaZero** (Danihelka et al., 2022), which is dramatically more
sample-efficient than vanilla PUCT in Quoridor's large, mostly-wall action
space.

It starts from random weights and, through nothing but self-play, learns to
play Quoridor at a level that is hard for a casual human to beat — while
training in hours on a single consumer GPU (developed on an RTX 4070).

---

## Table of contents

- [What is Quoridor?](#what-is-quoridor)
- [Why it trains fast](#why-it-trains-fast)
- [Architecture at a glance](#architecture-at-a-glance)
- [Board & action representation](#board--action-representation)
- [The neural network](#the-neural-network)
- [Gumbel MCTS (the search)](#gumbel-mcts-the-search)
- [Concurrent batched self-play](#concurrent-batched-self-play)
- [Fast wall legality (the union-find gate)](#fast-wall-legality-the-union-find-gate)
- [Canonicalization & symmetry](#canonicalization--symmetry)
- [The distance bootstrap (the key Quoridor trick)](#the-distance-bootstrap-the-key-quoridor-trick)
- [Replay buffer](#replay-buffer)
- [Draws: repetition & move cap](#draws-repetition--move-cap)
- [The training loop](#the-training-loop)
- [Evaluation](#evaluation)
- [Setup](#setup)
- [Usage](#usage)
- [Configuration reference](#configuration-reference)
- [Project structure](#project-structure)
- [Design notes & lessons learned](#design-notes--lessons-learned)
- [Future work](#future-work)
- [References](#references)

---

## What is Quoridor?

Quoridor is a two-player abstract strategy game on a **9×9 grid**. Each player
has a pawn that starts on the middle of opposite edges; **Player 1 (red) races
from the bottom row to the top, Player 2 (blue) from the top to the bottom.**
On your turn you either **move your pawn** one square (with special rules for
jumping over an adjacent opponent — straight or diagonally if a wall blocks the
straight jump), or **place one of your 10 walls** on the lattice between cells.

Walls are the heart of the game. A wall blocks movement across the gap it
occupies, and there is one global constraint that makes legality expensive to
check: **you may never place a wall that leaves either player with no path to
their goal row.** Walls are also *monotonic* — once placed they are never
removed — which the engine exploits in several places.

This makes Quoridor a hard target for AlphaZero-style learning for two reasons:

1. **The action space is huge and mostly walls.** There are 140 actions, of
   which 128 are wall placements and only ~3–5 are legal pawn moves at any time.
2. **Reward is sparse and far away.** A random agent essentially never reaches
   the goal, so without help it sees no win/loss signal at all (see
   [the distance bootstrap](#the-distance-bootstrap-the-key-quoridor-trick)).


---

## Why it trains fast

Three things, in order of impact:

1. **C++ search + Python-only inference.** Tree traversal, expansion, backup,
   wall legality and board encoding are all native code. Python never touches
   the tree — it only receives a batch of encoded leaf positions, runs one GPU
   forward, and hands the logits/values back. This removes the Python
   per-node overhead that dominates naive AlphaZero implementations.

2. **Concurrent, leaf-batched self-play.** Many games are played in lockstep in
   a single process, and every game's pending leaf evaluations are concatenated
   into **one** GPU forward per tick. The GPU stays saturated with large
   batches instead of being starved by thousands of tiny per-game forwards.
   This alone took self-play from ~0.5 to several games/second.

3. **Gumbel MCTS.** It extracts a strong, low-variance policy-improvement target
   from very few simulations (default **96**), so each game is cheap yet the
   training signal is good.

On top of those, a Quoridor-specific **distance bootstrap** makes learning
*visible from iteration 1* instead of stalling on zero reward.

---

## Architecture at a glance

```
                    ┌──────────────────────────────────────────────┐
                    │                 Python                         │
                    │                                                │
   train.py ───────▶│  training loop ── replay buffer ── PyTorch net │
                    │        │                              ▲        │
                    │        │ batch of encoded leaves      │ logits │
                    │        ▼                              │ value  │
                    └────────┼──────────────────────────────┼───────┘
                             │  (numpy arrays over pybind11) │
                    ┌────────▼──────────────────────────────┴───────┐
                    │                  C++ (quoridor_cpp)            │
                    │                                                │
                    │   MCTSEngine: select → expand → backup         │
                    │   State:      moves, jumps, wall legality,     │
                    │               BFS distance, board encoding     │
                    └────────────────────────────────────────────────┘
```

The C++ engine exposes a *batched step interface*: `select_batch()` returns the
leaf positions waiting for evaluation across the current search, and
`expand_and_backup(logits, values)` feeds the network's output back in. The same
interface backs both PUCT and Gumbel search, so the Python driver batches across
many concurrent games without knowing which search runs inside each engine.

---

## Board & action representation

### Input: 8 planes of 9×9

Every position is encoded as **8 feature planes** (`NUM_PLANES = 8`,
`encode_to` in `quoridor.h`), all from the **side-to-move's canonical
perspective** (see [canonicalization](#canonicalization--symmetry)):

| Plane | Contents |
|------:|----------|
| 0 | My pawn (one-hot) |
| 1 | Opponent pawn (one-hot) |
| 2 | Horizontal walls (8×8 lattice embedded in the 9×9 grid) |
| 3 | Vertical walls |
| 4 | My walls remaining ÷ 10 (broadcast over the board) |
| 5 | Opponent walls remaining ÷ 10 (broadcast) |
| 6 | Per-cell shortest-path **distance to my goal** ÷ 16 |
| 7 | Per-cell shortest-path **distance to opponent's goal** ÷ 16 |

Planes 6–7 are the important non-obvious ones: they hand the network the
**BFS shortest-path field through the current walls**, a global quantity a small
convolutional stack would otherwise struggle to compute. They make the value and
policy heads "wall-aware" cheaply.

### Output: 140 actions

```
  0..11    pawn moves     N S E W, NN SS EE WW (straight jumps), NE NW SE SW (diagonal jumps)
 12..75    horizontal walls   index = 12 + wr*8 + wc
 76..139   vertical walls     index = 76 + wr*8 + wc
```

The network produces a 140-logit policy and a scalar value in `[-1, 1]`. The C++
engine masks to legal actions and softmaxes over them.

---

## The neural network

A compact **residual CNN with Squeeze-and-Excitation** (`neural_net.py`),
~**1.05M parameters** by default:

- **Stem:** 3×3 conv → BatchNorm → ReLU, lifting 8 planes to `NET_CHANNELS = 96`.
- **Trunk:** `NET_RES_BLOCKS = 6` residual blocks. Each block is
  `conv3×3 → BN → ReLU → conv3×3 → BN → SE → (+skip) → ReLU`. The
  **Squeeze-and-Excitation** module does global average pooling → two FC layers →
  per-channel sigmoid gate, letting the network reweight channels based on
  whole-board context (useful when a single wall changes the global path).
- **Policy head:** 1×1 conv to 2 planes → flatten → linear to 140 logits.
- **Value head:** 1×1 conv to 1 plane → flatten → FC(128) → FC(1) → `tanh`.

The value is a single scalar (expected game result for the side to move). The
loss is the standard AlphaZero sum: **cross-entropy** between the search policy
and the network policy, plus **MSE** between the (shaped) value target and the
network value, with L2 weight decay.

---

## Gumbel MCTS (the search)

Plain PUCT is a poor fit here: with a 140-wide action space and a small
simulation budget, the Dirichlet-noise + visit-count machinery wastes most of
its simulations and produces a noisy policy target. **Gumbel AlphaZero** fixes
both the exploration and the policy-target problem and is what makes low-sim
training (96 sims/move) work. The engine (`mcts_engine.cpp`) implements:

- **Gumbel-Top-`m` root sampling.** Draw i.i.d. Gumbel noise `g(a)` per action and
  consider only the top **`GUMBEL_M`** actions by `logit(a) + g(a)`. This replaces
  Dirichlet noise *and* temperature as the exploration mechanism — sampling the
  top-`m` under Gumbel noise is exactly sampling `m` actions without replacement
  from the policy.

- **Sequential Halving.** The simulation budget is divided into phases; after each
  phase the candidate set is halved, keeping the most promising actions and
  reallocating simulations to refine them. This concentrates search where it
  matters (verified empirically: the surviving move accumulates ~10× the visits
  of the discarded ones) instead of spreading sims thinly.

- **Completed-Q with a min-max normalized σ(q).** Action values are scored as
  `logit(a) + σ(q(a))`, where
  `σ(q) = (c_visit + max_visits) · c_scale · q` and `q` is the child value
  **min-max normalized** across the considered actions. This keeps the value
  term on a comparable scale to the logits regardless of how peaked or flat the
  raw values are.

- **`v_mix` value completion.** Unvisited actions don't have a value yet, so their
  `q` is *completed* using the network value mixed with the visited children's
  average (Danihelka et al., Eq. 33), rather than treated as 0 or as the raw
  prior. This gives a sensible estimate for never-searched moves.

- **Completed-Q policy target.** The policy trained on is the improved policy
  `softmax(logit + σ(completed-Q))` — a smooth, low-variance target — instead of
  raw visit counts. With few simulations this is a much better learning signal
  than a near-degenerate visit histogram.

The final move played in self-play is `argmax(logit + g + σ(q))` over the root
candidates.

> **Honest scope note.** Gumbel is applied at the **root** (candidate selection,
> Sequential Halving, completed-Q target). **Interior** nodes still use standard
> PUCT selection, not the paper's deterministic interior-action selection. This
> is a deliberate simplification — the root machinery is where almost all of the
> sample-efficiency gain comes from at these budgets. PUCT search is still
> available end-to-end via `gumbel=False` (and is what `play.py` uses at high sim
> counts, where it can search *any* move rather than only the top-`m`).

---

## Concurrent batched self-play

The main self-play speed lever. Rather than play one game at a time (which would
issue tiny, GPU-starving forwards), the driver (`concurrent_self_play` in
`mcts.py`) runs **`CONCURRENCY` games in lockstep**:

1. Each active game advances its C++ search and exposes its pending leaf
   positions via `select_batch()`.
2. All games' leaves are **concatenated into one big array** and sent to the GPU
   in a single forward (default ≈ `128 games × 8 leaves = ~1024 rows`).
3. Results are scattered back to each game's `expand_and_backup()`.
4. Finished games are closed and replaced with fresh ones until the iteration's
   game quota is met.

Why batch *across games* rather than just raising the per-game leaf batch?
Because a large per-game batch forces many simultaneous virtual-loss collisions
inside a single small tree, degrading search quality. Spreading the batch across
*independent* trees fills the GPU **and** keeps each tree's search clean.

---

## Fast wall legality (the union-find gate)

The expensive rule is "a wall is illegal if it leaves either player with no path
to goal," which naively means a full board BFS for *every* candidate wall, every
move. QuoridorZero gates that BFS behind a cheap **union-find (disjoint-set)
cycle check** on the wall lattice:

A wall can only disconnect a region if it **closes a loop** — i.e. connects two
wall-endpoints that were already connected through other walls/borders. The
engine maintains a DSU over the lattice "corners"; if placing a wall does **not**
close a cycle, it provably cannot cut off any goal, and the path-BFS is skipped
entirely. The BFS only runs in the rare cycle-closing case.

This cut per-position legal-move generation cost by **~100×** while remaining
**bit-for-bit identical** to brute force — cross-checked against an independent
Python BFS over thousands of random positions in `test_game.py`.

---

## Canonicalization & symmetry

**Canonical perspective.** The board is always encoded so the **side to move
races "up"** (toward the top). For Player 2 the rows are flipped
(`row r → 8−r`, `wall row wr → 7−wr`). The network therefore only ever sees one
consistent task — "advance toward the top" — and needs **no "whose turn" plane**.
To keep the policy consistent, the engine de-canonicalizes the network's logits
back to absolute action indices (`canon_action`), and at training time the stored
policy target is row-flipped for Player 2 positions.

**Mirror augmentation.** Left–right reflection is an exact Quoridor symmetry
(columns flip, goals unchanged). At sample time the buffer applies a random
left/right mirror to both board and policy (`MIRROR_AUGMENT`), doubling effective
data for free without storing anything extra.

---

## The distance bootstrap (the key Quoridor trick)

This is the single change that makes early training *work* rather than stall.

The problem: ~97% of the action space is wall placements, so an untrained network
plays almost randomly → it spams walls → pawns never advance → every game hits
the move cap as a draw → **there is no win/loss signal, so nothing learns.**

The fix: blend each position's value target with a shortest-path advantage term:

```
value_target = game_outcome  +  dist_weight · (opp_distance − my_distance) / DIST_NORM
```

clipped to `[-1, 1]`, where the distances are the BFS shortest paths to goal
through the current walls (computed in C++). Because distance is an analytic
function of the board, the value head fits *"I'm closer to my goal than my
opponent → good"* almost immediately and generalizes it everywhere. MCTS then
starts preferring pawn-advancing moves, which produces actual racing games — and
once pawns reach goals, **real win/loss outcomes appear** and take over.

Crucially, `dist_weight` **decays linearly to 0** over `SHAPING_DECAY_ITERS`
iterations, so the *final* policy is trained purely on true game outcomes — the
heuristic is a scaffold, not a permanent objective. The `reached-goal %` printed
each iteration is the dial that shows the scaffold handing off to real play.

---

## Replay buffer

A single **game-based** store (`replay.py`, written to `replay.bin`) serves both
training and the game viewer. Design choices that keep it compact and flexible:

- **Stored in games, not positions.** Each record is just the move sequence, the
  per-ply MCTS policy targets, and the winner (`float16`, ~13 KB/game).
- **Boards are not stored** — they're reconstructed by *replaying the moves*
  through the engine when a position is sampled. This avoids storing 8×9×9
  tensors and means the encoding can change without invalidating the buffer.
- **Value targets are not stored** — they're recomputed at sample time from the
  winner + the *current* distance-shaping weight, so old games always use the
  live target as the shaping decays.
- **Orientation is chosen at sample time** (random mirror), not stored.
- **Recency-weighted sampling (KataGo-style).** A large buffer
  (`MAX_GAMES = 100,000`) gives stability, but a game `N` iterations old is
  weighted `0.5^(N / RECENCY_HALF_LIFE_ITERS)` so the *effective* training
  distribution stays fresh. This is what makes a big buffer safe despite
  retraining every iteration.

The same file feeds `view_games.py`, which replays recorded games with the saved
policy and the network's value shown alongside.

---

## Draws: repetition & move cap

- **Threefold repetition → draw.** A position (both pawn squares + side to move)
  seen three times ends the game as a draw. Because walls are *monotonic*, once a
  wall is placed no earlier position can recur, so the repetition counter is
  **reset whenever a wall is placed** — a small but correct optimization.
- **Move cap.** Games are capped at `MAX_MOVES` plies; capped games are scored by
  the distance signal during the bootstrap phase.

Both are handled consistently across self-play, `play.py`, and the viewer
(`REPETITION_LIMIT` lives in `game.py`).

---

## The training loop

Each iteration (`train` in `mcts.py`):

1. **Self-play** `GAMES_PER_ITER` games with the current network (concurrent +
   batched, Gumbel search). The first `HIGH_TEMP_MOVES` plies sample from a
   temperature-flattened policy to inject **opening diversity** — this breaks
   Quoridor's "both players just sprint" equilibrium and forces wall-relevant
   positions into the data.
2. **Add games to the replay buffer** and recompute recency weights.
3. **Train** `STEPS_PER_ITER` gradient steps, each sampling `BATCH_SIZE`
   positions (boards reconstructed by replay, value recomputed with the current
   shaping weight, random mirror applied).
4. **Save** `model.pt` (atomic) and a per-iteration checkpoint.
5. **Evaluate** every `EVAL_EVERY` iterations (see below).

`model.pt` is written every iteration and reloaded on startup, so training is
**fully resumable** — stop and re-run `train.py` (or use `train_loop.py`, which
relaunches automatically on a crash) any time.

---

## Evaluation

Win-rate vs a *random* opponent saturates quickly (it only measures whether the
agent can race), so it's used only early. The real strength signal is a
**gauntlet vs a past checkpoint** from `EVAL_GAUNTLET_LAG` iterations ago,
playing both colours and reporting the win-rate **as Player 2**. Reporting as the
second player cancels Quoridor's first-move racing advantage, so a win-rate
above 50% means a *genuine* skill gain over the older self — the metric to watch
over a long run.

> Note: a flat *training loss* curve is expected and is **not** a sign of a
> plateau here — the targets are non-stationary (the net trains against its own
> improving play). The gauntlet, not the loss, is the source of truth.

---

## Setup

**Requirements**

- Python 3.10+ (developed on 3.13)
- PyTorch with CUDA
- `pybind11`, `pygame`, `numpy`
- A C++ compiler (MSVC on Windows or g++/clang on Linux/macOS)

**Build the C++ extension**

```bash
pip install torch pygame numpy pybind11
python setup.py build_ext --inplace
```

This compiles `quoridor.cpp` + `mcts_engine.cpp` (with `-O3 -march=native`,
C++17) into `quoridor_cpp.*.pyd` (Windows) or `.so` (Linux/macOS).

> If you edit the **header** `quoridor.h`, setuptools may not notice (it tracks
> the `.cpp` timestamps). Force a clean rebuild by deleting the `build/` folder
> and the existing `quoridor_cpp.*` extension, then rebuild.

---

## Usage

**Train**

```bash
python train.py              # one process
python train_loop.py         # same, but auto-relaunches on crash (unattended runs)
```

**Play against it**

```bash
python play.py               # pygame GUI
python play.py --console     # text mode
```

Click a highlighted cell to move your pawn; click in the gap between two cells to
place a wall (horizontal/vertical is auto-detected). Toggle the BFS distance
overlays with `Z` (Player 1) and `X` (Player 2). Games draw on threefold
repetition.

**Review recorded self-play games**

```bash
python view_games.py                       # reads replay.bin
python view_games.py --file replay.bin --last 2000
```

Step with ←/→ (hold to repeat), change game with ↑/↓, `Space` to autoplay, `G`
for a random game. The right panel shows the stored MCTS policy and the
network's value for the displayed position.

**Run the tests**

```bash
python test_game.py
```

Covers pawn moves, straight/diagonal jumps, wall overlap/crossing rules, win
detection, the encoding, mirror symmetry, the distance planes, and canonical
equivalence. Wall legality (including the "both players keep a path" rule) is
cross-checked against an independent Python BFS over many random positions.

---

## Configuration reference

All in `train.py`, defaults tuned for an RTX 4070:

| Parameter | Default | Meaning |
|---|---:|---|
| `ITERATIONS` | 10000 | Self-play + train cycles (auto-resumes) |
| `GAMES_PER_ITER` | 300 | Self-play games per iteration |
| `MCTS_SIMS` | 96 | Simulations per move (Gumbel is efficient at low sims) |
| `CONCURRENCY` | 128 | Games played concurrently in one process |
| `INFERENCE_BATCH_SIZE` | 8 | Leaves/game/tick (≈ `128×8` GPU rows) |
| `GUMBEL_M` | 16 | Root actions considered by Gumbel |
| `BATCH_SIZE` | 1024 | Training minibatch |
| `STEPS_PER_ITER` | 80 | Gradient steps per iteration |
| `LEARNING_RATE` / `WEIGHT_DECAY` | 1e-3 / 1e-4 | Adam |
| `MAX_MOVES` | 120 | Move cap (capped games use the distance signal) |
| `DIST_WEIGHT0` / `SHAPING_DECAY_ITERS` | 0.6 / 30 | Distance bootstrap weight & decay |
| `MAX_GAMES` / `RECENCY_HALF_LIFE_ITERS` | 100,000 / 30 | Replay window & recency |
| `HIGH_TEMP_MOVES` / `HIGH_TEMPERATURE` | 15 / 1.6 | Opening diversity |
| `EVAL_EVERY` / `EVAL_GAMES` / `EVAL_GAUNTLET_LAG` | 5 / 20 / 25 | Gauntlet schedule |
| `NET_CHANNELS` / `NET_RES_BLOCKS` | 96 / 6 | ~1.05M params |

**Tuning.** Lower `MCTS_SIMS` / `GAMES_PER_ITER` to iterate faster; raise them
(and net size / `GUMBEL_M`) for stronger play. If you change `NET_CHANNELS` /
`NET_RES_BLOCKS`, delete `model.pt` first — a saved net of a different shape
cannot be loaded.

---

## Project structure

```
quoridor.h        Game logic: moves, jumps, wall legality (DSU + BFS),
                  shortest-path distance fields, board encoding. Header-only so
                  both pybind modules share it.
quoridor.cpp      pybind11 bindings for the State (the game).
mcts_engine.cpp   C++ MCTS engine: select → expand → backup, virtual loss,
                  PUCT and Gumbel (top-m, Sequential Halving, v_mix, completed-Q).
setup.py          Builds the C++ extension (quoridor_cpp).

game.py           Python wrapper around the engine + mirror/flip permutations.
neural_net.py     Policy/value ResNet + SE (PyTorch), Trainer.
mcts.py           MCTS driver, concurrent self-play, training loop, evaluation.
replay.py         Game-based, recency-weighted replay buffer (replay.bin).
train.py          Training entry point + all hyperparameters.
train_loop.py     Crash-restart wrapper around train.py for long unattended runs.
play.py           Play against the agent (pygame GUI + console).
view_games.py     Replay viewer for recorded self-play games.
graphics.py       pygame rendering (board, walls, hints, distance overlays).
test_game.py      Engine unit tests + BFS cross-check.
```

---

## Design notes & lessons learned

- **Reward sparsity, not search, was the real wall.** The first version trained
  forever and never improved because games never ended in a win. The distance
  bootstrap — a decaying, analytic value scaffold — was the unlock, not any
  amount of extra search or network capacity.
- **Batch across games, not within a tree.** Raising the per-game leaf batch
  *looks* like the obvious way to fill the GPU, but it corrupts search via
  virtual-loss collisions. Concurrency is the right knob.
- **Gumbel earns its complexity at low sim counts.** The completed-Q target is
  far more stable than visit counts when you only get ~96 sims/move, which is
  exactly the regime that keeps self-play cheap.
- **Trust the gauntlet, not the loss.** Against a moving target, loss is nearly
  uninformative; head-to-head vs a past self is the only metric that tracks real
  strength.

---

## Future work

- **Deterministic Gumbel interior selection** (the paper's full interior rule)
  on top of the current root-only Gumbel.
- **Subtree reuse** between consecutive self-play moves instead of rebuilding the
  tree each move.
- **Vertical-flip (player-swap) augmentation** on top of the left-right mirror.
- **A WDL value head** (win/draw/loss probabilities) instead of a scalar — better
  calibrated in this draw-prone game. *(Prototyped in a separate experimental
  branch.)*
- **An opponent pool / Elo ladder** for evaluation instead of a single
  fixed-lag gauntlet.

---

## References

- Danihelka, Guez, Schrittwieser, Silver. *Policy Improvement by Planning with
  Gumbel.* ICLR 2022. — the Gumbel-Top-`m` + Sequential Halving + completed-Q
  search used here.
- Silver et al. *Mastering Chess and Shogi by Self-Play with a General
  Reinforcement Learning Algorithm (AlphaZero).* 2017.
- Hu, Shen, Sun. *Squeeze-and-Excitation Networks.* CVPR 2018.
