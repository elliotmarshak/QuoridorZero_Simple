"""Train an AlphaZero Quoridor agent via self-play.

Usage:
    python train.py

Tuned for a single NVIDIA RTX 4070 (12 GB). Self-play runs MANY games
concurrently in ONE process and batches all their pending MCTS leaves into a
single GPU forward per tick, so the GPU stays saturated. Search uses Gumbel
AlphaZero, which is far more sample-efficient than PUCT in Quoridor's
large-action-space / low-simulation regime.

The model is saved to model.pt after every iteration, so you can stop and
resume any time (re-running loads model.pt and continues).
"""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

from mcts import train
from neural_net import PolicyValueNet, get_device

MODEL_PATH = "model.pt"

# --- Hyperparameters ---------------------------------------------------------

ITERATIONS     = 10000     # self-play + training cycles (auto-resumes via model.pt)
GAMES_PER_ITER = 300      # self-play games per iteration
MCTS_SIMS      = 96      # sims per move (Gumbel is efficient at low sims)

# Concurrent self-play. The effective GPU batch is ~CONCURRENCY * leaf-batch.
# Keep the per-game leaf batch SMALL (virtual-loss collisions hurt a single
# small tree); CONCURRENCY supplies the batch size that fills the 4070.
CONCURRENCY          = 128
INFERENCE_BATCH_SIZE = 8        # leaves per game per tick (~160*8 = 1280 GPU rows)

# --- Gumbel MCTS -------------------------------------------------------------
GUMBEL          = True
GUMBEL_M        = 16       # actions considered at the root (top-m by logit+gumbel)
GUMBEL_C_VISIT  = 50.0     # sigma(q) = (c_visit + max_visits) * c_scale * q
GUMBEL_C_SCALE  = 1.0

# --- Training ----------------------------------------------------------------
BATCH_SIZE   = 1024
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
MAX_MOVES    = 120        # move cap; capped games use the distance value signal

# --- Distance value-shaping bootstrap (decays to 0) --------------------------
# Each position's value target is blended with (opp_dist - my_dist)/norm so the
# value head learns "advance / wall the opponent" immediately. Decays to 0 so
# the final policy trains on true outcomes only.
DIST_WEIGHT0        = 0.6
SHAPING_DECAY_ITERS = 30
DIST_NORM           = 8.0

# --- Replay buffer (ONE game-based store; also feeds view_games.py) ----------
# Sized in GAMES. The last MAX_GAMES games are kept on disk at REPLAY_PATH (each
# = moves + per-ply policy targets + winner, float16, ~13 KB/game). Boards are
# reconstructed by replay and mirror orientation is chosen at sample time, so
# nothing is duplicated. Training samples positions from this buffer.
#
MAX_GAMES   = 100_000
REPLAY_PATH = "replay.bin"
MIRROR_AUGMENT = True       # random left/right orientation at sample time

# Recency-weighted sampling (KataGo-style): keep the big buffer for stability,
# but sample recent games more so the effective training distribution stays
# fresh. A game N iterations old is weighted 0.5**(N / RECENCY_HALF_LIFE_ITERS).
# This is what makes a large MAX_GAMES safe despite our retrain-every-iter loop.
# Set to 0 for uniform sampling (the old behaviour).
RECENCY_HALF_LIFE_ITERS = 30

# Gradient steps per iteration (each samples BATCH_SIZE positions from the
# buffer). With ~300 games * ~50 plies = ~15k new positions/iter, 80 steps *
# 1024 = ~82k samples ~= 5x replay over fresh data.
STEPS_PER_ITER = 80

# --- Opening diversity (breaks the racing equilibrium) -----------------------
# For the first HIGH_TEMP_MOVES plies, self-play SAMPLES from the (flattened)
# search policy instead of playing greedily. This forces unbalanced,
# wall-relevant openings into the data so the net learns wall play instead of
# collapsing to "both players just sprint". This is the key fix for the stall.
HIGH_TEMP_MOVES  = 15
HIGH_TEMPERATURE = 1.6

# --- Forced centre opening ---------------------------------------------------
# Every self-play game is scripted so both pawns walk toward the centre until
# there is ONE empty square between them, then play/learning takes over.
# N=0, S=1: P0 advances row 0->3, P1 advances row 8->5 (gap at the centre row 4).
# 6 plies => it's P0's turn afterwards. The opening moves are recorded with
# one-hot policy targets, so the net LEARNS to race to the centre (it will
# reproduce this opening when you play it, not be clueless about it).
CENTER_OPENING = False
OPENING_MOVES  = [0, 1, 0, 1, 0, 1] if CENTER_OPENING else None

KEEP_ITER_CHECKPOINTS = True
CHECKPOINT_DIR        = None

# --- Evaluation --------------------------------------------------------------
# Gauntlet vs an older checkpoint is the REAL strength signal (vs-random only
# measures racing and saturates). Reports win-rate as P1 to cancel the
# first-move advantage; >50% means a genuine skill gain over EVAL_GAUNTLET_LAG
# iterations ago. vs-random is used only until that many checkpoints exist.
EVAL_EVERY        = 5
EVAL_GAMES        = 20
EVAL_GAUNTLET_LAG = 25

# --- Network size ------------------------------------------------------------
NET_CHANNELS   = 96
NET_RES_BLOCKS = 6
NET_USE_SE     = True


def _print_config(n_params):
    print("=" * 60)
    print("Training configuration")
    print("=" * 60)
    print(f"  Iterations         : {ITERATIONS}")
    print(f"  Games per iter     : {GAMES_PER_ITER}")
    print(f"  MCTS sims / move   : {MCTS_SIMS}")
    print(f"  Search             : {'Gumbel' if GUMBEL else 'PUCT'} "
          f"(m={GUMBEL_M})")
    print(f"  Concurrent games   : {CONCURRENCY}")
    print(f"  Leaf batch / game  : {INFERENCE_BATCH_SIZE}")
    print(f"  ~GPU batch size    : {CONCURRENCY * INFERENCE_BATCH_SIZE}")
    print(f"  Train steps / it   : {STEPS_PER_ITER}")
    print(f"  Train batch size   : {BATCH_SIZE}")
    print(f"  Learning rate      : {LEARNING_RATE}")
    print(f"  Max game plies     : {MAX_MOVES}")
    print(f"  Dist shaping w0    : {DIST_WEIGHT0} (decay {SHAPING_DECAY_ITERS} it)")
    print(f"  Replay buffer      : {MAX_GAMES:,} games -> {REPLAY_PATH}")
    print(f"  Recency half-life  : {RECENCY_HALF_LIFE_ITERS} iters")
    print(f"  Mirror augment     : {MIRROR_AUGMENT} (at sample time)")
    print(f"  Opening diversity  : {HIGH_TEMP_MOVES} plies @ T={HIGH_TEMPERATURE}")
    print(f"  Centre opening     : {CENTER_OPENING} ({OPENING_MOVES})")
    print(f"  Eval every / games : {EVAL_EVERY} / {EVAL_GAMES}")
    print(f"  Gauntlet lag       : {EVAL_GAUNTLET_LAG} iters")
    print(f"  Keep checkpoints   : {KEEP_ITER_CHECKPOINTS}")
    print(f"  Checkpoint dir     : {CHECKPOINT_DIR or '<auto>'}")
    print(f"  Net channels       : {NET_CHANNELS}")
    print(f"  Net res blocks     : {NET_RES_BLOCKS}")
    print(f"  Net SE blocks      : {NET_USE_SE}")
    print(f"  Network parameters : {n_params:,}")
    print(f"  Model path         : {MODEL_PATH}")
    print("=" * 60)


def _latest_checkpoint_iter():
    ckpt_dir = (CHECKPOINT_DIR if CHECKPOINT_DIR is not None
                else os.path.join(os.path.dirname(os.path.abspath(MODEL_PATH)) or ".",
                                  "checkpoints"))
    if not os.path.isdir(ckpt_dir):
        return 0
    iters = []
    for name in os.listdir(ckpt_dir):
        if name.startswith("iter_") and name.endswith(".pt"):
            try:
                iters.append(int(name[5:-3]))
            except ValueError:
                pass
    return max(iters) if iters else 0


def main():
    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
        if torch.cuda.is_bf16_supported():
            print("  bf16 autocast enabled for inference")

    net = PolicyValueNet(channels=NET_CHANNELS, num_res_blocks=NET_RES_BLOCKS,
                         use_se=NET_USE_SE).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    _print_config(n_params)

    start_iter = 1
    if os.path.exists(MODEL_PATH):
        net.load_state_dict(torch.load(MODEL_PATH, map_location=device,
                                       weights_only=True))
        last = _latest_checkpoint_iter()
        start_iter = last + 1
        print(f"Resumed from {MODEL_PATH} (last checkpoint iter {last}); "
              f"continuing at iter {start_iter}")

    train(net,
          num_iterations=ITERATIONS,
          games_per_iter=GAMES_PER_ITER,
          simulations=MCTS_SIMS,
          concurrency=CONCURRENCY,
          inference_batch_size=INFERENCE_BATCH_SIZE,
          steps_per_iter=STEPS_PER_ITER,
          batch_size=BATCH_SIZE,
          lr=LEARNING_RATE,
          weight_decay=WEIGHT_DECAY,
          max_moves=MAX_MOVES,
          gumbel=GUMBEL,
          gumbel_m=GUMBEL_M,
          gumbel_c_visit=GUMBEL_C_VISIT,
          gumbel_c_scale=GUMBEL_C_SCALE,
          dist_weight0=DIST_WEIGHT0,
          shaping_decay_iters=SHAPING_DECAY_ITERS,
          dist_norm=DIST_NORM,
          mirror_augment=MIRROR_AUGMENT,
          max_games=MAX_GAMES,
          replay_path=REPLAY_PATH,
          recency_half_life_iters=RECENCY_HALF_LIFE_ITERS,
          high_temp_moves=HIGH_TEMP_MOVES,
          high_temperature=HIGH_TEMPERATURE,
          opening_moves=OPENING_MOVES,
          save_path=MODEL_PATH,
          keep_iter_checkpoints=KEEP_ITER_CHECKPOINTS,
          iter_checkpoint_dir=CHECKPOINT_DIR,
          eval_every=EVAL_EVERY,
          eval_games=EVAL_GAMES,
          eval_gauntlet_lag=EVAL_GAUNTLET_LAG,
          start_iteration=start_iter)

    torch.save(net.state_dict(), MODEL_PATH)
    print(f"\nFinal model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
