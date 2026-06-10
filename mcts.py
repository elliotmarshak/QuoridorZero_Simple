"""MCTS driver, concurrent self-play, and training for Quoridor.

Tree search runs in C++ (quoridor_cpp). The engine takes raw policy LOGITS and
returns either a visit-count policy (PUCT) or a completed-Q policy (Gumbel)
behind the same step interface, so the concurrent driver batches leaves across
many games without caring which search runs inside each engine.
"""

import os
import time
from types import SimpleNamespace

import numpy as np
import torch

import quoridor_cpp as _c
from game import Quoridor, ACTION_SIZE, H_WALL_OFFSET, REPETITION_LIMIT
from neural_net import PolicyValueNet
from replay import ReplayBuffer


C_PUCT       = 1.5
VIRTUAL_LOSS = 1


def _infer_logits(net, boards, device, use_bf16):
    """Forward pass: boards (B,P,9,9) float32 -> (logits (B,A), values (B,)).
    Returns LOGITS (not softmaxed); the C++ engine softmaxes over legal moves."""
    tensor = torch.from_numpy(boards).to(device, non_blocking=True)
    net.eval()
    with torch.no_grad():
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, values = net(tensor)
            logits = logits.float(); values = values.float()
        else:
            logits, values = net(tensor)
        logits = logits.cpu().numpy()
        values = values.cpu().numpy()
    if logits.dtype != np.float32:
        logits = logits.astype(np.float32, copy=False)
    if values.dtype != np.float32:
        values = values.astype(np.float32, copy=False)
    return logits, values


def _use_bf16(device):
    return (device.type == "cuda" and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported())


class MCTS:
    """Single-game search driver — used for eval and play.py (self-play uses the
    concurrent driver below)."""

    def __init__(self, net, num_simulations=200, temperature=1.0,
                 dirichlet_alpha=0.3, dirichlet_eps=0.25, prior_explore_eps=0.0,
                 inference_batch_size=16, c_puct=C_PUCT, virtual_loss=VIRTUAL_LOSS,
                 gumbel=False, gumbel_m=24, gumbel_c_visit=50.0, gumbel_c_scale=1.0,
                 seed=0):
        self.net = net
        self.device = next(net.parameters()).device
        self.num_simulations = num_simulations
        self.temperature = temperature
        self.dirichlet_eps = dirichlet_eps
        self.gumbel = gumbel
        self.inference_batch_size = inference_batch_size
        self._use_bf16 = _use_bf16(self.device)
        self._engine = _c.MCTSEngine(
            num_simulations, float(c_puct), float(dirichlet_alpha),
            float(dirichlet_eps), float(prior_explore_eps), int(virtual_loss),
            int(inference_batch_size), bool(gumbel), int(gumbel_m),
            float(gumbel_c_visit), float(gumbel_c_scale), int(seed))

    def _infer(self, boards):
        return _infer_logits(self.net, boards, self.device, self._use_bf16)

    def run(self, root_state):
        self._engine.num_simulations = int(self.num_simulations)
        add_noise = self.dirichlet_eps > 0.0   # Gumbel: also gates gumbel noise
        self._engine.set_root(root_state._state, add_noise)
        while not self._engine.done():
            boards = self._engine.select_batch()
            if boards.shape[0] > 0:
                logits, values = self._infer(boards)
            else:
                logits = np.zeros((0, ACTION_SIZE), dtype=np.float32)
                values = np.zeros((0,), dtype=np.float32)
            self._engine.expand_and_backup(logits, values)

        if self.gumbel:
            policy = self._engine.gumbel_policy()
        else:
            policy = self._engine.get_policy(float(self.temperature))
        root = SimpleNamespace(
            child_visits=self._engine.root_child_visits_legal(),
            child_values=self._engine.root_child_values_legal(),
            legal_actions=self._engine.root_legal_actions(),
            _raw_value=self._engine.root_raw_value(),
            visit_count=self._engine.root_visit_count(),
            player=root_state.current_player)
        return policy, root

    def choose_action(self, state):
        policy, _ = self.run(state)
        if self.gumbel:
            return int(self._engine.gumbel_action())
        if self.temperature <= 1e-2:
            return int(np.argmax(policy))
        return int(np.random.choice(ACTION_SIZE, p=policy))


# ---------------------------------------------------------------------------
# Concurrent, leaf-batched self-play (single process)
# ---------------------------------------------------------------------------
#
# Many games run in lockstep. Each tick: every active game contributes one
# select_batch() of leaves; we concatenate ALL of them into a single GPU
# forward, then scatter results back to each game's expand_and_backup(). This
# keeps the GPU saturated with big batches instead of many tiny per-game
# forwards, which is the main self-play speed lever.

class _Game:
    __slots__ = ("state", "engine", "move", "done", "moves", "policies",
                 "pos_counts", "repeated")

    def __init__(self, state, engine):
        self.state = state
        self.engine = engine
        self.move = 0
        self.done = False
        self.moves = []       # raw action sequence
        self.policies = []    # per-ply MCTS policy target (float32 [ACTION_SIZE])
        self.pos_counts = {}  # position -> count, for repetition detection
        self.repeated = False


def concurrent_self_play(net, num_games, *, num_sims, concurrency, max_moves,
                         inference_batch_size=8,
                         gumbel=True, gumbel_m=24, gumbel_c_visit=50.0,
                         gumbel_c_scale=1.0,
                         c_puct=C_PUCT, dirichlet_alpha=0.3, dirichlet_eps=0.25,
                         prior_explore_eps=0.0, virtual_loss=VIRTUAL_LOSS,
                         temperature_drop_move=24, high_temp_moves=0,
                         high_temperature=1.5, seed=0, opening_moves=None):
    """Run `num_games` self-play games concurrently. Returns a list of game
    records (moves, policies[P,ACTION_SIZE] float32, winner in {-1,0,1}). Boards
    and value targets are NOT produced here — they're reconstructed/recomputed
    by the replay buffer at sample time."""
    device = next(net.parameters()).device
    use_bf16 = _use_bf16(device)
    rng = np.random.default_rng(seed)
    EMPTY_L = np.zeros((0, ACTION_SIZE), dtype=np.float32)
    EMPTY_V = np.zeros((0,), dtype=np.float32)

    games_out = []
    started = 0

    def new_engine(s):
        return _c.MCTSEngine(num_sims, float(c_puct), float(dirichlet_alpha),
                             float(dirichlet_eps), float(prior_explore_eps),
                             int(virtual_loss), int(inference_batch_size),
                             bool(gumbel), int(gumbel_m), float(gumbel_c_visit),
                             float(gumbel_c_scale), int(s))

    def make_game():
        nonlocal started
        g = _Game(Quoridor(), None)
        g.engine = new_engine((seed + started * 2654435761) & 0xFFFFFFFFFFFFFFFF)
        # Optional scripted opening (e.g. both pawns to a centre face-off).
        # Recorded with one-hot targets so the net learns to play the opening.
        if opening_moves:
            for a in opening_moves:
                if g.state.is_terminal() or not g.state.get_valid_moves()[a]:
                    break
                oh = np.zeros(ACTION_SIZE, dtype=np.float32)
                oh[int(a)] = 1.0
                g.policies.append(oh)
                g.moves.append(int(a))
                g.state.make_move(int(a))
                g.move += 1
        g.engine.set_root(g.state._state, True)      # self-play: noise on
        started += 1
        return g

    def finalize_move(g):
        eng = g.engine
        if gumbel:
            policy = eng.gumbel_policy()
            # Opening diversity: for the first `high_temp_moves` plies, sample
            # from the (temperature-flattened) improved policy instead of taking
            # the greedy action. This breaks Quoridor's racing equilibrium — it
            # forces unbalanced, wall-relevant openings into the training data
            # so the net must actually learn wall play, not just sprinting.
            if g.move < high_temp_moves:
                pr = policy.astype(np.float64)
                if high_temperature != 1.0:
                    pr = np.power(pr, 1.0 / high_temperature)
                tot = pr.sum()
                action = (int(rng.choice(ACTION_SIZE, p=pr / tot)) if tot > 0
                          else int(eng.gumbel_action()))
            else:
                action = int(eng.gumbel_action())
        else:
            mv = g.move
            temp = (high_temperature if mv < high_temp_moves else
                    1.0 if mv < temperature_drop_move else 1e-3)
            policy = eng.get_policy(temp)
            action = (int(np.argmax(policy)) if temp <= 1e-2
                      else int(rng.choice(ACTION_SIZE, p=policy)))
        g.policies.append(policy.astype(np.float32))
        g.moves.append(int(action))
        g.state.make_move(action)
        g.move += 1

        # Threefold-repetition draw. Walls are monotonic, so once a wall is
        # placed no earlier position can recur -> reset the counter on a wall.
        if action >= H_WALL_OFFSET:
            g.pos_counts.clear()
        pw = g.state.pawns()
        key = (int(pw[0, 0]), int(pw[0, 1]), int(pw[1, 0]), int(pw[1, 1]),
               g.state.current_player)
        cnt = g.pos_counts.get(key, 0) + 1
        g.pos_counts[key] = cnt
        if cnt >= REPETITION_LIMIT:
            g.repeated = True

    def close_game(g):
        winner = g.state.check_winner()
        w = -1 if winner is None else int(winner)
        pols = (np.stack(g.policies).astype(np.float32) if g.policies
                else np.zeros((0, ACTION_SIZE), dtype=np.float32))
        games_out.append((np.asarray(g.moves, dtype=np.int16), pols, w))

    active = [make_game() for _ in range(min(concurrency, num_games))]

    while active:
        # 1) finalise any games whose search is done; close or start next move.
        still = []
        for g in active:
            while g.engine.done():
                finalize_move(g)
                if g.state.is_terminal() or g.move >= max_moves or g.repeated:
                    close_game(g); g.done = True; break
                g.engine.set_root(g.state._state, True)
            if not g.done:
                still.append(g)
        active = still
        while len(active) < concurrency and started < num_games:
            active.append(make_game())
        if not active:
            break

        # 2) gather one big batch of leaves across all active games.
        arrays, owners = [], []
        for g in active:
            boards = g.engine.select_batch()
            k = boards.shape[0]
            if k > 0:
                arrays.append(boards); owners.append((g, k))
            else:
                g.engine.expand_and_backup(EMPTY_L, EMPTY_V)
        if arrays:
            big = np.concatenate(arrays, axis=0)
            logits, values = _infer_logits(net, big, device, use_bf16)
            off = 0
            for g, k in owners:
                g.engine.expand_and_backup(logits[off:off + k], values[off:off + k])
                off += k

    return games_out


# ---------------------------------------------------------------------------
# Evaluation vs a random-legal-move opponent
# ---------------------------------------------------------------------------

def evaluate_vs_random(net, num_games=20, num_sims=80, max_moves=200,
                       gumbel=True, gumbel_m=24, seed=12345):
    rng = np.random.default_rng(seed)
    mcts = MCTS(net, num_simulations=num_sims, temperature=1e-3,
                dirichlet_eps=0.0, inference_batch_size=8,
                gumbel=gumbel, gumbel_m=gumbel_m)
    wins = losses = draws = 0
    for g in range(num_games):
        bot_player = g % 2
        state = Quoridor(); moves = 0
        while not state.is_terminal() and moves < max_moves:
            if state.current_player == bot_player:
                action = mcts.choose_action(state)
            else:
                legal = np.where(state.get_valid_moves() > 0)[0]
                action = int(rng.choice(legal))
            state.make_move(action); moves += 1
        w = state.check_winner()
        if w is None: draws += 1
        elif w == bot_player: wins += 1
        else: losses += 1
    n = max(num_games, 1)
    return {"wins": wins, "losses": losses, "draws": draws, "win_rate": wins / n}


def evaluate_vs_checkpoint(net, opp_path, *, channels, num_res_blocks, use_se,
                           num_games=20, num_sims=160, max_moves=160,
                           gumbel=True, gumbel_m=24):
    """Head-to-head vs a saved checkpoint, alternating colours. Reports the
    current net's win/loss/draw plus its win-rate when playing SECOND (P1),
    which cancels the first-move racing advantage — that's the number that
    actually reflects skill improvement."""
    dev = next(net.parameters()).device
    opp = PolicyValueNet(channels=channels, num_res_blocks=num_res_blocks,
                         use_se=use_se).to(dev)
    opp.load_state_dict(torch.load(opp_path, map_location=dev, weights_only=True))
    opp.eval()
    cur_mcts = MCTS(net, num_simulations=num_sims, temperature=0.0,
                    dirichlet_eps=0.0, gumbel=gumbel, gumbel_m=gumbel_m,
                    inference_batch_size=8)
    opp_mcts = MCTS(opp, num_simulations=num_sims, temperature=0.0,
                    dirichlet_eps=0.0, gumbel=gumbel, gumbel_m=gumbel_m,
                    inference_batch_size=8)
    cur_w = opp_w = draws = 0
    p1_w = p1_games = 0
    for g in range(num_games):
        cur_is_p0 = (g % 2 == 0)
        s = Quoridor(); mv = 0
        while not s.is_terminal() and mv < max_moves:
            cur_turn = (s.current_player == 0) == cur_is_p0
            s.make_move((cur_mcts if cur_turn else opp_mcts).choose_action(s))
            mv += 1
        w = s.check_winner()
        if not cur_is_p0:
            p1_games += 1
        if w is None:
            draws += 1
        elif (w == 0) == cur_is_p0:
            cur_w += 1
            if not cur_is_p0:
                p1_w += 1
        else:
            opp_w += 1
    return {"cur": cur_w, "opp": opp_w, "draws": draws,
            "p1_winrate": p1_w / max(p1_games, 1)}


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _atomic_save(state_dict, path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state_dict, tmp)
    os.replace(tmp, path)


def train(net, *, num_iterations=1000, games_per_iter=300, simulations=200,
          concurrency=96, inference_batch_size=8,
          steps_per_iter=80, batch_size=1024, lr=1e-3, weight_decay=1e-4,
          max_moves=120,
          gumbel=True, gumbel_m=24, gumbel_c_visit=50.0, gumbel_c_scale=1.0,
          c_puct=C_PUCT, dirichlet_alpha=0.3, dirichlet_eps=0.25,
          prior_explore_eps=0.0, virtual_loss=VIRTUAL_LOSS,
          dist_weight0=0.6, shaping_decay_iters=30, dist_norm=8.0,
          temperature_drop_move=24, high_temp_moves=0, high_temperature=1.5,
          opening_moves=None,
          mirror_augment=True, max_games=300_000, replay_path="replay.bin",
          recency_half_life_iters=30,
          save_path="model.pt", keep_iter_checkpoints=True,
          iter_checkpoint_dir=None, eval_every=1, eval_games=20,
          eval_gauntlet_lag=25, start_iteration=1):
    from neural_net import Trainer

    trainer = Trainer(net, lr=lr, l2=weight_decay)
    sample_rng = np.random.default_rng(0)

    half_life_games = (recency_half_life_iters * games_per_iter
                       if recency_half_life_iters else 0)
    buffer = ReplayBuffer(max_games, path=replay_path,
                          recency_half_life=half_life_games)
    loaded = buffer.load()
    buffer.finalize_iteration()
    print(f"Replay buffer -> {replay_path} (max {max_games:,} games; "
          f"loaded {loaded:,} games, {buffer.num_positions():,} positions; "
          f"recency half-life {recency_half_life_iters} iters "
          f"= {half_life_games:,} games)")

    if keep_iter_checkpoints:
        if iter_checkpoint_dir is None:
            base = os.path.dirname(os.path.abspath(save_path)) or "."
            iter_checkpoint_dir = os.path.join(base, "checkpoints")
        os.makedirs(iter_checkpoint_dir, exist_ok=True)
        print(f"Per-iteration checkpoints -> {iter_checkpoint_dir}")
    print(f"Search: {'Gumbel' if gumbel else 'PUCT'}  |  mirror_augment={mirror_augment}")

    for iteration in range(start_iteration, num_iterations + 1):
        # Distance shaping decays linearly to 0 so the final policy is trained
        # on true outcomes, not the heuristic.
        if shaping_decay_iters > 0:
            dist_weight = dist_weight0 * max(0.0, 1.0 - iteration / shaping_decay_iters)
        else:
            dist_weight = dist_weight0

        print(f"\n=== Iteration {iteration}/{num_iterations} — self-play "
              f"({concurrency} concurrent, {simulations} sims, "
              f"shaping={dist_weight:.2f}) ===")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        t0 = time.time()
        games = concurrent_self_play(
            net, games_per_iter, num_sims=simulations, concurrency=concurrency,
            max_moves=max_moves, inference_batch_size=inference_batch_size,
            gumbel=gumbel, gumbel_m=gumbel_m, gumbel_c_visit=gumbel_c_visit,
            gumbel_c_scale=gumbel_c_scale, c_puct=c_puct,
            dirichlet_alpha=dirichlet_alpha, dirichlet_eps=dirichlet_eps,
            prior_explore_eps=prior_explore_eps, virtual_loss=virtual_loss,
            temperature_drop_move=temperature_drop_move,
            high_temp_moves=high_temp_moves, high_temperature=high_temperature,
            seed=(iteration * 7919) & 0x7FFFFFFF, opening_moves=opening_moves)
        sp = time.time() - t0

        for moves, pols, winner in games:
            buffer.add_game(moves, pols, winner, iteration)
        buffer.finalize_iteration()

        n_games = len(games)
        move_counts = [len(m) for m, _, _ in games]
        winners = [w for _, _, w in games]
        avg_len = sum(move_counts) / n_games if n_games else 0
        gps = n_games / sp if sp > 0 else 0.0
        p0 = sum(1 for w in winners if w == 0)
        p1 = sum(1 for w in winners if w == 1)
        draws = sum(1 for w in winners if w == -1)
        goal_rate = 100.0 * (p0 + p1) / max(n_games, 1)
        new_positions = sum(move_counts)
        print(f"  self-play: {n_games} games in {sp:.1f}s ({gps:.2f} games/s), "
              f"avg length {avg_len:.1f}, {new_positions} new positions")
        print(f"  results: P0 {p0}  P1 {p1}  draws {draws}  |  "
              f"reached-goal {goal_rate:.0f}%")
        print(f"  buffer: {buffer.num_games():,} games, "
              f"{buffer.num_positions():,} positions")

        # Train: sample fresh batches from the whole buffer (mirror + value
        # shaping applied at sample time). Boards reconstructed by replay.
        tot_loss = tot_p = tot_v = 0.0
        for _ in range(steps_per_iter):
            b, pol, val = buffer.sample(batch_size, sample_rng,
                                        dist_weight, dist_norm,
                                        mirror=mirror_augment)
            loss, ploss, vloss = trainer.train_step(b, pol, val)
            tot_loss += loss; tot_p += ploss; tot_v += vloss
        s = max(steps_per_iter, 1)
        print(f"  train: {steps_per_iter} steps  loss={tot_loss/s:.4f}  "
              f"policy={tot_p/s:.4f}  value={tot_v/s:.4f}")

        state_dict = net.state_dict()
        _atomic_save(state_dict, save_path)
        if keep_iter_checkpoints:
            _atomic_save(state_dict,
                         os.path.join(iter_checkpoint_dir, f"iter_{iteration:04d}.pt"))

        if eval_every and iteration % eval_every == 0:
            opp_iter = iteration - eval_gauntlet_lag
            opp_path = (os.path.join(iter_checkpoint_dir, f"iter_{opp_iter:04d}.pt")
                        if keep_iter_checkpoints else None)
            if opp_path and opp_iter >= 1 and os.path.exists(opp_path):
                ev = evaluate_vs_checkpoint(
                    net, opp_path, channels=net.channels,
                    num_res_blocks=net.num_res_blocks, use_se=net.use_se,
                    num_games=eval_games, gumbel=gumbel, gumbel_m=gumbel_m)
                # as-P1 win rate cancels the first-move racing advantage; >50%
                # means genuine skill gain over the older net.
                print(f"  [gauntlet vs iter {opp_iter}] cur {ev['cur']}  "
                      f"opp {ev['opp']}  draws {ev['draws']}  | "
                      f"as-P1 win rate {100.0 * ev['p1_winrate']:.0f}%")
            else:
                ev = evaluate_vs_random(net, num_games=eval_games,
                                        gumbel=gumbel, gumbel_m=gumbel_m)
                print(f"  [eval vs random] win {ev['wins']}/{eval_games}  "
                      f"loss {ev['losses']}  draw {ev['draws']}  "
                      f"-> win rate {100.0 * ev['win_rate']:.0f}%  "
                      f"(gauntlet starts at iter {eval_gauntlet_lag + 1})")

    return net
