"""Play Quoridor against the AlphaZero agent in a pygame window.

Modes:
    0  Human vs Human
    1  Human as Player 1 (red, starts at bottom) vs Bot
    2  Bot vs Human as Player 2 (blue, starts at top)
    3  Bot vs Bot

Controls during a game:
    Click a highlighted cell      ->  move pawn there
    Click between cells           ->  place a wall (auto-detects H vs V)
    Press number keys 1-12        ->  pick a specific pawn move action
    Z / X                         ->  toggle P1 / P2 shortest-path distance overlay
    Q / window close              ->  quit
"""
import argparse
import os
import sys
import time

import numpy as np
import pygame
import torch

import graphics
from game import (
    Quoridor, ACTION_SIZE, BOARD_SIZE, WALL_GRID, NUM_PAWN_ACTIONS,
    H_WALL_OFFSET, V_WALL_OFFSET, action_to_str, REPETITION_LIMIT,
)
from mcts import MCTS
from neural_net import PolicyValueNet, get_device


# ---------------------------------------------------------------------------
# UI sizing
# ---------------------------------------------------------------------------

CELL_SIZE     = 56
GAP           = 12                          # space for walls between cells
HEADER_HEIGHT = 64                          # header bar at top
SIDEBAR_WIDTH = 280
BOARD_PIXELS  = BOARD_SIZE * (CELL_SIZE + GAP)
WIDTH         = BOARD_PIXELS + SIDEBAR_WIDTH
HEIGHT        = HEADER_HEIGHT + BOARD_PIXELS + 16

# ---------------------------------------------------------------------------
# AI config
# ---------------------------------------------------------------------------

MODEL_PATH           = "model.pt"
MCTS_SIMS            = 1_000_000     # Quoridor nodes are heavier than Connect 4
                              # (per-node wall path checks), so keep this modest
                              # for a responsive GUI. Raise for stronger play.
INFERENCE_BATCH_SIZE = 1024
BOT_DELAY_MS         = 5
# Small prior-exploration floor at play time. A move with ~0 policy prior is
# never searched by PUCT, so without this the bot can fail to take obvious
# finishing/jump moves its (still-imperfect) policy under-weights. A modest
# floor lets MCTS find them. Lower toward 0 as the trained policy sharpens.
PRIOR_EXPLORE_EPS    = 0.15

# Forced centre opening (must match train.py's OPENING_MOVES). Both pawns are
# auto-advanced to the centre face-off before play begins, so the bot starts in
# the distribution it was trained on. Set to None to disable.
# CENTER_OPENING_MOVES = [0, 1, 0, 1, 0, 1]
CENTER_OPENING_MOVES = None

# Search to use at play time. Gumbel is the low-sim self-play search; at the
# high sim budget you use for play, PUCT is usually STRONGER (it can search any
# move and isn't capped to the top-GUMBEL_M actions, and it doesn't front-load
# Sequential Halving). Set USE_GUMBEL = True to match how training searches.
USE_GUMBEL = False
GUMBEL_M   = 32          # only used when USE_GUMBEL is True

# ---------------------------------------------------------------------------
# Pawn click -> action lookup
# ---------------------------------------------------------------------------
# Map (dr, dc) -> action index. dr is in BOARD coordinates (not screen!),
# so +dr means moving toward higher-row, which is P0's goal direction.
PAWN_DELTAS = {
    ( 1,  0):  0,  # N
    (-1,  0):  1,  # S
    ( 0,  1):  2,  # E
    ( 0, -1):  3,  # W
    ( 2,  0):  4,  # NN
    (-2,  0):  5,  # SS
    ( 0,  2):  6,  # EE
    ( 0, -2):  7,  # WW
    ( 1,  1):  8,  # NE
    ( 1, -1):  9,  # NW
    (-1,  1): 10,  # SE
    (-1, -1): 11,  # SW
}


def cell_to_action(game: Quoridor, target_r: int, target_c: int) -> int | None:
    """If clicking cell (tr, tc) corresponds to a legal pawn move, return that
    action index. Else None."""
    pawns = game.pawns()
    me_r  = int(pawns[game.current_player, 0])
    me_c  = int(pawns[game.current_player, 1])
    dr, dc = target_r - me_r, target_c - me_c
    a = PAWN_DELTAS.get((dr, dc))
    if a is None:
        return None
    valid = game.get_valid_moves()
    if not valid[a]:
        return None
    return a


def wall_to_action(kind: str, wr: int, wc: int) -> int:
    if kind == "h":
        return H_WALL_OFFSET + wr * WALL_GRID + wc
    return V_WALL_OFFSET + wr * WALL_GRID + wc


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_bot(device):
    net = PolicyValueNet().to(device)
    if os.path.exists(MODEL_PATH):
        net.load_state_dict(
            torch.load(MODEL_PATH, map_location=device, weights_only=True)
        )
        print(f"Loaded model from {MODEL_PATH}")
    else:
        print(f"No model at '{MODEL_PATH}' - bot plays from an untrained network.")
    net.eval()
    return net


def make_mcts(net):
    # dirichlet_eps=0 -> deterministic (also zeroes gumbel noise if USE_GUMBEL).
    # argmax of the returned policy = best move. prior_explore_eps lets the
    # search look at low-prior but critical moves (jumps, key walls).
    return MCTS(net, num_simulations=MCTS_SIMS, temperature=0.0,
                inference_batch_size=INFERENCE_BATCH_SIZE,
                dirichlet_eps=0.0,
                prior_explore_eps=PRIOR_EXPLORE_EPS,
                gumbel=USE_GUMBEL, gumbel_m=GUMBEL_M)


# ---------------------------------------------------------------------------
# Bot move
# ---------------------------------------------------------------------------

def get_bot_move(game: Quoridor, mcts: MCTS) -> tuple[int, dict]:
    t0 = time.time()
    policy, root = mcts.run(game)
    dt = time.time() - t0

    action = int(np.argmax(policy))

    total_visits = int(root.child_visits.sum()) if root.child_visits is not None else 0
    if total_visits > 0:
        # Average child Q-value, weighted by visits, gives us a root eval
        # from the *current player's* perspective. Sign-flip handled in MCTS.
        q_root = float(-(root.child_values).sum() / max(total_visits, 1))
    else:
        q_root = 0.0
    eval_for_p0 = q_root if game.current_player == 0 else -q_root

    return action, {
        "elapsed":      dt,
        "sims_per_sec": MCTS_SIMS / dt if dt > 0 else float("inf"),
        "eval_p0":      eval_for_p0,
    }


# ---------------------------------------------------------------------------
# Start screen
# ---------------------------------------------------------------------------

def start_screen(screen, font, font_big) -> tuple[int, int]:
    options = [
        "Human vs Human",
        "Human (red) vs Bot",
        "Bot vs Human (blue)",
        "Bot vs Bot",
    ]
    while True:
        screen.fill((240, 240, 240))
        title = font_big.render("Quoridor", True, (0, 0, 0))
        screen.blit(title, title.get_rect(center=(WIDTH // 2, 70)))

        rects = []
        for i, label in enumerate(options):
            r = pygame.Rect(WIDTH // 2 - 220, 160 + i * 80, 440, 60)
            rects.append(r)
            pygame.draw.rect(screen, (200, 200, 200), r, border_radius=8)
            pygame.draw.rect(screen, (120, 120, 120), r, 2, border_radius=8)
            ts = font.render(label, True, (0, 0, 0))
            screen.blit(ts, ts.get_rect(center=r.center))

        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                for i, r in enumerate(rects):
                    if r.collidepoint(event.pos):
                        human_player = 1 if i == 2 else 0
                        return i, human_player


# ---------------------------------------------------------------------------
# Console fallback
# ---------------------------------------------------------------------------

def console_main():
    device = get_device()
    print(f"Device: {device}")
    net  = load_bot(device)
    mcts = make_mcts(net)
    game = Quoridor()

    print("\nQuoridor - console mode")
    print("Action indices: 0-11 = pawn moves, 12-75 = h-walls, 76-139 = v-walls.")
    print("Type 'list' to see legal actions.\n")

    while not game.is_terminal():
        game.render()
        valid = game.get_valid_moves()
        legal_idx = np.where(valid > 0)[0]
        while True:
            try:
                s = input(f"P{game.current_player + 1} move (or 'list', 'q'): ").strip().lower()
            except EOFError:
                return
            if s in ("q", "quit", "exit"):
                return
            if s == "list":
                for a in legal_idx:
                    print(f"  {int(a):3d}: {action_to_str(int(a))}")
                continue
            try:
                a = int(s)
            except ValueError:
                print("Enter a number, 'list', or 'q'.")
                continue
            if a in legal_idx:
                game.make_move(a)
                break
            print(f"Action {a} is not legal.")
    game.render()
    w = game.check_winner()
    if w is None:
        print("Draw!")
    else:
        print(f"Player {w + 1} wins!")


# ---------------------------------------------------------------------------
# Main pygame loop
# ---------------------------------------------------------------------------

def main():
    pygame.init()
    screen   = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Quoridor - AlphaZero")
    font     = pygame.font.SysFont(None, 22)
    font_big = pygame.font.SysFont(None, 44)
    clock    = pygame.time.Clock()

    device = get_device()
    print(f"Device: {device}")
    net  = load_bot(device)
    mcts = make_mcts(net)

    while True:
        mode, human_player = start_screen(screen, font, font_big)

        game = Quoridor()
        status_lines: list[str] = []
        hover_cell = None
        hover_wall = None        # ("h"|"v", wr, wc)
        hover_wall_ok = False
        pos_counts: dict = {}    # threefold-repetition draw (no move cap here)
        rep_draw = [False]
        dist_overlay = None      # None / 0 (P1) / 1 (P2): distance overlay toggle

        def is_over() -> bool:
            return game.is_terminal() or rep_draw[0]

        def do_move(a: int) -> None:
            """Apply a move and update the repetition counter (walls are
            monotonic, so the counter resets when a wall is placed)."""
            game.make_move(int(a))
            if int(a) >= H_WALL_OFFSET:
                pos_counts.clear()
            pw = game.pawns()
            key = (int(pw[0, 0]), int(pw[0, 1]), int(pw[1, 0]), int(pw[1, 1]),
                   game.current_player)
            pos_counts[key] = pos_counts.get(key, 0) + 1
            if pos_counts[key] >= REPETITION_LIMIT:
                rep_draw[0] = True

        def bot_to_move() -> bool:
            if is_over():
                return False
            if mode == 3:
                return True
            if mode in (1, 2) and game.current_player != human_player:
                return True
            return False

        # Forced centre opening: auto-advance both pawns to the face-off so the
        # bot starts in its trained distribution (matches self-play).
        if CENTER_OPENING_MOVES:
            for a in CENTER_OPENING_MOVES:
                if game.is_terminal() or not game.get_valid_moves()[a]:
                    break
                do_move(a)
            status_lines = ["Centre opening played — your move."]

        running = True
        while running:
            clock.tick(60)

            # Render
            screen.fill(graphics.BG_COLOR)
            graphics.draw_board(
                screen, game, CELL_SIZE, GAP, HEADER_HEIGHT, HEIGHT, WIDTH)
            # Show legal-move highlights only for the human's turn
            if not bot_to_move() and not is_over():
                graphics.draw_legal_pawn_hints(
                    screen, game, CELL_SIZE, GAP, HEADER_HEIGHT, HEIGHT)
                if hover_wall is not None:
                    graphics.draw_wall_hover(
                        screen, hover_wall, CELL_SIZE, GAP, HEADER_HEIGHT,
                        HEIGHT, ok=hover_wall_ok)
            if dist_overlay is not None:
                graphics.draw_distance_overlay(
                    screen, game, font, CELL_SIZE, GAP, HEADER_HEIGHT, HEIGHT,
                    dist_overlay)

            # Top banner: whose turn
            cp = game.current_player
            banner = font_big.render(
                f"Player {cp + 1} to move", True,
                graphics.PAWN_COLORS[cp])
            screen.blit(banner, (16, 14))

            graphics.draw_sidebar(
                screen, game, font, font_big, CELL_SIZE, GAP, HEADER_HEIGHT,
                BOARD_PIXELS, WIDTH, HEIGHT, status_lines,
                wall_mode="auto (gap detects)")

            if is_over():
                w = game.check_winner()
                graphics.draw_win_message(
                    screen, font_big, WIDTH, HEIGHT,
                    w if w is not None else -1, mode, human_player)
            pygame.display.flip()

            # Bot's turn? Run MCTS.
            if bot_to_move() and not is_over():
                status_lines = [f"Bot (P{game.current_player + 1}) thinking..."]
                # Redraw with status
                screen.fill(graphics.BG_COLOR)
                graphics.draw_board(
                    screen, game, CELL_SIZE, GAP, HEADER_HEIGHT, HEIGHT, WIDTH)
                banner = font_big.render(
                    f"Bot (P{cp + 1}) thinking...", True,
                    graphics.PAWN_COLORS[cp])
                screen.blit(banner, (16, 14))
                graphics.draw_sidebar(
                    screen, game, font, font_big, CELL_SIZE, GAP, HEADER_HEIGHT,
                    BOARD_PIXELS, WIDTH, HEIGHT, status_lines,
                    wall_mode="-")
                pygame.display.flip()

                action, info = get_bot_move(game, mcts)
                print(f"Bot P{game.current_player + 1}: action {action} "
                      f"({action_to_str(action)})  "
                      f"[{info['elapsed']:.2f}s, "
                      f"{info['sims_per_sec']:.0f} sims/s, "
                      f"eval P1(red)={info['eval_p0']:+.3f}]")
                do_move(action)
                # Eval is ALWAYS from Player 1 (red)'s perspective:
                # +1 = red winning, -1 = blue (P2) winning. Same sign every move.
                status_lines = [
                    f"P{2 - game.current_player}: {action_to_str(action)}",
                    f"Time: {info['elapsed']:.2f}s",
                    f"Eval (P1=red): {info['eval_p0']:+.2f}  (+red / -blue)",
                ]
                if rep_draw[0]:
                    status_lines = ["Draw by repetition."]
                pygame.time.delay(BOT_DELAY_MS)
                pygame.event.clear()
                continue

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit(0)

                if is_over():
                    if event.type in (pygame.MOUSEBUTTONDOWN, pygame.KEYDOWN):
                        running = False
                    continue

                if event.type == pygame.MOUSEMOTION:
                    mx, my = event.pos
                    hover_cell = graphics.pick_cell(
                        mx, my, CELL_SIZE, GAP, HEADER_HEIGHT)
                    hover_wall = graphics.pick_wall(
                        mx, my, CELL_SIZE, GAP, HEADER_HEIGHT)
                    if hover_wall is not None:
                        kind, wr, wc = hover_wall
                        a = wall_to_action(kind, wr, wc)
                        hover_wall_ok = bool(game.get_valid_moves()[a])
                    else:
                        hover_wall_ok = False

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = event.pos
                    cell_hit = graphics.pick_cell(
                        mx, my, CELL_SIZE, GAP, HEADER_HEIGHT)
                    wall_hit = graphics.pick_wall(
                        mx, my, CELL_SIZE, GAP, HEADER_HEIGHT)
                    if cell_hit is not None:
                        a = cell_to_action(game, cell_hit[0], cell_hit[1])
                        if a is not None:
                            do_move(a)
                            status_lines = [f"Played: {action_to_str(a)}"]
                        else:
                            status_lines = ["That cell isn't a legal pawn move."]
                    elif wall_hit is not None:
                        kind, wr, wc = wall_hit
                        a = wall_to_action(kind, wr, wc)
                        if game.get_valid_moves()[a]:
                            do_move(a)
                            status_lines = [f"Played: {action_to_str(a)}"]
                        else:
                            status_lines = ["Illegal wall placement."]

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        pygame.quit()
                        sys.exit(0)
                    if event.key == pygame.K_z:        # toggle P1 distance overlay
                        dist_overlay = None if dist_overlay == 0 else 0
                        continue
                    if event.key == pygame.K_x:        # toggle P2 distance overlay
                        dist_overlay = None if dist_overlay == 1 else 1
                        continue
                    # 1-9 = pawn actions 0-8, 0 = action 9, minus = 10, equal = 11
                    keymap = {
                        pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2,
                        pygame.K_4: 3, pygame.K_5: 4, pygame.K_6: 5,
                        pygame.K_7: 6, pygame.K_8: 7, pygame.K_9: 8,
                        pygame.K_0: 9, pygame.K_MINUS: 10, pygame.K_EQUALS: 11,
                    }
                    if event.key in keymap:
                        a = keymap[event.key]
                        if game.get_valid_moves()[a]:
                            do_move(a)
                            status_lines = [f"Played: {action_to_str(a)}"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play Quoridor vs AlphaZero")
    parser.add_argument("--console", "-c", action="store_true",
                        help="Play in the text console instead of pygame")
    args = parser.parse_args()
    if args.console:
        console_main()
    else:
        main()
