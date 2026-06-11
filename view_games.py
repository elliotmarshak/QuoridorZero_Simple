"""Replay viewer for the recorded self-play games (replay.bin).

    python view_games.py                 # view replay.bin
    python view_games.py --file replay.bin --last 2000

This reads the SAME file the training replay buffer uses (replay.py). Boards
are reconstructed by replaying each game's move list through the engine.

The right panel also shows, for the displayed position, the stored MCTS policy
(top moves) and the network's current value (loaded from model.pt if present).

Controls:
    Right / Left      step one ply forward / back
    Up / Down         next / previous game (most recent first)
    Home / End        jump to start / end of the game
    Space             autoplay on/off
    G                 jump to a random game
    Q / Esc           quit
"""
import argparse
import os
import sys

import numpy as np
import pygame
import torch

import graphics
from game import (Quoridor, action_to_str, ACTION_SIZE, BOARD_SIZE,
                 H_WALL_OFFSET, REPETITION_LIMIT)
from neural_net import PolicyValueNet, get_device
from replay import read_games_for_viewer, read_policies

CELL_SIZE     = 56
GAP           = 12
HEADER_HEIGHT = 56
SIDEBAR_WIDTH = 360
BOARD_PIXELS  = BOARD_SIZE * (CELL_SIZE + GAP)
WIDTH         = BOARD_PIXELS + SIDEBAR_WIDTH
HEIGHT        = HEADER_HEIGHT + BOARD_PIXELS + 16

MODEL_PATH  = "model.pt"
TOP_N       = 5
AUTOPLAY_MS = 250


def load_net(device):
    """Load model.pt for position evaluation, or None if unavailable."""
    if not os.path.exists(MODEL_PATH):
        print(f"No {MODEL_PATH} — the viewer will show policy but no net value.")
        return None
    net = PolicyValueNet().to(device)
    net.load_state_dict(torch.load(MODEL_PATH, map_location=device,
                                   weights_only=True))
    net.eval()
    print(f"Loaded {MODEL_PATH} for position eval.")
    return net


def eval_value(net, state, device):
    """Net's scalar value of `state`, from the side-to-move's perspective."""
    enc = state.get_canonical_board()
    t = torch.from_numpy(enc).unsqueeze(0).to(device)
    with torch.no_grad():
        _, value = net(t)
    return float(value.item())


def top_policy_moves(policy, k=TOP_N):
    """Top-k (action, prob) from a stored policy vector, descending."""
    idx = np.argsort(policy)[::-1][:k]
    return [(int(a), float(policy[a])) for a in idx if policy[a] > 0.0]


def load_games(path, last):
    try:
        games = read_games_for_viewer(path, last)
    except FileNotFoundError:
        print(f"No replay buffer at '{path}'. Run training first (it writes replay.bin).")
        sys.exit(1)
    if not games:
        print(f"'{path}' has no readable games yet.")
        sys.exit(1)
    return games


def reconstruct(moves, ply):
    g = Quoridor()
    for a in moves[:ply]:
        if g.is_terminal():
            break
        g.make_move(int(a))
    return g


def draw_cause(game):
    """For a drawn game (winner == -1), reconstruct WHY: 'repetition' or
    'move cap'. A self-play game ends at the first threefold, so if any
    threefold occurs in the replay the draw was a repetition; otherwise the
    move cap was hit. Cached on the game dict."""
    if "cause" in game:
        return game["cause"]
    if game.get("winner", -1) != -1:
        game["cause"] = None
        return None
    st = Quoridor()
    pos = {}
    cause = "move cap"
    for a in game["moves"]:
        st.make_move(int(a))
        if int(a) >= H_WALL_OFFSET:      # walls monotonic -> reset counter
            pos.clear()
        pw = st.pawns()
        key = (int(pw[0, 0]), int(pw[0, 1]), int(pw[1, 0]), int(pw[1, 1]),
               st.current_player)
        pos[key] = pos.get(key, 0) + 1
        if pos[key] >= REPETITION_LIMIT:
            cause = "repetition"
            break
    game["cause"] = cause
    return cause


def main():
    ap = argparse.ArgumentParser(description="Replay recorded Quoridor self-play games")
    ap.add_argument("--file", default="replay.bin")
    ap.add_argument("--last", type=int, default=5000,
                    help="load only the most recent N games")
    args = ap.parse_args()

    games = load_games(args.file, args.last)

    device = get_device()
    net = load_net(device)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("QuoridorZero — game viewer")
    font     = pygame.font.SysFont(None, 24)
    mono     = pygame.font.SysFont("couriernew", 20)
    font_big = pygame.font.SysFont(None, 40)
    clock = pygame.time.Clock()
    pygame.key.set_repeat(250, 40)   # hold a key (e.g. <- / ->) to repeat

    gi = len(games) - 1     # start on the most recent game
    ply = 0
    autoplay = False
    last_step = 0
    rng = __import__("random").Random(0)

    # Cache the (policy, value) for the displayed position; recompute only when
    # the game/ply changes (not every frame) so the net forward isn't spammed.
    eval_key = None
    cur_top = None        # [(action, prob)] from the stored MCTS policy
    cur_value = None      # net scalar value (side-to-move perspective)

    def clamp_game():
        nonlocal gi, ply
        gi = max(0, min(len(games) - 1, gi))
        ply = 0

    running = True
    while running:
        clock.tick(60)
        game = games[gi]
        moves = game["moves"]
        total = len(moves)
        ply = max(0, min(total, ply))

        now = pygame.time.get_ticks()
        if autoplay and now - last_step >= AUTOPLAY_MS:
            last_step = now
            if ply < total:
                ply += 1
            else:
                autoplay = False

        state = reconstruct(moves, ply)

        # Recompute the stored policy + net value only when the position changes.
        if eval_key != (gi, ply):
            eval_key = (gi, ply)
            if "policies" not in game:
                game["policies"] = read_policies(args.file, game["pol_off"],
                                                 game["plies"])
            cur_top = (top_policy_moves(game["policies"][ply])
                       if ply < total else None)
            cur_value = (eval_value(net, state, device)
                         if net is not None and not state.is_terminal() else None)

        # --- draw ---
        screen.fill(graphics.BG_COLOR)
        graphics.draw_board(screen, state, CELL_SIZE, GAP, HEADER_HEIGHT,
                            HEIGHT, WIDTH)

        banner = font_big.render(f"Game {gi + 1}/{len(games)}", True,
                                 (235, 235, 235))
        screen.blit(banner, (16, 12))

        sx = BOARD_PIXELS + 16
        pygame.draw.rect(screen, (235, 235, 235),
                         pygame.Rect(BOARD_PIXELS, 0, SIDEBAR_WIDTH, HEIGHT))
        winner = game.get("winner", -1)
        wtxt = (f"draw ({draw_cause(game)})" if winner == -1
                else f"Player {winner} (P{winner})")
        last_a = moves[ply - 1] if ply > 0 else None
        lines = [
            (f"iteration:  {game.get('iter', '?')}", (30, 30, 30)),
            (f"result:     {wtxt}", (30, 30, 30)),
            (f"ply:        {ply}/{total}", (30, 30, 30)),
            (f"to move:    P{state.current_player}", graphics.PAWN_COLORS[state.current_player]),
            (f"walls P0/P1: {int(state.walls_left[0])} / {int(state.walls_left[1])}", (30, 30, 30)),
            (f"last move:  {action_to_str(last_a) if last_a is not None else '-'}", (30, 30, 30)),
            (f"autoplay:   {'ON' if autoplay else 'off'}", (30, 100, 30) if autoplay else (120, 120, 120)),
        ]
        y = 70
        for txt, col in lines:
            screen.blit(font.render(txt, True, col), (sx, y))
            y += 30

        # net value of the displayed position (side-to-move perspective)
        y += 8
        cp = state.current_player
        if net is None:
            vtxt = "value:  (no model.pt)"
        elif cur_value is None:
            vtxt = "value:  - (terminal)"
        else:
            vtxt = f"value (P{cp} to move): {cur_value:+.2f}"
        screen.blit(font.render(vtxt, True, (20, 20, 20)), (sx, y))
        y += 32

        # stored MCTS policy (top moves) for this position
        screen.blit(font.render("policy (MCTS) — top moves:", True,
                                (60, 60, 60)), (sx, y))
        y += 26
        if cur_top:
            for a, p in cur_top:
                line = f"{action_to_str(a):<12}{100 * p:4.0f}%"
                screen.blit(mono.render(line, True, (20, 20, 20)), (sx, y))
                y += 22
        else:
            screen.blit(font.render("(game over)", True, (120, 120, 120)),
                        (sx, y))
            y += 24

        help_lines = [
            "<- / ->   step ply",
            "Up / Dn   prev / next game",
            "Home/End  start / end",
            "Space     autoplay",
            "G         random game",
            "Q / Esc   quit",
        ]
        y = HEIGHT - 30 * len(help_lines) - 16
        for txt in help_lines:
            screen.blit(font.render(txt, True, (90, 90, 90)), (sx, y))
            y += 30

        pygame.display.flip()

        # --- input ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_RIGHT:
                    ply = min(total, ply + 1); autoplay = False
                elif event.key == pygame.K_LEFT:
                    ply = max(0, ply - 1); autoplay = False
                elif event.key == pygame.K_UP:
                    gi += 1; clamp_game()
                elif event.key == pygame.K_DOWN:
                    gi -= 1; clamp_game()
                elif event.key == pygame.K_HOME:
                    ply = 0
                elif event.key == pygame.K_END:
                    ply = total
                elif event.key == pygame.K_g:
                    gi = rng.randrange(len(games)); ply = 0
                elif event.key == pygame.K_SPACE:
                    autoplay = not autoplay
                    last_step = pygame.time.get_ticks()
                    if autoplay and ply >= total:
                        ply = 0

    pygame.quit()


if __name__ == "__main__":
    main()
