"""Pygame graphics for Quoridor.

Layout:
                                  +-----------+
   Each cell is CELL_SIZE px.     |           |
   The gap between cells where    | cell(r,c) |  GAP-px gap to the right /
   walls live is GAP px.          |           |  above for walls.
                                  +-----------+
                                       GAP

   row 0 is at the bottom of the screen (player 0 starts at row 0 and runs
   to row 8). The screen draws row 8 at the top.

Pawn move action layout (0..11):
   0 N (+r)  1 S (-r)  2 E (+c)  3 W (-c)
   4 NN      5 SS      6 EE      7 WW       (straight jumps)
   8 NE      9 NW     10 SE     11 SW       (L-shaped jumps)
"""

from __future__ import annotations

from collections import deque

import pygame

from game import (
    BOARD_SIZE, WALL_GRID,
    NUM_PAWN_ACTIONS, H_WALL_OFFSET, V_WALL_OFFSET,
)


# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

BG_COLOR        = (28, 28, 38)
BOARD_BG        = (210, 180, 140)    # tan board
CELL_COLOR      = (235, 210, 170)
CELL_LINE       = (140, 110, 70)
WALL_SLOT_EMPTY = (180, 150, 110)
WALL_COLOR      = (60,  40,  20)
WALL_HOVER      = (130, 100, 60)
WALL_BAD_HOVER  = (180, 60, 60)
PAWN_COLORS     = [(220, 60, 60),  (40, 80, 200)]  # P0 red, P1 blue
LEGAL_HINT      = (60, 200, 80, 110)  # green w/ alpha for legal pawn moves
SIDEBAR_BG      = (230, 230, 230)
TEXT_DARK       = (30, 30, 30)
TEXT_LIGHT      = (240, 240, 240)


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def cell_top_left(r: int, c: int, cell: int, gap: int, header_h: int,
                  total_h: int) -> tuple[int, int]:
    """Pixel top-left of cell (r, c). row 0 is drawn at the BOTTOM."""
    screen_r = BOARD_SIZE - 1 - r
    x = c * (cell + gap) + gap // 2
    y = header_h + screen_r * (cell + gap) + gap // 2
    return x, y


def cell_center(r: int, c: int, cell: int, gap: int, header_h: int,
                total_h: int) -> tuple[int, int]:
    x, y = cell_top_left(r, c, cell, gap, header_h, total_h)
    return x + cell // 2, y + cell // 2


def pick_cell(mx: int, my: int, cell: int, gap: int,
              header_h: int) -> tuple[int, int] | None:
    """Return (r, c) of cell under cursor or None."""
    if my < header_h:
        return None
    pitch = cell + gap
    col_total = BOARD_SIZE * pitch
    if mx < 0 or mx >= col_total:
        return None
    if my >= header_h + BOARD_SIZE * pitch:
        return None

    cx_in = mx
    cy_in = my - header_h
    c = cx_in // pitch
    sr = cy_in // pitch
    # Reject hits in the gap region (the wall slots)
    if cx_in - c * pitch < gap // 2 or cx_in - c * pitch >= gap // 2 + cell:
        return None
    if cy_in - sr * pitch < gap // 2 or cy_in - sr * pitch >= gap // 2 + cell:
        return None
    if not (0 <= c < BOARD_SIZE and 0 <= sr < BOARD_SIZE):
        return None
    r = BOARD_SIZE - 1 - sr
    return r, c


def pick_wall(mx: int, my: int, cell: int, gap: int,
              header_h: int) -> tuple[str, int, int] | None:
    """Return ('h'|'v', wall_row, wall_col) under cursor or None.

    Wall coordinate (wr, wc) is on the 8x8 lattice. An H wall at (wr, wc)
    sits horizontally between cell rows wr and wr+1, spanning cell columns
    wc and wc+1. A V wall at (wr, wc) sits vertically between cell columns
    wc and wc+1, spanning cell rows wr and wr+1.
    """
    pitch = cell + gap
    cx_in = mx
    cy_in = my - header_h
    if cx_in < 0 or cy_in < 0: return None
    if cx_in >= BOARD_SIZE * pitch or cy_in >= BOARD_SIZE * pitch: return None

    # Subtract the leading half-gap to get coordinates inside a tiled (cell+gap)
    # pattern where each tile is cell px of "cell" followed by gap px of "gap".
    xi = cx_in - gap // 2
    yi = cy_in - gap // 2
    if xi < 0 or yi < 0: return None

    x_tile = xi % pitch                       # 0..pitch-1
    y_tile = yi % pitch
    x_idx  = xi // pitch                      # cell index for column tile
    y_idx  = yi // pitch                      # cell index for row tile (screen)

    in_x_cell = x_tile < cell                 # otherwise in the gap to the right
    in_y_cell = y_tile < cell                 # otherwise in the gap below

    # H wall: we're horizontally inside a cell column AND vertically in a gap.
    # V wall: we're vertically inside a cell row AND horizontally in a gap.
    if in_x_cell and not in_y_cell:
        # Horizontal gap below screen cell y_idx. That gap is between screen
        # rows y_idx and y_idx+1, which are board rows
        # (BOARD_SIZE-1-y_idx) and (BOARD_SIZE-2-y_idx). The wall row in
        # board coords is the lower of the two, = BOARD_SIZE-2-y_idx.
        wr = BOARD_SIZE - 2 - y_idx
        if wr < 0 or wr >= WALL_GRID: return None
        # Wall column: a horizontal wall spans cells (wc, wc+1). Click in left
        # half of cell snaps to wc = x_idx - 1 (the wall to the left);
        # click in right half snaps to wc = x_idx (wall to the right).
        # At the very-edge cells, clamp to nearest valid wc.
        wc = x_idx - 1 if x_tile < cell // 2 else x_idx
        wc = max(0, min(WALL_GRID - 1, wc))
        return ("h", wr, wc)

    if in_y_cell and not in_x_cell:
        wc = x_idx
        if wc < 0 or wc >= WALL_GRID: return None
        # Vertical wall spans cell rows (wr, wr+1). Click in upper half (lower
        # screen y) maps to wr = (BOARD_SIZE - 1 - y_idx). In lower half maps
        # to wr = (BOARD_SIZE - 2 - y_idx). Clamp at edges.
        if y_tile < cell // 2:
            # Upper half of screen cell -> the wall above (in board coords,
            # the wall between board rows y_idx+(?) and (?)). Easier: use the
            # screen pair (y_idx-1, y_idx).
            screen_pair_top = y_idx - 1
        else:
            screen_pair_top = y_idx
        screen_pair_top = max(0, min(BOARD_SIZE - 2, screen_pair_top))
        # board wall_row = (BOARD_SIZE - 2 - screen_pair_top)
        wr = BOARD_SIZE - 2 - screen_pair_top
        return ("v", wr, wc)

    # Either fully inside a cell (handled by pick_cell) or in a corner gap.
    return None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_board(screen, game, cell: int, gap: int, header_h: int, total_h: int,
               total_w: int):
    """Draw the board background, cells, walls, pawns."""
    # Background slab covering all board area
    board_px = BOARD_SIZE * (cell + gap)
    pygame.draw.rect(screen, BOARD_BG,
                     pygame.Rect(0, header_h, board_px, board_px))

    # Cells
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            x, y = cell_top_left(r, c, cell, gap, header_h, total_h)
            pygame.draw.rect(screen, CELL_COLOR,
                             pygame.Rect(x, y, cell, cell), border_radius=6)

    # Walls
    h_walls = game._state.h_walls()      # (8, 8) int 0/1
    v_walls = game._state.v_walls()
    for wr in range(WALL_GRID):
        for wc in range(WALL_GRID):
            if h_walls[wr, wc]:
                _draw_h_wall(screen, wr, wc, cell, gap, header_h, total_h)
            if v_walls[wr, wc]:
                _draw_v_wall(screen, wr, wc, cell, gap, header_h, total_h)

    # Pawns
    pawns = game.pawns()                 # (2, 2) int
    for p in range(2):
        pr, pc = int(pawns[p, 0]), int(pawns[p, 1])
        cx, cy = cell_center(pr, pc, cell, gap, header_h, total_h)
        pygame.draw.circle(screen, PAWN_COLORS[p], (cx, cy), cell // 3)
        pygame.draw.circle(screen, (20, 20, 20),    (cx, cy), cell // 3, 2)


def _h_wall_rect(wr: int, wc: int, cell: int, gap: int, header_h: int,
                 total_h: int) -> pygame.Rect:
    """Pixel rect for the horizontal wall at lattice (wr, wc).

    H wall is between board rows wr and wr+1, spanning cells (wr, wc)
    and (wr, wc+1) horizontally."""
    # The gap on screen lies above board row wr (= below board row wr+1).
    # Board row wr's screen row is BOARD_SIZE - 1 - wr. The gap *above* that
    # screen row corresponds to the wall.
    pitch = cell + gap
    screen_row_low = BOARD_SIZE - 1 - wr        # screen row of board row wr
    # Gap above this screen row (closer to top of screen)
    y = header_h + screen_row_low * pitch - gap // 2
    x = wc * pitch + gap // 2
    # Spans 2 cells + 1 gap
    return pygame.Rect(x, y, 2 * cell + gap, gap)


def _v_wall_rect(wr: int, wc: int, cell: int, gap: int, header_h: int,
                 total_h: int) -> pygame.Rect:
    """Pixel rect for the vertical wall at lattice (wr, wc).

    V wall is between board cols wc and wc+1, spanning cells (wr, wc) and
    (wr+1, wc) vertically."""
    pitch = cell + gap
    # Wall spans board rows wr and wr+1, i.e. screen rows
    # BOARD_SIZE-1-(wr+1) (top) and BOARD_SIZE-1-wr (bottom).
    screen_top = BOARD_SIZE - 2 - wr
    y = header_h + screen_top * pitch + gap // 2
    # Gap to the right of board column wc:
    x = (wc + 1) * pitch - gap // 2
    return pygame.Rect(x, y, gap, 2 * cell + gap)


def _draw_h_wall(screen, wr, wc, cell, gap, header_h, total_h,
                 color=WALL_COLOR):
    rect = _h_wall_rect(wr, wc, cell, gap, header_h, total_h)
    pygame.draw.rect(screen, color, rect, border_radius=3)


def _draw_v_wall(screen, wr, wc, cell, gap, header_h, total_h,
                 color=WALL_COLOR):
    rect = _v_wall_rect(wr, wc, cell, gap, header_h, total_h)
    pygame.draw.rect(screen, color, rect, border_radius=3)


def draw_wall_hover(screen, hover, cell, gap, header_h, total_h, ok: bool):
    if hover is None:
        return
    kind, wr, wc = hover
    color = WALL_HOVER if ok else WALL_BAD_HOVER
    if kind == "h":
        _draw_h_wall(screen, wr, wc, cell, gap, header_h, total_h, color=color)
    else:
        _draw_v_wall(screen, wr, wc, cell, gap, header_h, total_h, color=color)


def draw_legal_pawn_hints(screen, game, cell, gap, header_h, total_h):
    """Highlight cells the current player can step to."""
    valid = game.get_valid_moves()
    me_r  = int(game.pawns()[game.current_player, 0])
    me_c  = int(game.pawns()[game.current_player, 1])

    # Direction deltas matching the C++ engine's NUM_PAWN_ACTIONS layout.
    DELTAS = [
        ( 1,  0), (-1,  0), ( 0,  1), ( 0, -1),
        ( 2,  0), (-2,  0), ( 0,  2), ( 0, -2),
        ( 1,  1), ( 1, -1), (-1,  1), (-1, -1),
    ]
    for a in range(NUM_PAWN_ACTIONS):
        if not valid[a]:
            continue
        dr, dc = DELTAS[a]
        tr, tc = me_r + dr, me_c + dc
        if not (0 <= tr < BOARD_SIZE and 0 <= tc < BOARD_SIZE):
            continue
        x, y = cell_top_left(tr, tc, cell, gap, header_h, total_h)
        surf = pygame.Surface((cell, cell), pygame.SRCALPHA)
        surf.fill(LEGAL_HINT)
        screen.blit(surf, (x, y))


def draw_sidebar(screen, game, font, font_big, cell, gap, header_h,
                 board_px, total_w, total_h, status_lines, wall_mode: str):
    sx = board_px
    sw = total_w - sx
    pygame.draw.rect(screen, SIDEBAR_BG, pygame.Rect(sx, 0, sw, total_h))

    title = font_big.render("Quoridor", True, TEXT_DARK)
    screen.blit(title, (sx + 16, 16))

    # Player info
    cp = game.current_player
    walls = game.walls_left
    for p, label, base in ((0, "P1 (red)", PAWN_COLORS[0]),
                            (1, "P2 (blue)", PAWN_COLORS[1])):
        color = base if p == cp else (120, 120, 120)
        screen.blit(font.render(label, True, color), (sx + 16, 90 + p * 30))
        screen.blit(font.render(f"walls left: {int(walls[p])}", True, TEXT_DARK),
                    (sx + 150, 90 + p * 30))

    # Controls
    y = 170
    for txt in ("Click cell = move pawn.",
                "Click between cells = wall.",
                "Z: show P1 distances",
                "X: show P2 distances"):
        screen.blit(font.render(txt, True, (80, 80, 80)), (sx + 16, y))
        y += 26

    # Status / bot info
    y += 40
    for line in status_lines:
        screen.blit(font.render(line, True, TEXT_DARK), (sx + 16, y))
        y += 24


def distance_field(game, player: int):
    """Per-cell shortest-path distance to `player`'s goal row, through the walls
    (multi-source BFS from the goal row; pawns don't block). 999 = unreachable.
    player 0 (P1, red) -> goal row 8; player 1 (P2, blue) -> goal row 0."""
    hw = game._state.h_walls()
    vw = game._state.v_walls()
    goal = BOARD_SIZE - 1 if player == 0 else 0
    INF = 999
    dist = [[INF] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    q = deque()
    for c in range(BOARD_SIZE):
        dist[goal][c] = 0
        q.append((goal, c))

    def blocked(r, c, d):
        if d == 0:   # N: edge between rows r and r+1
            return (c <= 7 and hw[r, c]) or (c - 1 >= 0 and hw[r, c - 1])
        if d == 1:   # S
            return (c <= 7 and hw[r - 1, c]) or (c - 1 >= 0 and hw[r - 1, c - 1])
        if d == 2:   # E
            return (r <= 7 and vw[r, c]) or (r - 1 >= 0 and vw[r - 1, c])
        # W
        return (r <= 7 and vw[r, c - 1]) or (r - 1 >= 0 and vw[r - 1, c - 1])

    DR = (1, -1, 0, 0)
    DC = (0, 0, 1, -1)
    while q:
        r, c = q.popleft()
        for d in range(4):
            nr, nc = r + DR[d], c + DC[d]
            if (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE
                    and not blocked(r, c, d) and dist[nr][nc] == INF):
                dist[nr][nc] = dist[r][c] + 1
                q.append((nr, nc))
    return dist


def draw_distance_overlay(screen, game, font, cell, gap, header_h, total_h,
                          player):
    """Overlay each cell with its shortest-path distance to `player`'s goal."""
    dist = distance_field(game, player)
    color = PAWN_COLORS[player]
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            d = dist[r][c]
            if d >= 999:
                continue
            cx, cy = cell_center(r, c, cell, gap, header_h, total_h)
            txt = font.render(str(d), True, color)
            screen.blit(txt, txt.get_rect(center=(cx, cy)))


def draw_win_message(screen, font_big, total_w, total_h, winner, mode,
                     human_player):
    if winner is None:
        return
    overlay = pygame.Surface((total_w, total_h), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 180))
    screen.blit(overlay, (0, 0))

    if winner == -1:
        msg = "Draw!"
    elif mode == 0:
        msg = f"Player {winner + 1} wins!"
    elif mode in (1, 2):
        msg = "You win!" if winner == human_player else "Bot wins!"
    else:
        msg = f"Bot {winner + 1} wins!"

    txt = font_big.render(msg, True, (255, 215, 80))
    screen.blit(txt, txt.get_rect(center=(total_w // 2, total_h // 2 - 20)))

    hint = font_big.render("Click to return to menu", True, (220, 220, 220))
    screen.blit(hint, hint.get_rect(center=(total_w // 2, total_h // 2 + 50)))
