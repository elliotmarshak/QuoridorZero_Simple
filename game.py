"""Python wrapper around the C++ Quoridor engine + mirror augmentation utils.

The heavy lifting (move generation, wall legality with path checks, encoding)
lives in quoridor_cpp. This module gives it a friendly Python face matching the
API used by play.py / graphics.py / mcts.py.
"""
import numpy as np
import quoridor_cpp as _c

ACTION_SIZE      = _c.ACTION_SIZE        # 140
BOARD_SIZE       = _c.BOARD_SIZE         # 9
WALL_GRID        = _c.WALL_GRID          # 8
NUM_PAWN_ACTIONS = _c.NUM_PAWN_ACTIONS   # 12
H_WALL_OFFSET    = _c.H_WALL_OFFSET      # 12
V_WALL_OFFSET    = _c.V_WALL_OFFSET      # 76
NUM_PLANES       = _c.NUM_PLANES         # 8 (incl. distance planes)
WALLS_PER_PLAYER = _c.WALLS_PER_PLAYER   # 10

REPETITION_LIMIT = 3   # a position seen this many times -> draw (shared by
                       # self-play, play.py, and the game viewer)

_PAWN_NAMES = ["N", "S", "E", "W", "NN", "SS", "EE", "WW",
               "NE", "NW", "SE", "SW"]


def action_to_str(a: int) -> str:
    a = int(a)
    if a < H_WALL_OFFSET:
        return f"pawn {_PAWN_NAMES[a]}"
    if a < V_WALL_OFFSET:
        idx = a - H_WALL_OFFSET
        return f"H-wall ({idx // WALL_GRID},{idx % WALL_GRID})"
    idx = a - V_WALL_OFFSET
    return f"V-wall ({idx // WALL_GRID},{idx % WALL_GRID})"


# ---------------------------------------------------------------------------
# Mirror augmentation (left-right reflection — an exact Quoridor symmetry).
# Columns flip (cell col c -> 8-c, wall col wc -> 7-wc); rows are unchanged so
# the goal directions are preserved. Pawn E<->W, NE<->NW, SE<->SW, EE<->WW.
# ---------------------------------------------------------------------------

def _build_mirror_perm() -> np.ndarray:
    perm = np.zeros(ACTION_SIZE, dtype=np.int64)
    # Pawn actions: N,S unchanged; E<->W; NN,SS unchanged; EE<->WW;
    # NE<->NW; SE<->SW.
    pawn = [0, 1, 3, 2, 4, 5, 7, 6, 9, 8, 11, 10]
    for a in range(NUM_PAWN_ACTIONS):
        perm[a] = pawn[a]
    for wr in range(WALL_GRID):
        for wc in range(WALL_GRID):
            perm[H_WALL_OFFSET + wr * WALL_GRID + wc] = \
                H_WALL_OFFSET + wr * WALL_GRID + (WALL_GRID - 1 - wc)
            perm[V_WALL_OFFSET + wr * WALL_GRID + wc] = \
                V_WALL_OFFSET + wr * WALL_GRID + (WALL_GRID - 1 - wc)
    return perm


MIRROR_ACTION_PERM: np.ndarray = _build_mirror_perm()


def _build_vflip_perm() -> np.ndarray:
    """Action permutation under a vertical (row) flip — used to canonicalise the
    policy target for P1 so it matches the canonically-encoded board."""
    perm = np.zeros(ACTION_SIZE, dtype=np.int64)
    pawn = [1, 0, 2, 3, 5, 4, 6, 7, 10, 11, 8, 9]   # N<->S, NN<->SS, NE<->SE, NW<->SW
    for a in range(NUM_PAWN_ACTIONS):
        perm[a] = pawn[a]
    for wr in range(WALL_GRID):
        for wc in range(WALL_GRID):
            perm[H_WALL_OFFSET + wr * WALL_GRID + wc] = \
                H_WALL_OFFSET + (WALL_GRID - 1 - wr) * WALL_GRID + wc
            perm[V_WALL_OFFSET + wr * WALL_GRID + wc] = \
                V_WALL_OFFSET + (WALL_GRID - 1 - wr) * WALL_GRID + wc
    return perm


VFLIP_ACTION_PERM: np.ndarray = _build_vflip_perm()


def mirror_board(board: np.ndarray) -> np.ndarray:
    """Mirror a single encoded board (NUM_PLANES, 9, 9) left-right.

    Pawn / broadcast planes flip the full 9-wide column axis (c -> 8-c).
    Wall planes only use columns 0..7 (the 8x8 lattice) and must flip as
    wc -> 7-wc, leaving column 8 empty.
    """
    out = np.zeros_like(board)
    cell_planes = [0, 1, 4, 5, 6, 7]
    for p in cell_planes:
        out[p] = board[p][:, ::-1]
    for p in (2, 3):  # h-walls, v-walls
        out[p, :, 0:WALL_GRID] = board[p][:, 0:WALL_GRID][:, ::-1]
    return np.ascontiguousarray(out)


def mirror_policy(policy: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(policy[MIRROR_ACTION_PERM])


def vflip_policy(policy: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(policy[VFLIP_ACTION_PERM])


def mirror_boards_batch(boards: np.ndarray) -> np.ndarray:
    out = np.zeros_like(boards)
    cell_planes = [0, 1, 4, 5, 6, 7]
    for p in cell_planes:
        out[:, p] = boards[:, p][:, :, ::-1]
    for p in (2, 3):
        out[:, p, :, 0:WALL_GRID] = boards[:, p][:, :, 0:WALL_GRID][:, :, ::-1]
    return np.ascontiguousarray(out)


def mirror_policies_batch(policies: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(policies[:, MIRROR_ACTION_PERM])


# ---------------------------------------------------------------------------
# Quoridor wrapper
# ---------------------------------------------------------------------------

class Quoridor:
    ACTION_SIZE = ACTION_SIZE

    def __init__(self, _state=None):
        self._state = _state if _state is not None else _c.State()

    @property
    def current_player(self) -> int:
        return self._state.current_player

    @property
    def move_count(self) -> int:
        return self._state.move_count

    @property
    def walls_left(self) -> np.ndarray:
        return self._state.walls_left()

    def pawns(self) -> np.ndarray:
        return self._state.pawns()

    def clone(self) -> "Quoridor":
        return Quoridor(self._state.clone())

    def get_valid_moves(self) -> np.ndarray:
        return self._state.legal_actions()

    # No board flip is applied, so canonical == absolute for both moves & board.
    def make_move(self, action: int) -> None:
        self._state.make_move(int(action))

    make_canonical_move = make_move

    def is_terminal(self) -> bool:
        return self._state.is_terminal()

    def check_winner(self):
        w = self._state.winner()
        return None if w == -1 else w

    def get_reward(self, player: int) -> int:
        return self._state.get_reward(int(player))

    def shortest_path(self, player: int) -> int:
        """Steps from `player`'s pawn to its goal row, through the walls."""
        return self._state.shortest_path(int(player))

    def get_canonical_board(self) -> np.ndarray:
        return self._state.encode()

    def render(self) -> None:
        pawns  = self.pawns()
        hw     = self._state.h_walls()
        vw     = self._state.v_walls()
        sym = {}
        sym[(int(pawns[0, 0]), int(pawns[0, 1]))] = "0"
        sym[(int(pawns[1, 0]), int(pawns[1, 1]))] = "1"
        print()
        for r in range(BOARD_SIZE - 1, -1, -1):
            # cell row
            cells = []
            for c in range(BOARD_SIZE):
                cells.append(sym.get((r, c), "."))
            row = " " + "   ".join(cells)
            # vertical wall markers between cells in this row
            chars = []
            for c in range(BOARD_SIZE):
                chars.append(" " + cells[c] + " ")
                if c < BOARD_SIZE - 1:
                    blocked = ((r <= 7 and vw[r, c]) or (r - 1 >= 0 and vw[r - 1, c]))
                    chars.append("|" if blocked else " ")
            print("".join(chars))
            # horizontal wall row beneath this cell row (between r and r-1)
            if r > 0:
                hchars = []
                for c in range(BOARD_SIZE):
                    blocked = ((c <= 7 and hw[r - 1, c]) or (c - 1 >= 0 and hw[r - 1, c - 1]))
                    hchars.append("---" if blocked else "   ")
                    if c < BOARD_SIZE - 1:
                        hchars.append(" ")
                print("".join(hchars))
        w = self.check_winner()
        if w is not None:
            print(f"Player {w} wins!")
        else:
            print(f"To move: P{self.current_player}  "
                  f"walls left: {self.walls_left.tolist()}")
        print()
