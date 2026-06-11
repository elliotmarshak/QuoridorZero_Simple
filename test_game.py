"""Rule + encoding tests for the Quoridor engine.

The risky parts of Quoridor are (1) jumps and (2) wall legality with the
"both players must keep a path to goal" constraint. We test jumps with
hand-built positions and cross-check wall legality against an INDEPENDENT
Python BFS over many random positions. Mirror symmetry is verified by replaying
mirrored move sequences and comparing encodings.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

import quoridor_cpp as _c
from game import (
    Quoridor, ACTION_SIZE, BOARD_SIZE, WALL_GRID, NUM_PLANES,
    H_WALL_OFFSET, V_WALL_OFFSET, NUM_PAWN_ACTIONS,
    MIRROR_ACTION_PERM, mirror_board, mirror_policy,
    mirror_boards_batch, mirror_policies_batch,
    VFLIP_ACTION_PERM,
)

Z = WALL_GRID  # 8


def legal_set(g) -> set:
    return set(int(i) for i in np.where(g.get_valid_moves() > 0)[0])


def state(**kw):
    return Quoridor(_state=_c.make_state_for_testing(**kw))


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

def test_initial_state():
    g = Quoridor()
    assert g.current_player == 0
    assert g.move_count == 0
    assert not g.is_terminal()
    assert g.check_winner() is None
    assert g.pawns().tolist() == [[0, 4], [8, 4]]
    assert g.walls_left.tolist() == [10, 10]


def test_initial_legal_moves():
    g = Quoridor()
    legal = legal_set(g)
    # P0 at (0,4): N, E, W legal; S off board.
    assert 0 in legal and 2 in legal and 3 in legal
    assert 1 not in legal
    # All 128 wall slots legal on an empty board.
    n_walls = sum(1 for a in legal if a >= H_WALL_OFFSET)
    assert n_walls == 128, n_walls


def test_move_switches_player():
    g = Quoridor()
    g.make_move(0)
    assert g.current_player == 1
    g.make_move(1)
    assert g.current_player == 0


def test_pawn_step_moves():
    g = Quoridor()
    g.make_move(0)   # P0 N -> (1,4)
    assert g.pawns()[0].tolist() == [1, 4]
    g.make_move(3)   # P1 W -> (8,3)
    assert g.pawns()[1].tolist() == [8, 3]


# ---------------------------------------------------------------------------
# Winning
# ---------------------------------------------------------------------------

def test_p0_wins_reaching_top():
    g = state(p0r=7, p0c=4, p1r=2, p1c=0, current=0)
    g.make_move(0)   # N -> row 8
    assert g.is_terminal()
    assert g.check_winner() == 0
    assert g.get_reward(0) == 1 and g.get_reward(1) == -1


def test_p1_wins_reaching_bottom():
    g = state(p0r=6, p0c=0, p1r=1, p1c=4, current=1)
    g.make_move(1)   # S -> row 0
    assert g.is_terminal()
    assert g.check_winner() == 1


# ---------------------------------------------------------------------------
# Walls
# ---------------------------------------------------------------------------

def test_wall_decrements_count():
    g = Quoridor()
    g.make_move(H_WALL_OFFSET + 0)   # H wall at (0,0)
    assert g.walls_left.tolist() == [9, 10]
    hw = g._state.h_walls()
    assert hw[0, 0] == 1


def test_no_walls_when_exhausted():
    g = state(w0=0, w1=10, current=0)
    legal = legal_set(g)
    assert all(a < H_WALL_OFFSET for a in legal), "no walls when P0 has none"


def test_wall_overlap_rejected():
    h = np.zeros((Z, Z), dtype=np.int32)
    h[3, 3] = 1
    g = state(current=0, h=h)
    legal = legal_set(g)
    # Same slot and the two horizontally-adjacent slots overlap -> illegal.
    assert (H_WALL_OFFSET + 3 * Z + 3) not in legal
    assert (H_WALL_OFFSET + 3 * Z + 2) not in legal
    assert (H_WALL_OFFSET + 3 * Z + 4) not in legal
    # A non-adjacent slot in the same row is fine.
    assert (H_WALL_OFFSET + 3 * Z + 5) in legal
    # The crossing vertical wall at the same centre is illegal.
    assert (V_WALL_OFFSET + 3 * Z + 3) not in legal


def test_v_wall_overlap_rejected():
    v = np.zeros((Z, Z), dtype=np.int32)
    v[3, 3] = 1
    g = state(current=0, v=v)
    legal = legal_set(g)
    assert (V_WALL_OFFSET + 3 * Z + 3) not in legal
    assert (V_WALL_OFFSET + 2 * Z + 3) not in legal
    assert (V_WALL_OFFSET + 4 * Z + 3) not in legal
    assert (V_WALL_OFFSET + 3 * Z + 5) in legal   # different column, fine
    assert (H_WALL_OFFSET + 3 * Z + 3) not in legal  # crossing


# ---------------------------------------------------------------------------
# Jumps
# ---------------------------------------------------------------------------

def test_straight_jump():
    g = state(p0r=4, p0c=4, p1r=5, p1c=4, current=0)
    legal = legal_set(g)
    assert 0 not in legal          # cannot step onto opponent
    assert 4 in legal              # NN straight jump
    assert 2 in legal and 3 in legal
    g.make_move(4)
    assert g.pawns()[0].tolist() == [6, 4]


def test_diagonal_jump_when_wall_behind():
    h = np.zeros((Z, Z), dtype=np.int32)
    h[5, 4] = 1                    # wall blocks N out of (5,4)
    g = state(p0r=4, p0c=4, p1r=5, p1c=4, current=0, h=h)
    legal = legal_set(g)
    assert 0 not in legal          # onto opponent
    assert 4 not in legal          # straight jump blocked by wall
    assert 8 in legal              # NE diagonal
    assert 9 in legal              # NW diagonal


def test_diagonal_jump_at_board_edge():
    g = state(p0r=7, p0c=4, p1r=8, p1c=4, current=0)
    legal = legal_set(g)
    assert 4 not in legal          # straight jump off the board
    assert 8 in legal and 9 in legal


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def test_encoding_shape_dtype():
    g = Quoridor()
    enc = g.get_canonical_board()
    assert enc.shape == (NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    assert enc.dtype == np.float32


def test_encoding_planes():
    g = Quoridor()                  # current = P0 (races up, no flip)
    enc = g.get_canonical_board()
    assert enc.shape[0] == 8        # 6 base + 2 distance planes
    assert enc[0, 0, 4] == 1.0      # my pawn (P0 at row 0)
    assert enc[1, 8, 4] == 1.0      # opponent pawn (P1 at row 8)
    assert np.isclose(enc[4].mean(), 1.0)   # my walls 10/10
    assert np.isclose(enc[5].mean(), 1.0)
    g.make_move(0)                  # P0 -> (1,4); now current = P1 (rows flip)
    enc = g.get_canonical_board()
    # P1 is the mover: canonicalised to the bottom, racing up.
    assert enc[0, 0, 4] == 1.0      # me = P1, abs row 8 -> canon row 0
    assert enc[1, 7, 4] == 1.0      # opp = P0, abs row 1 -> canon row 7


def test_distance_planes():
    g = Quoridor()                  # empty board, P0 to move
    enc = g.get_canonical_board()
    # Plane 6 = distance to MY goal (canonical top, row 8). At the goal row it's
    # 0; from the bottom it's 8 steps -> 8/16 = 0.5.
    assert np.isclose(enc[6, 8, 4], 0.0)
    assert np.isclose(enc[6, 0, 4], 8.0 / 16.0)
    # Plane 7 = distance to OPPONENT's goal (bottom, row 0).
    assert np.isclose(enc[7, 0, 4], 0.0)
    assert np.isclose(enc[7, 8, 4], 8.0 / 16.0)
    # My distance field at my own pawn cell == my shortest_path / 16.
    assert np.isclose(enc[6, 0, 4], g.shortest_path(0) / 16.0)


def test_vflip_perm_involution():
    for a in range(ACTION_SIZE):
        assert VFLIP_ACTION_PERM[VFLIP_ACTION_PERM[a]] == a


def test_vflip_perm_specific():
    assert VFLIP_ACTION_PERM[0] == 1     # N <-> S
    assert VFLIP_ACTION_PERM[2] == 2     # E unchanged
    assert VFLIP_ACTION_PERM[8] == 10    # NE <-> SE
    assert VFLIP_ACTION_PERM[9] == 11    # NW <-> SW
    # H wall (2,1) -> (5,1)
    assert VFLIP_ACTION_PERM[H_WALL_OFFSET + 2 * Z + 1] == H_WALL_OFFSET + 5 * Z + 1


def test_canonical_equivalence():
    # A P1-to-move position and its vertical-flip+swap image (P0 to move) must
    # produce the SAME canonical encoding.
    h = np.zeros((Z, Z), np.int32); h[2, 1] = 1
    v = np.zeros((Z, Z), np.int32); v[4, 4] = 1
    S = state(p0r=2, p0c=3, p1r=6, p1c=5, w0=8, w1=7, current=1, h=h, v=v)

    h2 = np.zeros((Z, Z), np.int32); h2[7 - 2, 1] = 1
    v2 = np.zeros((Z, Z), np.int32); v2[7 - 4, 4] = 1
    Seq = state(p0r=8 - 6, p0c=5, p1r=8 - 2, p1c=3, w0=7, w1=8, current=0,
                h=h2, v=v2)

    assert np.array_equal(S.get_canonical_board(), Seq.get_canonical_board())


# ---------------------------------------------------------------------------
# Independent BFS cross-check of wall legality (the crux)
# ---------------------------------------------------------------------------

def _blocked(hw, vw, r, c, d):
    if d == 0:   # N
        return (c <= 7 and hw[r, c]) or (c - 1 >= 0 and hw[r, c - 1])
    if d == 1:   # S
        return (c <= 7 and hw[r - 1, c]) or (c - 1 >= 0 and hw[r - 1, c - 1])
    if d == 2:   # E
        return (r <= 7 and vw[r, c]) or (r - 1 >= 0 and vw[r - 1, c])
    if d == 3:   # W
        return (r <= 7 and vw[r, c - 1]) or (r - 1 >= 0 and vw[r - 1, c - 1])
    return True


_DR = [1, -1, 0, 0]
_DC = [0, 0, 1, -1]


def _has_path(hw, vw, pr, pc, goal):
    seen = np.zeros((9, 9), dtype=bool)
    stack = [(pr, pc)]
    seen[pr, pc] = True
    while stack:
        r, c = stack.pop()
        if r == goal:
            return True
        for d in range(4):
            nr, nc = r + _DR[d], c + _DC[d]
            if 0 <= nr < 9 and 0 <= nc < 9 and not _blocked(hw, vw, r, c, d) \
                    and not seen[nr, nc]:
                seen[nr, nc] = True
                stack.append((nr, nc))
    return False


def _ref_wall_legal(g, kind, wr, wc):
    hw = g._state.h_walls().copy()
    vw = g._state.v_walls().copy()
    cur = g.current_player
    if g.walls_left[cur] <= 0:
        return False
    if kind == "h":
        if hw[wr, wc]:
            return False
        if wc - 1 >= 0 and hw[wr, wc - 1]:
            return False
        if wc + 1 <= 7 and hw[wr, wc + 1]:
            return False
        if vw[wr, wc]:
            return False
        hw[wr, wc] = 1
    else:
        if vw[wr, wc]:
            return False
        if wr - 1 >= 0 and vw[wr - 1, wc]:
            return False
        if wr + 1 <= 7 and vw[wr + 1, wc]:
            return False
        if hw[wr, wc]:
            return False
        vw[wr, wc] = 1
    p = g.pawns()
    return _has_path(hw, vw, p[0, 0], p[0, 1], 8) and \
        _has_path(hw, vw, p[1, 0], p[1, 1], 0)


def test_wall_legality_matches_independent_bfs():
    rng = np.random.default_rng(0)
    checked = 0
    for trial in range(40):
        g = Quoridor()
        # Random legal game of a few plies to reach a varied position.
        plies = int(rng.integers(4, 30))
        for _ in range(plies):
            if g.is_terminal():
                break
            legal = np.where(g.get_valid_moves() > 0)[0]
            g.make_move(int(rng.choice(legal)))
        if g.is_terminal():
            continue
        mask = g.get_valid_moves()
        for wr in range(Z):
            for wc in range(Z):
                for kind, off in (("h", H_WALL_OFFSET), ("v", V_WALL_OFFSET)):
                    a = off + wr * Z + wc
                    engine = bool(mask[a])
                    ref = _ref_wall_legal(g, kind, wr, wc)
                    assert engine == ref, (
                        f"wall {kind}({wr},{wc}) engine={engine} ref={ref} "
                        f"at trial {trial}")
                    checked += 1
    assert checked > 1000


def test_wall_can_be_illegal_due_to_path():
    # Find, via random play, at least one wall the engine forbids purely
    # because it would block a path (overlap/crossing checks pass).
    rng = np.random.default_rng(7)
    found = False
    for _ in range(200):
        g = Quoridor()
        for _ in range(int(rng.integers(10, 40))):
            if g.is_terminal():
                break
            legal = np.where(g.get_valid_moves() > 0)[0]
            g.make_move(int(rng.choice(legal)))
        if g.is_terminal():
            continue
        mask = g.get_valid_moves()
        hw = g._state.h_walls()
        vw = g._state.v_walls()
        for wr in range(Z):
            for wc in range(Z):
                a = H_WALL_OFFSET + wr * Z + wc
                if mask[a]:
                    continue
                # overlap/crossing free?
                if hw[wr, wc] or (wc - 1 >= 0 and hw[wr, wc - 1]) or \
                   (wc + 1 <= 7 and hw[wr, wc + 1]) or vw[wr, wc]:
                    continue
                if g.walls_left[g.current_player] <= 0:
                    continue
                # forbidden only because of path -> confirm with ref
                assert not _ref_wall_legal(g, "h", wr, wc)
                found = True
        if found:
            break
    assert found, "expected to find a path-blocking wall in random play"


# ---------------------------------------------------------------------------
# Mirror symmetry
# ---------------------------------------------------------------------------

def test_mirror_perm_involution():
    for a in range(ACTION_SIZE):
        assert MIRROR_ACTION_PERM[MIRROR_ACTION_PERM[a]] == a


def test_mirror_perm_specific():
    assert MIRROR_ACTION_PERM[0] == 0     # N -> N
    assert MIRROR_ACTION_PERM[1] == 1     # S -> S
    assert MIRROR_ACTION_PERM[2] == 3     # E -> W
    assert MIRROR_ACTION_PERM[3] == 2
    assert MIRROR_ACTION_PERM[8] == 9     # NE -> NW
    assert MIRROR_ACTION_PERM[10] == 11   # SE -> SW
    # H wall (2,1) -> (2, 6)
    assert MIRROR_ACTION_PERM[H_WALL_OFFSET + 2 * Z + 1] == H_WALL_OFFSET + 2 * Z + 6


def test_mirror_consistency_full_game():
    """Replaying mirrored moves must produce mirror-image encodings and masks."""
    rng = np.random.default_rng(123)
    for trial in range(20):
        g  = Quoridor()
        gm = Quoridor()    # the mirrored game
        for _ in range(60):
            if g.is_terminal():
                break
            # encodings + masks must be mirror images at every step
            assert np.array_equal(mirror_board(g.get_canonical_board()),
                                  gm.get_canonical_board()), f"enc trial {trial}"
            assert np.array_equal(mirror_policy(g.get_valid_moves()),
                                  gm.get_valid_moves()), f"mask trial {trial}"
            legal = np.where(g.get_valid_moves() > 0)[0]
            a = int(rng.choice(legal))
            g.make_move(a)
            gm.make_move(int(MIRROR_ACTION_PERM[a]))


def test_mirror_board_batch_matches_single():
    rng = np.random.default_rng(1)
    boards = []
    g = Quoridor()
    for _ in range(8):
        boards.append(g.get_canonical_board())
        legal = np.where(g.get_valid_moves() > 0)[0]
        g.make_move(int(rng.choice(legal)))
        if g.is_terminal():
            g = Quoridor()
    boards = np.stack(boards)
    batch = mirror_boards_batch(boards)
    for i in range(len(boards)):
        assert np.array_equal(batch[i], mirror_board(boards[i]))


def test_clone_independent():
    g = Quoridor()
    g2 = g.clone()
    g.make_move(0)
    assert g.current_player == 1
    assert g2.current_player == 0
    assert g2.move_count == 0


if __name__ == "__main__":
    funcs = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failures = 0
    for f in funcs:
        try:
            f()
            print(f"  ok   {f.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"  FAIL {f.__name__}: {e}")
        except Exception as e:
            failures += 1
            print(f"  ERR  {f.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(funcs) - failures}/{len(funcs)} tests passed")
    sys.exit(1 if failures else 0)
