"""Unified game-based replay buffer for QuoridorZero.

ONE store serves both training and the viewer. It keeps the last `max_games`
self-play games on disk (and in RAM), each as: the move sequence, the per-ply
MCTS policy targets, and the winner. This is the single source of truth — the
training sampler and view_games.py both read it.

Design choices (per request):
  * Sized in GAMES, not positions.
  * Boards are NOT stored — they're reconstructed by replaying the moves when a
    position is sampled (saves a lot of space vs storing 7x9x9 tensors).
  * Mirror augmentation is NOT stored — orientation is chosen randomly at sample
    time (board + policy flipped together), which halves storage and adds
    variety for free.
  * Value targets are NOT stored — recomputed at sample time from the winner +
    the current distance-shaping weight, so old games always use the live target.

On-disk format (little-endian, append-only, one record per game):
    uint16 n_plies | int8 winner(-1/0/1) | int32 iteration
    int16  moves[n_plies]
    float16 policies[n_plies, ACTION_SIZE]
"""

import os
import struct
from collections import deque

import numpy as np

from game import (Quoridor, ACTION_SIZE, NUM_PLANES, BOARD_SIZE,
                  mirror_board, mirror_policy, vflip_policy)

_HDR = struct.Struct("<Hbi")   # n_plies (u16), winner (i8), iteration (i32)
_POL_BYTES = ACTION_SIZE * 2   # float16 per action


class ReplayBuffer:
    def __init__(self, max_games, path=None, recency_half_life=None):
        self.max_games = int(max_games)
        self.path = path
        # Recency-weighted sampling: a game `h` games older is weighted by
        # 0.5**(h / recency_half_life). None/<=0 disables it (uniform-by-length).
        # This lets a large buffer keep its stability while the *effective*
        # training distribution stays near the most recent games.
        self.recency_half_life = recency_half_life
        self.games = deque(maxlen=self.max_games)   # (moves i16, policies f16[P,A], winner, iter)
        self._p = None
        self._disk_records = 0

    # ---- disk I/O ----------------------------------------------------------

    @staticmethod
    def _pack(rec):
        moves, policies, winner, iteration = rec
        return (_HDR.pack(len(moves), int(winner), int(iteration))
                + moves.tobytes() + policies.tobytes())

    def _append_disk(self, rec):
        if not self.path:
            return
        with open(self.path, "ab") as f:
            f.write(self._pack(rec))
        self._disk_records += 1
        if self._disk_records > self.max_games + self.max_games // 10:
            self.save_all()        # rare compaction back down to the live window

    def save_all(self):
        if not self.path:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            for rec in self.games:
                f.write(self._pack(rec))
        os.replace(tmp, self.path)
        self._disk_records = len(self.games)

    def load(self):
        if not self.path or not os.path.exists(self.path):
            return 0
        recs = deque(maxlen=self.max_games)
        total = 0
        with open(self.path, "rb") as f:
            while True:
                hdr = f.read(_HDR.size)
                if len(hdr) < _HDR.size:
                    break
                n_plies, winner, iteration = _HDR.unpack(hdr)
                mbytes = f.read(n_plies * 2)
                pbytes = f.read(n_plies * _POL_BYTES)
                if len(mbytes) < n_plies * 2 or len(pbytes) < n_plies * _POL_BYTES:
                    break          # truncated last record (crash mid-write)
                moves = np.frombuffer(mbytes, dtype=np.int16).copy()
                policies = np.frombuffer(pbytes, dtype=np.float16).reshape(
                    n_plies, ACTION_SIZE).copy()
                recs.append((moves, policies, int(winner), int(iteration)))
                total += 1
        self.games = recs
        self._disk_records = total
        if total > self.max_games:     # file held more than the window; compact
            self.save_all()
        return len(self.games)

    # ---- add ---------------------------------------------------------------

    def add_game(self, moves, policies, winner, iteration, write=True):
        rec = (np.asarray(moves, dtype=np.int16),
               np.asarray(policies, dtype=np.float16),
               int(winner), int(iteration))
        self.games.append(rec)
        if write:
            self._append_disk(rec)

    def finalize_iteration(self):
        """Recompute sampling probabilities (call after adds). Probability of a
        game = length (so positions are ~uniform within a game) times a recency
        weight (so recent games dominate the effective distribution)."""
        n = len(self.games)
        if n == 0:
            self._p = None
            return
        lengths = np.fromiter((len(g[0]) for g in self.games),
                              dtype=np.float64, count=n)
        if self.recency_half_life and self.recency_half_life > 0:
            # games are oldest..newest by index; age 0 = newest
            ages = np.arange(n - 1, -1, -1, dtype=np.float64)
            decay = 0.5 ** (1.0 / float(self.recency_half_life))
            w = lengths * np.power(decay, ages)
        else:
            w = lengths
        tot = w.sum()
        self._p = (w / tot) if tot > 0 else None

    def num_games(self):
        return len(self.games)

    def num_positions(self):
        return int(sum(len(g[0]) for g in self.games))

    # ---- sample ------------------------------------------------------------

    def sample(self, n, rng, dist_weight, dist_norm, mirror=True):
        """Sample n training positions. A game is chosen with probability
        proportional to its length (so positions are uniform), then a random ply
        within it; the board is reconstructed by replay, value recomputed from
        the winner + current shaping, and a random left/right orientation is
        applied (board + policy together)."""
        games = self.games
        ng = len(games)
        gidx = rng.choice(ng, size=n, p=self._p)
        flips = rng.random(n) < 0.5 if mirror else np.zeros(n, dtype=bool)

        boards = np.empty((n, NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        pols = np.empty((n, ACTION_SIZE), dtype=np.float32)
        vals = np.empty((n,), dtype=np.float32)

        for i in range(n):
            moves, policies, winner, _ = games[gidx[i]]
            P = len(moves)
            t = int(rng.integers(0, P))

            st = Quoridor()
            for a in moves[:t]:
                st.make_move(int(a))
            board = st.get_canonical_board()       # canonical (mover races up)
            policy = policies[t].astype(np.float32)  # stored in ABSOLUTE frame

            player = t & 1                 # current player after t moves
            # Canonicalise the policy target to match the canonical board: for
            # P1 the board was row-flipped, so the action targets flip too.
            if player == 1:
                policy = vflip_policy(policy)

            d_me = st.shortest_path(player)
            d_opp = st.shortest_path(1 - player)
            out = 0.0 if winner == -1 else (1.0 if player == winner else -1.0)
            v = out + dist_weight * (d_opp - d_me) / dist_norm

            if flips[i]:
                board = mirror_board(board)
                policy = mirror_policy(policy)

            boards[i] = board
            pols[i] = policy
            vals[i] = max(-1.0, min(1.0, v))

        return boards, pols, vals


# ---------------------------------------------------------------------------
# Lightweight reader for the viewer (moves + winner only; skips policies).
# ---------------------------------------------------------------------------

def read_games_for_viewer(path, last):
    """Return up to `last` most-recent games as dicts
    {moves, winner, iter, plies, pol_off}. `pol_off` is the byte offset of the
    game's policy block, so the viewer can lazily load policies via
    read_policies() without holding every game's policies in RAM."""
    recs = deque(maxlen=last)
    with open(path, "rb") as f:
        while True:
            hdr = f.read(_HDR.size)
            if len(hdr) < _HDR.size:
                break
            n_plies, winner, iteration = _HDR.unpack(hdr)
            mbytes = f.read(n_plies * 2)
            if len(mbytes) < n_plies * 2:
                break
            pol_off = f.tell()
            f.seek(n_plies * _POL_BYTES, os.SEEK_CUR)   # skip policy targets
            moves = np.frombuffer(mbytes, dtype=np.int16).tolist()
            recs.append({"moves": moves, "winner": winner,
                         "iter": iteration, "plies": n_plies,
                         "pol_off": pol_off})
    return list(recs)


def read_policies(path, pol_off, n_plies):
    """Read one game's per-ply MCTS policy targets (stored in ABSOLUTE frame)
    from disk. Returns float32 array [n_plies, ACTION_SIZE]."""
    if n_plies <= 0:
        return np.zeros((0, ACTION_SIZE), dtype=np.float32)
    with open(path, "rb") as f:
        f.seek(pol_off)
        pbytes = f.read(n_plies * _POL_BYTES)
    return np.frombuffer(pbytes, dtype=np.float16).reshape(
        n_plies, ACTION_SIZE).astype(np.float32)
