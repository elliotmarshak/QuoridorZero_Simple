// Shared Quoridor game logic. Header-only so both the State pybind module
// (quoridor.cpp) and the MCTS engine (mcts_engine.cpp) can use it without
// linking issues. Mirrors the structure of the Connect4Zero engine.
//
// Board: 9x9 cells, row 0 = bottom (player 0's home), row 8 = top (player 1's
// home). Player 0 races to row 8; player 1 races to row 0.
//
// Walls live on an 8x8 lattice (WALL_GRID). A horizontal wall at slot (wr, wc)
// sits in the gap between cell rows wr and wr+1, spanning cell columns wc and
// wc+1. A vertical wall at slot (wr, wc) sits in the gap between cell columns
// wc and wc+1, spanning cell rows wr and wr+1.
//
// Action layout (ACTION_SIZE = 140):
//   0..11   pawn moves   (see PAWN_DR / PAWN_DC below)
//   12..75  horizontal walls  index = 12 + wr*8 + wc
//   76..139 vertical walls    index = 76 + wr*8 + wc

#pragma once

#include <cstdint>
#include <cstring>

namespace qz {

constexpr int BOARD_SIZE      = 9;
constexpr int WALL_GRID       = 8;            // 8x8 wall lattice
constexpr int ROWS            = BOARD_SIZE;   // for MCTS encode shape
constexpr int COLS            = BOARD_SIZE;
constexpr int CELLS           = ROWS * COLS;  // 81
constexpr int NUM_PAWN_ACTIONS = 12;
constexpr int H_WALL_OFFSET   = 12;
constexpr int V_WALL_OFFSET   = 12 + WALL_GRID * WALL_GRID;        // 76
constexpr int ACTION_SIZE     = 12 + 2 * WALL_GRID * WALL_GRID;    // 140
constexpr int WALLS_PER_PLAYER = 10;

constexpr int NUM_PLANES      = 8;
constexpr int PLANE_SIZE      = NUM_PLANES * CELLS;   // 648 floats per board
constexpr float DIST_NORM_PLANE = 16.0f;              // normaliser for distance planes

// Pawn action deltas in BOARD coordinates (+r is "north" toward row 8).
//   0 N   1 S   2 E   3 W
//   4 NN  5 SS  6 EE  7 WW       (straight jumps over the opponent)
//   8 NE  9 NW 10 SE 11 SW       (diagonal jumps around the opponent)
static const int PAWN_DR[12] = { 1, -1,  0,  0,  2, -2,  0,  0,  1,  1, -1, -1 };
static const int PAWN_DC[12] = { 0,  0,  1, -1,  0,  0,  2, -2,  1, -1,  1, -1 };

// Single-step direction deltas (0=N,1=S,2=E,3=W).
static const int STEP_DR[4] = { 1, -1,  0,  0 };
static const int STEP_DC[4] = { 0,  0,  1, -1 };

// Pawn-action permutation under a vertical (row) flip: N<->S, NN<->SS,
// NE<->SE, NW<->SW; E/W/EE/WW unchanged. Used for board canonicalisation so the
// player to move always races "up".
static const int VFLIP_PAWN[12] = { 1, 0, 2, 3, 5, 4, 6, 7, 10, 11, 8, 9 };

struct State {
    int     pawn_r[2];
    int     pawn_c[2];
    int     walls_left[2];
    uint8_t h_walls[WALL_GRID][WALL_GRID];
    uint8_t v_walls[WALL_GRID][WALL_GRID];
    int     current;       // player to move (0 or 1)
    int     move_count;
    int     last_winner;   // -1 unless someone has reached their goal row

    State() {
        pawn_r[0] = 0; pawn_c[0] = 4;   // P0 starts bottom-centre
        pawn_r[1] = 8; pawn_c[1] = 4;   // P1 starts top-centre
        walls_left[0] = walls_left[1] = WALLS_PER_PLAYER;
        std::memset(h_walls, 0, sizeof(h_walls));
        std::memset(v_walls, 0, sizeof(v_walls));
        current     = 0;
        move_count  = 0;
        last_winner = -1;
    }
};

inline bool is_terminal(const State& s) {
    return s.last_winner != -1;
}

inline int get_reward(const State& s, int player) {
    if (s.last_winner == -1) return 0;
    return s.last_winner == player ? 1 : -1;
}

inline int delta_to_action(int dr, int dc) {
    for (int a = 0; a < 12; ++a)
        if (PAWN_DR[a] == dr && PAWN_DC[a] == dc) return a;
    return -1;
}

// Map an ABSOLUTE action to its CANONICAL action for the given player to move.
// For P0 (races up) it's identity; for P1 it's the vertical-flip image
// (pawn dir flipped, wall slot row wr -> 7-wr). This is an involution, so it
// also maps canonical -> absolute. Used to translate between the network's
// canonical policy frame and the engine's absolute moves.
inline int canon_action(int a, int player) {
    if (player == 0) return a;
    if (a < H_WALL_OFFSET) return VFLIP_PAWN[a];
    if (a < V_WALL_OFFSET) {
        int idx = a - H_WALL_OFFSET, wr = idx / WALL_GRID, wc = idx % WALL_GRID;
        return H_WALL_OFFSET + (WALL_GRID - 1 - wr) * WALL_GRID + wc;
    }
    int idx = a - V_WALL_OFFSET, wr = idx / WALL_GRID, wc = idx % WALL_GRID;
    return V_WALL_OFFSET + (WALL_GRID - 1 - wr) * WALL_GRID + wc;
}

// True if a wall blocks a single step from (r, c) in direction `dir`.
// Assumes the target cell is in bounds (caller checks bounds first).
inline bool wall_blocks(const State& s, int r, int c, int dir) {
    switch (dir) {
    case 0: // N: edge between rows r and r+1 (slot row = r)
        return (c <= 7     && s.h_walls[r][c])
            || (c - 1 >= 0 && s.h_walls[r][c - 1]);
    case 1: // S: edge between rows r-1 and r (slot row = r-1)
        return (c <= 7     && s.h_walls[r - 1][c])
            || (c - 1 >= 0 && s.h_walls[r - 1][c - 1]);
    case 2: // E: edge between cols c and c+1 (slot col = c)
        return (r <= 7     && s.v_walls[r][c])
            || (r - 1 >= 0 && s.v_walls[r - 1][c]);
    case 3: // W: edge between cols c-1 and c (slot col = c-1)
        return (r <= 7     && s.v_walls[r][c - 1])
            || (r - 1 >= 0 && s.v_walls[r - 1][c - 1]);
    }
    return true;
}

// Attempt a single step from (r, c) in `dir`. Returns true and fills (nr, nc)
// if the move is in bounds and not wall-blocked. Pawns are NOT considered.
inline bool step(const State& s, int r, int c, int dir, int& nr, int& nc) {
    nr = r + STEP_DR[dir];
    nc = c + STEP_DC[dir];
    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) return false;
    if (wall_blocks(s, r, c, dir)) return false;
    return true;
}

// BFS: can player `p` reach its goal row given the current walls?
// Pawns do not block paths (standard Quoridor rule).
inline bool has_path(const State& s, int p) {
    const int goal = (p == 0) ? (BOARD_SIZE - 1) : 0;
    bool visited[CELLS];
    std::memset(visited, 0, sizeof(visited));
    int queue[CELLS];
    int head = 0, tail = 0;

    int start = s.pawn_r[p] * COLS + s.pawn_c[p];
    visited[start] = true;
    queue[tail++]  = start;

    while (head < tail) {
        int cell = queue[head++];
        int r = cell / COLS, c = cell % COLS;
        if (r == goal) return true;
        for (int d = 0; d < 4; ++d) {
            int nr, nc;
            if (step(s, r, c, d, nr, nc)) {
                int ncell = nr * COLS + nc;
                if (!visited[ncell]) {
                    visited[ncell] = true;
                    queue[tail++]  = ncell;
                }
            }
        }
    }
    return false;
}

// Shortest path length (in steps) from player p's pawn to its goal row,
// respecting walls and ignoring the opponent pawn. Returns a large number if
// somehow unreachable (legality guarantees a path exists in real games).
inline int shortest_path_len(const State& s, int p) {
    const int goal = (p == 0) ? (BOARD_SIZE - 1) : 0;
    int dist[CELLS];
    for (int i = 0; i < CELLS; ++i) dist[i] = -1;
    int queue[CELLS];
    int head = 0, tail = 0;

    int start = s.pawn_r[p] * COLS + s.pawn_c[p];
    dist[start] = 0;
    queue[tail++] = start;

    while (head < tail) {
        int cell = queue[head++];
        int r = cell / COLS, c = cell % COLS;
        if (r == goal) return dist[cell];
        for (int d = 0; d < 4; ++d) {
            int nr, nc;
            if (step(s, r, c, d, nr, nc)) {
                int ncell = nr * COLS + nc;
                if (dist[ncell] < 0) {
                    dist[ncell] = dist[cell] + 1;
                    queue[tail++] = ncell;
                }
            }
        }
    }
    return 999;
}

// Per-cell shortest-path distance to `goal_row` (wall-aware, ignoring pawns),
// via a multi-source BFS from the goal row. Walls block movement symmetrically,
// so the cell graph is undirected and this gives the distance from every cell.
// Unreachable cells (walled-off pockets) get a large sentinel.
inline void dist_field_to_row(const State& s, int goal_row, float* field) {
    int dist[CELLS];
    for (int i = 0; i < CELLS; ++i) dist[i] = -1;
    int queue[CELLS];
    int head = 0, tail = 0;
    for (int c = 0; c < COLS; ++c) {
        int cell = goal_row * COLS + c;
        dist[cell] = 0;
        queue[tail++] = cell;
    }
    while (head < tail) {
        int cell = queue[head++];
        int r = cell / COLS, c = cell % COLS;
        for (int d = 0; d < 4; ++d) {
            int nr, nc;
            if (step(s, r, c, d, nr, nc)) {
                int ncell = nr * COLS + nc;
                if (dist[ncell] < 0) {
                    dist[ncell] = dist[cell] + 1;
                    queue[tail++] = ncell;
                }
            }
        }
    }
    for (int i = 0; i < CELLS; ++i)
        field[i] = (dist[i] < 0) ? 40.0f : static_cast<float>(dist[i]);
}

inline bool legal_wall_h(const State& s, int wr, int wc) {
    if (s.walls_left[s.current] <= 0)          return false;
    if (s.h_walls[wr][wc])                     return false;
    if (wc - 1 >= 0 && s.h_walls[wr][wc - 1])  return false;
    if (wc + 1 <= 7 && s.h_walls[wr][wc + 1])  return false;
    if (s.v_walls[wr][wc])                     return false;   // crossing
    State t = s;
    t.h_walls[wr][wc] = 1;
    return has_path(t, 0) && has_path(t, 1);
}

inline bool legal_wall_v(const State& s, int wr, int wc) {
    if (s.walls_left[s.current] <= 0)          return false;
    if (s.v_walls[wr][wc])                     return false;
    if (wr - 1 >= 0 && s.v_walls[wr - 1][wc])  return false;
    if (wr + 1 <= 7 && s.v_walls[wr + 1][wc])  return false;
    if (s.h_walls[wr][wc])                     return false;   // crossing
    State t = s;
    t.v_walls[wr][wc] = 1;
    return has_path(t, 0) && has_path(t, 1);
}

// Fill pawn-move legality (out[0..11]).
inline void gen_pawn_moves(const State& s, float* out) {
    const int me  = s.current;
    const int opp = 1 - me;
    const int r = s.pawn_r[me],  c = s.pawn_c[me];
    const int orr = s.pawn_r[opp], oc = s.pawn_c[opp];

    for (int d = 0; d < 4; ++d) {
        int nr, nc;
        if (!step(s, r, c, d, nr, nc)) continue;     // OOB or wall
        if (nr == orr && nc == oc) {
            // Opponent occupies the target — try to jump.
            int jr, jc;
            if (step(s, orr, oc, d, jr, jc)) {
                out[4 + d] = 1.0f;                    // straight jump
            } else {
                // Straight jump blocked (wall or board edge): diagonal jumps.
                int perp[2];
                if (d == 0 || d == 1) { perp[0] = 2; perp[1] = 3; } // E,W
                else                  { perp[0] = 0; perp[1] = 1; } // N,S
                for (int pi = 0; pi < 2; ++pi) {
                    int dr2, dc2;
                    if (step(s, orr, oc, perp[pi], dr2, dc2)) {
                        int a = delta_to_action(dr2 - r, dc2 - c);
                        if (a >= 0) out[a] = 1.0f;
                    }
                }
            }
        } else {
            out[d] = 1.0f;                            // simple step
        }
    }
}

// ---------------------------------------------------------------------------
// Fast wall-legality gate via union-find on the corner lattice.
//
// Brute force runs a path-BFS for every candidate wall. But a wall can cut a
// player off from its goal ONLY if it completes a barrier — i.e. closes a cycle
// in the graph of wall segments + board border. So we keep a union-find over
// the 10x10 cell-corner lattice (all border corners merged into one node) and
// add each existing wall's two unit edges. A candidate wall covers three
// collinear corners (two endpoints + midpoint); if two of them are already in
// the same component, placing it closes a cycle and COULD block, so we run the
// BFS to confirm. Otherwise it provably cannot disconnect anything and is legal
// for free. This skips ~all BFS in the opening and most of them later, while
// staying bit-for-bit identical to brute force (BFS still makes the final call).
// ---------------------------------------------------------------------------

constexpr int CORNERS = (BOARD_SIZE + 1) * (BOARD_SIZE + 1);   // 100
inline int corner_id(int y, int x) { return y * (BOARD_SIZE + 1) + x; }

inline int dsu_find(int* p, int x) {
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
}
inline void dsu_union(int* p, int a, int b) {
    int ra = dsu_find(p, a), rb = dsu_find(p, b);
    if (ra != rb) p[ra] = rb;
}

// Build the corner union-find for the current walls. Border corners are all
// merged into the component of corner (0,0).
inline void build_corner_dsu(const State& s, int* p) {
    for (int i = 0; i < CORNERS; ++i) p[i] = i;
    const int border = corner_id(0, 0);
    for (int y = 0; y <= BOARD_SIZE; ++y)
        for (int x = 0; x <= BOARD_SIZE; ++x)
            if (y == 0 || y == BOARD_SIZE || x == 0 || x == BOARD_SIZE)
                dsu_union(p, corner_id(y, x), border);

    for (int wr = 0; wr < WALL_GRID; ++wr)
        for (int wc = 0; wc < WALL_GRID; ++wc) {
            if (s.h_walls[wr][wc]) {
                int A = corner_id(wr + 1, wc), M = corner_id(wr + 1, wc + 1),
                    B = corner_id(wr + 1, wc + 2);
                dsu_union(p, A, M); dsu_union(p, M, B);
            }
            if (s.v_walls[wr][wc]) {
                int A = corner_id(wr, wc + 1), M = corner_id(wr + 1, wc + 1),
                    B = corner_id(wr + 2, wc + 1);
                dsu_union(p, A, M); dsu_union(p, M, B);
            }
        }
}

// True if placing a wall across corners A-M-B would close a cycle (>=2 of the
// three corners already share a component) — the only case where it can block.
inline bool wall_closes_cycle(int* p, int A, int M, int B) {
    int a = dsu_find(p, A), m = dsu_find(p, M), b = dsu_find(p, B);
    int distinct = 1 + (m != a) + ((b != a) && (b != m));
    return distinct <= 2;
}

// Fill a length-ACTION_SIZE legal mask (1.0 if playable, else 0).
inline void legal_mask(const State& s, float* out) {
    for (int i = 0; i < ACTION_SIZE; ++i) out[i] = 0.0f;
    if (is_terminal(s)) return;

    gen_pawn_moves(s, out);

    if (s.walls_left[s.current] <= 0) return;

    int parent[CORNERS];
    build_corner_dsu(s, parent);

    for (int wr = 0; wr < WALL_GRID; ++wr)
        for (int wc = 0; wc < WALL_GRID; ++wc) {
            // Horizontal wall candidate.
            if (!s.h_walls[wr][wc]
                && !(wc - 1 >= 0 && s.h_walls[wr][wc - 1])
                && !(wc + 1 <= 7 && s.h_walls[wr][wc + 1])
                && !s.v_walls[wr][wc]) {                       // overlap/cross
                int A = corner_id(wr + 1, wc), M = corner_id(wr + 1, wc + 1),
                    B = corner_id(wr + 1, wc + 2);
                bool ok;
                if (!wall_closes_cycle(parent, A, M, B)) {
                    ok = true;                                 // cannot block
                } else {
                    State t = s; t.h_walls[wr][wc] = 1;
                    ok = has_path(t, 0) && has_path(t, 1);
                }
                if (ok) out[H_WALL_OFFSET + wr * WALL_GRID + wc] = 1.0f;
            }
            // Vertical wall candidate.
            if (!s.v_walls[wr][wc]
                && !(wr - 1 >= 0 && s.v_walls[wr - 1][wc])
                && !(wr + 1 <= 7 && s.v_walls[wr + 1][wc])
                && !s.h_walls[wr][wc]) {
                int A = corner_id(wr, wc + 1), M = corner_id(wr + 1, wc + 1),
                    B = corner_id(wr + 2, wc + 1);
                bool ok;
                if (!wall_closes_cycle(parent, A, M, B)) {
                    ok = true;
                } else {
                    State t = s; t.v_walls[wr][wc] = 1;
                    ok = has_path(t, 0) && has_path(t, 1);
                }
                if (ok) out[V_WALL_OFFSET + wr * WALL_GRID + wc] = 1.0f;
            }
        }
}

inline void make_move(State& s, int a) {
    const int me = s.current;
    if (a < H_WALL_OFFSET) {
        s.pawn_r[me] += PAWN_DR[a];
        s.pawn_c[me] += PAWN_DC[a];
        const int goal = (me == 0) ? (BOARD_SIZE - 1) : 0;
        if (s.pawn_r[me] == goal) s.last_winner = me;
    } else if (a < V_WALL_OFFSET) {
        int idx = a - H_WALL_OFFSET;
        s.h_walls[idx / WALL_GRID][idx % WALL_GRID] = 1;
        s.walls_left[me]--;
    } else {
        int idx = a - V_WALL_OFFSET;
        s.v_walls[idx / WALL_GRID][idx % WALL_GRID] = 1;
        s.walls_left[me]--;
    }
    s.move_count++;
    s.current ^= 1;
}

// CANONICAL (NUM_PLANES, ROWS, COLS) encoding. The board is presented so the
// player to move always races "up" (toward the top), so the network sees one
// consistent task regardless of whose turn it is: for P1 the rows are flipped
// (cell row r -> 8-r, wall slot row wr -> 7-wr). Because the perspective is
// canonical, no "whose turn" plane is needed.
//   Plane 0: my pawn (one-hot)
//   Plane 1: opponent pawn (one-hot)
//   Plane 2: horizontal walls (8x8 lattice embedded at rows/cols 0..7)
//   Plane 3: vertical walls
//   Plane 4: my walls remaining / WALLS_PER_PLAYER (broadcast)
//   Plane 5: opponent walls remaining / WALLS_PER_PLAYER (broadcast)
//   Plane 6: per-cell shortest-path distance to MY goal (canonical top) / 16
//   Plane 7: per-cell shortest-path distance to OPPONENT's goal (bottom) / 16
inline void encode_to(const State& s, float* out) {
    std::memset(out, 0, PLANE_SIZE * sizeof(float));
    const int me   = s.current;
    const int opp  = 1 - me;
    const bool flip = (s.current == 1);

    float* p0 = out + 0 * CELLS;
    float* p1 = out + 1 * CELLS;
    float* p2 = out + 2 * CELLS;
    float* p3 = out + 3 * CELLS;
    float* p4 = out + 4 * CELLS;
    float* p5 = out + 5 * CELLS;
    float* p6 = out + 6 * CELLS;
    float* p7 = out + 7 * CELLS;

    int me_r  = flip ? (ROWS - 1 - s.pawn_r[me])  : s.pawn_r[me];
    int opp_r = flip ? (ROWS - 1 - s.pawn_r[opp]) : s.pawn_r[opp];
    p0[me_r  * COLS + s.pawn_c[me]]  = 1.0f;
    p1[opp_r * COLS + s.pawn_c[opp]] = 1.0f;

    for (int wr = 0; wr < WALL_GRID; ++wr) {
        int crow = flip ? (WALL_GRID - 1 - wr) : wr;
        for (int wc = 0; wc < WALL_GRID; ++wc) {
            if (s.h_walls[wr][wc]) p2[crow * COLS + wc] = 1.0f;
            if (s.v_walls[wr][wc]) p3[crow * COLS + wc] = 1.0f;
        }
    }

    const float mw = s.walls_left[me]  / static_cast<float>(WALLS_PER_PLAYER);
    const float ow = s.walls_left[opp] / static_cast<float>(WALLS_PER_PLAYER);
    for (int i = 0; i < CELLS; ++i) {
        p4[i] = mw;
        p5[i] = ow;
    }

    // Distance fields, computed on the absolute board then row-flipped into the
    // canonical frame (same flip as pawns/walls), so they're consistent with
    // the canonicalised position. In the canonical frame "my goal" is the top.
    const int my_goal  = (me  == 0) ? (ROWS - 1) : 0;
    const int opp_goal = (opp == 0) ? (ROWS - 1) : 0;
    float fme[CELLS], fopp[CELLS];
    dist_field_to_row(s, my_goal,  fme);
    dist_field_to_row(s, opp_goal, fopp);
    const float inv = 1.0f / DIST_NORM_PLANE;
    for (int r = 0; r < ROWS; ++r) {
        int crow = flip ? (ROWS - 1 - r) : r;
        for (int c = 0; c < COLS; ++c) {
            p6[crow * COLS + c] = fme[r * COLS + c]  * inv;
            p7[crow * COLS + c] = fopp[r * COLS + c] * inv;
        }
    }
}

} // namespace qz
