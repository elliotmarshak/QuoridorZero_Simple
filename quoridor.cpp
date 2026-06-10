// Quoridor engine, exported to Python via pybind11.
// Game logic lives in quoridor.h so the MCTS engine can share it.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "quoridor.h"

namespace py = pybind11;
using qz::State;
using qz::ROWS;
using qz::COLS;
using qz::WALL_GRID;
using qz::ACTION_SIZE;
using qz::NUM_PLANES;

// ---------------------------------------------------------------------------
// pybind helpers wrapping the inline game functions
// ---------------------------------------------------------------------------

static py::array_t<float> py_legal_actions(const State& s) {
    auto arr = py::array_t<float>(ACTION_SIZE);
    qz::legal_mask(s, arr.mutable_data());
    return arr;
}

static py::array_t<float> py_encode(const State& s) {
    auto arr = py::array_t<float>({NUM_PLANES, ROWS, COLS});
    qz::encode_to(s, arr.mutable_data());
    return arr;
}

static py::array_t<int> py_pawns(const State& s) {
    auto arr = py::array_t<int>({2, 2});
    auto buf = arr.mutable_unchecked<2>();
    for (int p = 0; p < 2; ++p) {
        buf(p, 0) = s.pawn_r[p];
        buf(p, 1) = s.pawn_c[p];
    }
    return arr;
}

static py::array_t<int> py_walls_left(const State& s) {
    auto arr = py::array_t<int>(2);
    int* d = arr.mutable_data();
    d[0] = s.walls_left[0];
    d[1] = s.walls_left[1];
    return arr;
}

static py::array_t<int> py_h_walls(const State& s) {
    auto arr = py::array_t<int>({WALL_GRID, WALL_GRID});
    auto buf = arr.mutable_unchecked<2>();
    for (int r = 0; r < WALL_GRID; ++r)
        for (int c = 0; c < WALL_GRID; ++c) buf(r, c) = s.h_walls[r][c];
    return arr;
}

static py::array_t<int> py_v_walls(const State& s) {
    auto arr = py::array_t<int>({WALL_GRID, WALL_GRID});
    auto buf = arr.mutable_unchecked<2>();
    for (int r = 0; r < WALL_GRID; ++r)
        for (int c = 0; c < WALL_GRID; ++c) buf(r, c) = s.v_walls[r][c];
    return arr;
}

static int py_winner(const State& s) { return s.last_winner; }

// ---------------------------------------------------------------------------
// MCTS bindings are registered from mcts_engine.cpp
// ---------------------------------------------------------------------------
void register_mcts(py::module& m);

PYBIND11_MODULE(quoridor_cpp, m) {
    m.doc() = "Fast Quoridor engine (9x9) + AlphaZero MCTS.";

    m.attr("ROWS")             = ROWS;
    m.attr("COLS")             = COLS;
    m.attr("BOARD_SIZE")       = qz::BOARD_SIZE;
    m.attr("WALL_GRID")        = WALL_GRID;
    m.attr("NUM_PAWN_ACTIONS") = qz::NUM_PAWN_ACTIONS;
    m.attr("H_WALL_OFFSET")    = qz::H_WALL_OFFSET;
    m.attr("V_WALL_OFFSET")    = qz::V_WALL_OFFSET;
    m.attr("ACTION_SIZE")      = ACTION_SIZE;
    m.attr("NUM_PLANES")       = NUM_PLANES;
    m.attr("WALLS_PER_PLAYER") = qz::WALLS_PER_PLAYER;

    py::class_<State>(m, "State")
        .def(py::init<>())
        .def_property_readonly("current_player",
            [](const State& s) { return s.current; })
        .def_property_readonly("move_count",
            [](const State& s) { return s.move_count; })
        .def_property_readonly("last_winner",
            [](const State& s) { return s.last_winner; })
        .def("pawns",         &py_pawns)
        .def("walls_left",    &py_walls_left)
        .def("h_walls",       &py_h_walls)
        .def("v_walls",       &py_v_walls)
        .def("clone",         [](const State& s) { return State(s); })
        .def("legal_actions", &py_legal_actions)
        .def("make_move",     &qz::make_move)
        .def("is_terminal",   &qz::is_terminal)
        .def("winner",        &py_winner)
        .def("get_reward",    &qz::get_reward)
        .def("shortest_path",
            [](const State& s, int p) { return qz::shortest_path_len(s, p); },
            py::arg("player"))
        .def("encode",        &py_encode)
        .def("__copy__",      [](const State& s) { return State(s); })
        .def("__deepcopy__",  [](const State& s, py::dict) { return State(s); });

    // For unit tests: build a State with explicit fields (bypasses legality).
    m.def("make_state_for_testing",
        [](int p0r, int p0c, int p1r, int p1c,
           int w0, int w1, int current, int move_count, int last_winner,
           py::array_t<int> h, py::array_t<int> v) {
            State s{};
            s.pawn_r[0] = p0r; s.pawn_c[0] = p0c;
            s.pawn_r[1] = p1r; s.pawn_c[1] = p1c;
            s.walls_left[0] = w0; s.walls_left[1] = w1;
            s.current = current; s.move_count = move_count;
            s.last_winner = last_winner;
            if (h.size() == WALL_GRID * WALL_GRID) {
                auto hb = h.unchecked<2>();
                for (int r = 0; r < WALL_GRID; ++r)
                    for (int c = 0; c < WALL_GRID; ++c) s.h_walls[r][c] = hb(r, c);
            }
            if (v.size() == WALL_GRID * WALL_GRID) {
                auto vb = v.unchecked<2>();
                for (int r = 0; r < WALL_GRID; ++r)
                    for (int c = 0; c < WALL_GRID; ++c) s.v_walls[r][c] = vb(r, c);
            }
            return s;
        },
        py::arg("p0r") = 0, py::arg("p0c") = 4,
        py::arg("p1r") = 8, py::arg("p1c") = 4,
        py::arg("w0") = 10, py::arg("w1") = 10,
        py::arg("current") = 0, py::arg("move_count") = 0,
        py::arg("last_winner") = -1,
        py::arg("h") = py::array_t<int>(),
        py::arg("v") = py::array_t<int>());

    register_mcts(m);
}
