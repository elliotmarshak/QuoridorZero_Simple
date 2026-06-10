// AlphaZero / Gumbel-AlphaZero MCTS for Quoridor, in C++.
//
// Tree traversal, virtual loss, expansion, and backup happen here; only NN
// inference crosses into Python. Each search is a sequence of
// (select_batch -> Python infers logits+value -> expand_and_backup) cycles.
// This step interface is identical for PUCT and Gumbel mode, so the Python
// driver can batch leaves across many concurrent games without caring which
// search is running inside each engine.
//
// IMPORTANT: expand_and_backup now receives raw policy LOGITS (not softmaxed
// probabilities). The engine softmaxes over legal actions internally. This is
// required by Gumbel (which scores logit + gumbel + sigma(q)) and is exactly
// equivalent to the old behaviour for plain PUCT.
//
// Gumbel mode (Danihelka et al. 2022, simplified):
//   * At the root, sample Gumbel noise per legal action and take the top-m by
//     (logit + gumbel) as the "considered" set.
//   * Spend the simulation budget on those m actions only (equalising visits),
//     so each gets a decent Q estimate even with few sims and huge branching.
//   * Action to play     = argmax over considered of logit + gumbel + sigma(q).
//   * Policy TRAINING target = softmax over legal of logit + sigma(completedQ),
//     where completedQ uses the searched Q for visited actions and the root
//     value estimate for the rest. This "completed-Q" target is far better than
//     raw visit counts when sims << branching, which is Quoridor's regime.
//   (We omit Sequential Halving's elimination for robustness; equal allocation
//    over a fixed candidate set keeps the key benefits.)

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "quoridor.h"

namespace py = pybind11;
using qz::State;
using qz::ACTION_SIZE;
using qz::ROWS;
using qz::COLS;
using qz::NUM_PLANES;
using qz::CELLS;
using qz::PLANE_SIZE;

namespace {

struct Node {
    State state;
    int   parent;
    int   parent_idx;
    int   player;

    int   visit_count;
    float value_sum;

    bool  expanded;
    bool  terminal;
    float raw_value;

    int   num_children;
    int   legal_actions [ACTION_SIZE];
    float priors        [ACTION_SIZE];
    int   child_visits  [ACTION_SIZE];
    float child_values  [ACTION_SIZE];
    int   child_node    [ACTION_SIZE];
};

enum class Phase { NEEDS_ROOT_EVAL, NORMAL, DONE };

class MCTSEngine {
public:
    MCTSEngine(int   num_simulations,
               float c_puct,
               float dirichlet_alpha,
               float dirichlet_eps,
               float prior_explore_eps,
               int   virtual_loss,
               int   inference_batch_size,
               bool  gumbel,
               int   gumbel_m,
               float gumbel_c_visit,
               float gumbel_c_scale,
               uint64_t seed)
      : num_simulations_(num_simulations),
        c_puct_(c_puct),
        dirichlet_alpha_(dirichlet_alpha),
        dirichlet_eps_(dirichlet_eps),
        prior_explore_eps_(prior_explore_eps),
        virtual_loss_(virtual_loss),
        inference_batch_size_(inference_batch_size),
        gumbel_(gumbel),
        gumbel_m_(gumbel_m),
        gumbel_c_visit_(gumbel_c_visit),
        gumbel_c_scale_(gumbel_c_scale),
        phase_(Phase::DONE),
        sims_done_(0),
        root_(-1),
        root_player_(0),
        add_noise_pending_(false),
        rng_(seed ? seed : std::random_device{}()),
        uni_(0.0f, 1.0f)
    {
        if (num_simulations <= 0)
            throw std::invalid_argument("num_simulations must be > 0");
        if (inference_batch_size <= 0)
            throw std::invalid_argument("inference_batch_size must be > 0");
        nodes_.reserve(2 * num_simulations + 16);
        descents_.reserve(inference_batch_size);
        pending_leaves_.reserve(inference_batch_size);
    }

    void set_root(const State& state, bool add_noise) {
        nodes_.clear();
        descents_.clear();
        pending_leaves_.clear();
        root_logit_.clear();
        root_gumbel_.clear();
        root_consider_.clear();
        sh_set_.clear();
        num_phases_   = 1;
        sh_phase_end_ = 0;
        sims_done_         = 0;
        add_noise_pending_ = add_noise;
        root_              = new_node(state, -1, -1);
        root_player_       = nodes_[root_].player;
        phase_ = nodes_[root_].terminal ? Phase::DONE : Phase::NEEDS_ROOT_EVAL;
    }

    bool done() const { return phase_ == Phase::DONE; }
    int  total_sims_done() const { return sims_done_; }

    py::array_t<float> select_batch() {
        if (phase_ == Phase::DONE)
            throw std::runtime_error("select_batch called after search finished");

        pending_leaves_.clear();
        descents_.clear();

        if (phase_ == Phase::NEEDS_ROOT_EVAL) {
            pending_leaves_.push_back(root_);
            return encode_leaves(pending_leaves_);
        }

        int remaining = num_simulations_ - sims_done_;
        int batch     = std::min(inference_batch_size_, remaining);

        std::unordered_set<int> seen;
        seen.reserve(batch);

        for (int b = 0; b < batch; ++b) {
            Descent d;
            int node = root_;
            while (nodes_[node].expanded && !nodes_[node].terminal) {
                int idx = (gumbel_ && node == root_) ? select_gumbel_root(node)
                                                     : select_child(node);
                d.path.push_back({node, idx});
                node = get_or_create_child(node, idx);
            }
            apply_virtual_loss(d.path);
            d.leaf = node;
            descents_.push_back(std::move(d));

            if (!nodes_[node].terminal && !nodes_[node].expanded
                && seen.insert(node).second) {
                pending_leaves_.push_back(node);
            }
        }

        return encode_leaves(pending_leaves_);
    }

    void expand_and_backup(py::array_t<float, py::array::c_style | py::array::forcecast> logits,
                           py::array_t<float, py::array::c_style | py::array::forcecast> values) {
        if (phase_ == Phase::DONE)
            throw std::runtime_error("expand_and_backup called after search finished");

        const int K = static_cast<int>(pending_leaves_.size());
        if (K > 0) {
            if (logits.ndim() != 2 || logits.shape(0) != K
                || logits.shape(1) != ACTION_SIZE)
                throw std::runtime_error("logits must have shape (K, ACTION_SIZE)");
            if (values.ndim() != 1 || values.shape(0) != K)
                throw std::runtime_error("values must have shape (K,)");
        }

        const float* P = (K > 0) ? logits.data() : nullptr;
        const float* V = (K > 0) ? values.data() : nullptr;

        for (int i = 0; i < K; ++i) {
            int leaf = pending_leaves_[i];
            const bool noise = (phase_ == Phase::NEEDS_ROOT_EVAL && leaf == root_
                                && add_noise_pending_);
            expand(leaf, P + i * ACTION_SIZE, V[i], noise);
        }
        pending_leaves_.clear();

        if (phase_ == Phase::NEEDS_ROOT_EVAL) {
            add_noise_pending_ = false;
            phase_ = nodes_[root_].terminal ? Phase::DONE : Phase::NORMAL;
            return;
        }

        for (const Descent& d : descents_) {
            undo_virtual_loss(d.path);
            float value;
            const Node& leaf_node = nodes_[d.leaf];
            if (leaf_node.terminal) {
                int w = leaf_node.state.last_winner;
                if      (w == -1)            value = 0.0f;
                else if (w == root_player_)  value = 1.0f;
                else                         value = -1.0f;
            } else {
                float raw = leaf_node.raw_value;
                value = (leaf_node.player == root_player_) ? raw : -raw;
            }
            backup(d.leaf, d.path, value);
        }

        sims_done_ += static_cast<int>(descents_.size());
        descents_.clear();
        if (sims_done_ >= num_simulations_) phase_ = Phase::DONE;
    }

    // ----- PUCT result accessors (visit-count policy) ------------------

    py::array_t<float> get_policy(float temperature) const {
        py::array_t<float> arr(ACTION_SIZE);
        float* out = arr.mutable_data();
        std::memset(out, 0, ACTION_SIZE * sizeof(float));
        if (root_ < 0) return arr;
        const Node& r = nodes_[root_];
        if (r.num_children == 0) { uniform_legal(r, out); return arr; }

        if (temperature <= 1e-2f) {
            int best = 0, best_visits = r.child_visits[0];
            for (int i = 1; i < r.num_children; ++i)
                if (r.child_visits[i] > best_visits) { best = i; best_visits = r.child_visits[i]; }
            if (best_visits == 0) uniform_legal(r, out);
            else out[r.legal_actions[best]] = 1.0f;
            return arr;
        }
        const float inv_t = 1.0f / temperature;
        double tot = 0.0;
        float scaled[ACTION_SIZE];
        for (int i = 0; i < r.num_children; ++i) {
            scaled[i] = std::pow(static_cast<float>(r.child_visits[i]), inv_t);
            tot += scaled[i];
        }
        if (tot <= 0.0) uniform_legal(r, out);
        else for (int i = 0; i < r.num_children; ++i)
            out[r.legal_actions[i]] = static_cast<float>(scaled[i] / tot);
        return arr;
    }

    // ----- Gumbel result accessors -------------------------------------

    // Completed-Q improved policy over legal actions (the training target).
    py::array_t<float> gumbel_policy() const {
        py::array_t<float> arr(ACTION_SIZE);
        float* out = arr.mutable_data();
        std::memset(out, 0, ACTION_SIZE * sizeof(float));
        if (root_ < 0) return arr;
        const Node& r = nodes_[root_];
        if (r.num_children == 0) { uniform_legal(r, out); return arr; }

        float qn[ACTION_SIZE], scale;
        compute_norm_q(r, qn, scale);

        float z[ACTION_SIZE];
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < r.num_children; ++i) {
            z[i] = root_logit_[i] + scale * qn[i];     // improved policy logits
            mx = std::max(mx, z[i]);
        }
        float sum = 0.0f;
        for (int i = 0; i < r.num_children; ++i) { z[i] = std::exp(z[i] - mx); sum += z[i]; }
        float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
        for (int i = 0; i < r.num_children; ++i)
            out[r.legal_actions[i]] = z[i] * inv;
        return arr;
    }

    // The action to actually play: argmax over considered of
    // logit + gumbel + sigma(q).
    int gumbel_action() const {
        if (root_ < 0) return -1;
        const Node& r = nodes_[root_];
        if (r.num_children == 0) return -1;
        float qn[ACTION_SIZE], scale;
        compute_norm_q(r, qn, scale);

        float best = -std::numeric_limits<float>::infinity();
        int best_action = r.legal_actions[0];
        for (int idx : root_consider_) {
            float s = root_logit_[idx] + root_gumbel_[idx] + scale * qn[idx];
            if (s > best) { best = s; best_action = r.legal_actions[idx]; }
        }
        return best_action;
    }

    py::array_t<int>   root_child_visits_legal() const { return copy_int(child_visits_ptr()); }
    py::array_t<float> root_child_values_legal() const { return copy_float(child_values_ptr()); }
    py::array_t<int>   root_legal_actions()      const { return copy_int(legal_actions_ptr()); }
    float root_raw_value()  const { return root_ < 0 ? 0.0f : nodes_[root_].raw_value; }
    int   root_visit_count() const { return root_ < 0 ? 0 : nodes_[root_].visit_count; }

    int num_simulations() const { return num_simulations_; }
    int inference_batch_size() const { return inference_batch_size_; }
    void set_num_simulations(int n) {
        if (n <= 0) throw std::invalid_argument("num_simulations must be > 0");
        num_simulations_ = n;
    }
    void set_inference_batch_size(int n) {
        if (n <= 0) throw std::invalid_argument("inference_batch_size must be > 0");
        inference_batch_size_ = n;
    }

private:
    // ----- small helpers ------------------------------------------------

    float sigma(float q, int max_visit) const {
        return (gumbel_c_visit_ + static_cast<float>(max_visit)) * gumbel_c_scale_ * q;
    }

    // Completed-Q (paper Eq. 33 v_mix for unvisited actions) + min-max
    // normalisation to [0,1], plus the sigma scale (c_visit + max_N)*c_scale.
    // Matches the Gumbel paper / mctx: the score for action i is then
    //   logit_i [+ gumbel_i] + scale * qn[i].
    // Filling qn for child indices 0..num_children-1.
    void compute_norm_q(const Node& r, float* qn, float& scale) const {
        int   sum_n = 0, max_visit = 0;
        float sum_pi_visited = 0.0f, sum_pi_q = 0.0f;
        for (int i = 0; i < r.num_children; ++i) {
            int cv = r.child_visits[i];
            if (cv > max_visit) max_visit = cv;
            if (cv > 0) {
                float q = -r.child_values[i] / static_cast<float>(cv);
                sum_n += cv;
                sum_pi_visited += r.priors[i];
                sum_pi_q += r.priors[i] * q;
            }
        }
        float v_hat = r.raw_value;
        float v_mix = (sum_n == 0 || sum_pi_visited <= 1e-8f)
            ? v_hat
            : (v_hat + (static_cast<float>(sum_n) / sum_pi_visited) * sum_pi_q)
              / (1.0f + static_cast<float>(sum_n));

        float qmin = std::numeric_limits<float>::infinity();
        float qmax = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < r.num_children; ++i) {
            float q = (r.child_visits[i] > 0)
                ? (-r.child_values[i] / static_cast<float>(r.child_visits[i]))
                : v_mix;
            qn[i] = q;
            if (q < qmin) qmin = q;
            if (q > qmax) qmax = q;
        }
        float range = qmax - qmin;
        if (range > 1e-8f)
            for (int i = 0; i < r.num_children; ++i) qn[i] = (qn[i] - qmin) / range;
        else
            for (int i = 0; i < r.num_children; ++i) qn[i] = 0.0f;

        scale = (gumbel_c_visit_ + static_cast<float>(max_visit)) * gumbel_c_scale_;
    }

    void uniform_legal(const Node& r, float* out) const {
        float legal[ACTION_SIZE];
        qz::legal_mask(r.state, legal);
        float s = 0.0f;
        for (int i = 0; i < ACTION_SIZE; ++i) s += legal[i];
        if (s > 0.0f) for (int i = 0; i < ACTION_SIZE; ++i) out[i] = legal[i] / s;
    }

    const int*   legal_actions_ptr() const { return root_ < 0 ? nullptr : nodes_[root_].legal_actions; }
    const int*   child_visits_ptr()  const { return root_ < 0 ? nullptr : nodes_[root_].child_visits; }
    const float* child_values_ptr()  const { return root_ < 0 ? nullptr : nodes_[root_].child_values; }
    py::array_t<int> copy_int(const int* src) const {
        int k = root_ < 0 ? 0 : nodes_[root_].num_children;
        py::array_t<int> a(k);
        if (k) std::memcpy(a.mutable_data(), src, k * sizeof(int));
        return a;
    }
    py::array_t<float> copy_float(const float* src) const {
        int k = root_ < 0 ? 0 : nodes_[root_].num_children;
        py::array_t<float> a(k);
        if (k) std::memcpy(a.mutable_data(), src, k * sizeof(float));
        return a;
    }

    float sample_gumbel() {
        float u = uni_(rng_);
        if (u < 1e-12f) u = 1e-12f;
        if (u > 1.0f - 1e-6f) u = 1.0f - 1e-6f;
        return -std::log(-std::log(u));
    }

    int new_node(const State& state, int parent, int parent_idx) {
        nodes_.emplace_back();
        Node& n        = nodes_.back();
        n.state        = state;
        n.parent       = parent;
        n.parent_idx   = parent_idx;
        n.player       = state.current;
        n.visit_count  = 0;
        n.value_sum    = 0.0f;
        n.expanded     = false;
        n.terminal     = qz::is_terminal(state);
        n.raw_value    = 0.0f;
        n.num_children = 0;
        return static_cast<int>(nodes_.size()) - 1;
    }

    int select_child(int node_id) const {
        const Node& n = nodes_[node_id];
        const float sqrt_n = std::sqrt(static_cast<float>(std::max(1, n.visit_count)));
        float best_score = -std::numeric_limits<float>::infinity();
        int   best_idx   = 0;
        for (int i = 0; i < n.num_children; ++i) {
            const int   cv = n.child_visits[i];
            const float cw = n.child_values[i];
            const float q  = (cv == 0) ? 0.0f : (-cw / static_cast<float>(cv));
            const float u  = c_puct_ * n.priors[i] * sqrt_n / (1.0f + static_cast<float>(cv));
            const float s  = q + u;
            if (s > best_score) { best_score = s; best_idx = i; }
        }
        return best_idx;
    }

    // Sequential Halving: when the committed sim count crosses a phase
    // boundary, drop the worst half of the candidate set (by gumbel score with
    // the current Q estimates). Phase boundaries use sims_done_ (committed, not
    // in-flight) so virtual loss during a batch can't trip them early.
    void maybe_advance_sh() {
        if (sh_set_.size() <= 1) return;
        const Node& r = nodes_[root_];
        float qn[ACTION_SIZE], scale;
        compute_norm_q(r, qn, scale);
        while (sh_set_.size() > 1 && sims_done_ >= sh_phase_end_) {
            std::sort(sh_set_.begin(), sh_set_.end(), [&](int a, int b) {
                return (root_logit_[a] + root_gumbel_[a] + scale * qn[a]) >
                       (root_logit_[b] + root_gumbel_[b] + scale * qn[b]);
            });
            int keep = (static_cast<int>(sh_set_.size()) + 1) / 2;  // ceil(size/2)
            sh_set_.resize(keep);
            int gp = std::max(1, num_simulations_ / (num_phases_ * std::max(1, keep)));
            sh_phase_end_ += static_cast<long>(keep) * gp;
        }
    }

    // Gumbel + Sequential Halving root selection: within the current candidate
    // set, pick the least-visited action (equalises visits this phase),
    // tie-broken by gumbel score.
    int select_gumbel_root(int node_id) {
        maybe_advance_sh();
        const Node& n = nodes_[node_id];
        const std::vector<int>& S = sh_set_.empty() ? root_consider_ : sh_set_;
        int   best_idx    = S.empty() ? 0 : S[0];
        int   best_visits = std::numeric_limits<int>::max();
        float best_score  = -std::numeric_limits<float>::infinity();
        for (int idx : S) {
            int cv = n.child_visits[idx];
            float sc = root_logit_[idx] + root_gumbel_[idx];
            if (cv < best_visits || (cv == best_visits && sc > best_score)) {
                best_visits = cv; best_idx = idx; best_score = sc;
            }
        }
        return best_idx;
    }

    int get_or_create_child(int parent_id, int idx) {
        if (nodes_[parent_id].child_node[idx] >= 0)
            return nodes_[parent_id].child_node[idx];
        State child_state = nodes_[parent_id].state;
        int action = nodes_[parent_id].legal_actions[idx];
        qz::make_move(child_state, action);
        int child_id = new_node(child_state, parent_id, idx);
        nodes_[parent_id].child_node[idx] = child_id;
        return child_id;
    }

    // `logits_in` are raw policy logits for all ACTION_SIZE actions.
    void expand(int node_id, const float* logits_in, float value, bool add_noise) {
        Node& n = nodes_[node_id];
        n.raw_value = value;

        float legal[ACTION_SIZE];
        qz::legal_mask(n.state, legal);

        // The network outputs a CANONICAL policy (board is encoded from the
        // player-to-move's racing-up perspective). Translate each absolute
        // legal action to its canonical index to read the right logit.
        float legal_logits[ACTION_SIZE];
        int k = 0;
        for (int a = 0; a < ACTION_SIZE; ++a) {
            if (legal[a] > 0.0f) {
                n.legal_actions[k] = a;
                legal_logits[k]    = logits_in[qz::canon_action(a, n.player)];
                ++k;
            }
        }
        n.num_children = k;
        if (k == 0) { n.expanded = true; return; }

        // softmax over legal logits -> priors
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < k; ++i) mx = std::max(mx, legal_logits[i]);
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) { float e = std::exp(legal_logits[i] - mx); n.priors[i] = e; sum += e; }
        float inv = (sum > 0.0f) ? 1.0f / sum : 1.0f / static_cast<float>(k);
        for (int i = 0; i < k; ++i) n.priors[i] *= inv;

        if (prior_explore_eps_ > 0.0f) {
            float u = 1.0f / static_cast<float>(k);
            for (int i = 0; i < k; ++i)
                n.priors[i] = (1.0f - prior_explore_eps_) * n.priors[i] + prior_explore_eps_ * u;
        }

        // Dirichlet root noise — PUCT mode only (Gumbel uses its own noise).
        if (!gumbel_ && add_noise && dirichlet_eps_ > 0.0f) {
            float noise[ACTION_SIZE];
            sample_dirichlet(k, dirichlet_alpha_, noise);
            for (int i = 0; i < k; ++i)
                n.priors[i] = (1.0f - dirichlet_eps_) * n.priors[i] + dirichlet_eps_ * noise[i];
            float s = 0.0f; for (int i = 0; i < k; ++i) s += n.priors[i];
            if (s > 0.0f) { float v = 1.0f / s; for (int i = 0; i < k; ++i) n.priors[i] *= v; }
        }

        for (int i = 0; i < k; ++i) {
            n.child_visits[i] = 0;
            n.child_values[i] = 0.0f;
            n.child_node[i]   = -1;
        }
        n.expanded = true;

        // Gumbel root initialisation.
        if (gumbel_ && node_id == root_) {
            root_logit_.assign(legal_logits, legal_logits + k);
            root_gumbel_.resize(k);
            for (int i = 0; i < k; ++i)
                root_gumbel_[i] = add_noise ? sample_gumbel() : 0.0f;
            std::vector<int> idxs(k);
            std::iota(idxs.begin(), idxs.end(), 0);
            int m = std::min(gumbel_m_, k);
            std::partial_sort(idxs.begin(), idxs.begin() + m, idxs.end(),
                [&](int a, int b) {
                    return (root_logit_[a] + root_gumbel_[a]) >
                           (root_logit_[b] + root_gumbel_[b]);
                });
            root_consider_.assign(idxs.begin(), idxs.begin() + m);

            // Initialise Sequential Halving over the considered set.
            sh_set_ = root_consider_;
            num_phases_ = std::max(1,
                static_cast<int>(std::ceil(std::log2(static_cast<double>(std::max(1, m))))));
            int g0 = std::max(1, num_simulations_ / (num_phases_ * std::max(1, m)));
            sh_phase_end_ = static_cast<long>(m) * g0;
        }
    }

    void sample_dirichlet(int k, float alpha, float* out) {
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            float g = gamma(rng_);
            if (g < 1e-12f) g = 1e-12f;
            out[i] = g; sum += g;
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(k));
        for (int i = 0; i < k; ++i) out[i] *= inv;
    }

    struct PathStep { int parent; int idx; };
    struct Descent  { std::vector<PathStep> path; int leaf; };

    void apply_virtual_loss(const std::vector<PathStep>& path) {
        const int vl = virtual_loss_; const float fl = static_cast<float>(vl);
        for (const auto& step : path) {
            Node& p = nodes_[step.parent];
            p.child_visits[step.idx] += vl;
            int child_player = 1 - p.player;
            float sign = (child_player == root_player_) ? 1.0f : -1.0f;
            p.child_values[step.idx] += sign * fl;
            p.visit_count += vl;
        }
    }
    void undo_virtual_loss(const std::vector<PathStep>& path) {
        const int vl = virtual_loss_; const float fl = static_cast<float>(vl);
        for (const auto& step : path) {
            Node& p = nodes_[step.parent];
            p.child_visits[step.idx] -= vl;
            int child_player = 1 - p.player;
            float sign = (child_player == root_player_) ? 1.0f : -1.0f;
            p.child_values[step.idx] -= sign * fl;
            p.visit_count -= vl;
        }
    }
    void backup(int leaf_id, const std::vector<PathStep>& path, float value) {
        Node& leaf = nodes_[leaf_id];
        leaf.visit_count += 1;
        leaf.value_sum   += (leaf.player == root_player_) ? value : -value;
        for (const auto& step : path) {
            Node& p = nodes_[step.parent];
            p.child_visits[step.idx] += 1;
            int child_player = 1 - p.player;
            float v_child = (child_player == root_player_) ? value : -value;
            p.child_values[step.idx] += v_child;
            p.visit_count += 1;
        }
    }

    py::array_t<float> encode_leaves(const std::vector<int>& leaves) {
        int K = static_cast<int>(leaves.size());
        py::array_t<float> arr({K, NUM_PLANES, ROWS, COLS});
        if (K == 0) return arr;
        float* out = arr.mutable_data();
        for (int i = 0; i < K; ++i)
            qz::encode_to(nodes_[leaves[i]].state, out + i * PLANE_SIZE);
        return arr;
    }

    int    num_simulations_;
    float  c_puct_;
    float  dirichlet_alpha_;
    float  dirichlet_eps_;
    float  prior_explore_eps_;
    int    virtual_loss_;
    int    inference_batch_size_;

    bool   gumbel_;
    int    gumbel_m_;
    float  gumbel_c_visit_;
    float  gumbel_c_scale_;

    Phase  phase_;
    int    sims_done_;

    std::vector<Node> nodes_;
    int    root_;
    int    root_player_;
    bool   add_noise_pending_;

    std::vector<Descent> descents_;
    std::vector<int>     pending_leaves_;

    std::vector<float> root_logit_;
    std::vector<float> root_gumbel_;
    std::vector<int>   root_consider_;
    std::vector<int>   all_children_;   // unused placeholder, kept for clarity

    // Sequential Halving state (Gumbel root). sh_set_ is the current candidate
    // set; it is halved by score whenever sims_done_ crosses a phase boundary.
    std::vector<int>   sh_set_;
    int                num_phases_   = 1;
    long               sh_phase_end_ = 0;   // cumulative sims ending the phase

    std::mt19937_64 rng_;
    std::uniform_real_distribution<float> uni_;
};

} // namespace

void register_mcts(py::module& m) {
    py::class_<MCTSEngine>(m, "MCTSEngine")
        .def(py::init<int, float, float, float, float, int, int,
                      bool, int, float, float, uint64_t>(),
             py::arg("num_simulations"),
             py::arg("c_puct"),
             py::arg("dirichlet_alpha"),
             py::arg("dirichlet_eps"),
             py::arg("prior_explore_eps"),
             py::arg("virtual_loss"),
             py::arg("inference_batch_size"),
             py::arg("gumbel"),
             py::arg("gumbel_m"),
             py::arg("gumbel_c_visit"),
             py::arg("gumbel_c_scale"),
             py::arg("seed") = 0)
        .def("set_root",          &MCTSEngine::set_root,
             py::arg("state"), py::arg("add_noise") = false)
        .def("done",              &MCTSEngine::done)
        .def("total_sims_done",   &MCTSEngine::total_sims_done)
        .def("select_batch",      &MCTSEngine::select_batch)
        .def("expand_and_backup", &MCTSEngine::expand_and_backup,
             py::arg("logits"), py::arg("values"))
        .def("get_policy",                &MCTSEngine::get_policy, py::arg("temperature"))
        .def("gumbel_policy",             &MCTSEngine::gumbel_policy)
        .def("gumbel_action",             &MCTSEngine::gumbel_action)
        .def("root_child_visits_legal",   &MCTSEngine::root_child_visits_legal)
        .def("root_child_values_legal",   &MCTSEngine::root_child_values_legal)
        .def("root_legal_actions",        &MCTSEngine::root_legal_actions)
        .def("root_raw_value",            &MCTSEngine::root_raw_value)
        .def("root_visit_count",          &MCTSEngine::root_visit_count)
        .def_property("num_simulations",
            &MCTSEngine::num_simulations, &MCTSEngine::set_num_simulations)
        .def_property("inference_batch_size",
            &MCTSEngine::inference_batch_size, &MCTSEngine::set_inference_batch_size);
}
