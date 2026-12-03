// The hybrid search (docs/search.md sections 5b-9): batched best-first expansion driven by posterior
// realization weights, hard negamax beliefs, two network actions (probe, expand), a storage budget that
// collapses low-weight subtrees into summaries, a root plan that splits effort between viable moves, and a
// periodic redistribution phase.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../third_party/chess.hpp"
#include "belief.hpp"
#include "evaluator.hpp"
#include "tree.hpp"

namespace hybrid {

struct Limits {
    int64_t nodes = 0;     // network evaluations (probes + expansions); 0 = no limit. Fixed: no early stop
    double nominal = 0;    // seconds planned for the move; 0 = no clock
    double minimum = 0;    // no early stop before this
    double maximum = 0;    // hard limit: extensions end here
    bool infinite = false; // only `stop` ends the search
};

struct RootLine {
    chess::Move move;
    float mu = 0, sigma = 0, pi = 0, share = 0, effort = 0, trend = 0;
    bool proven = false, viable = false;
    std::vector<chess::Move> pv;
};

struct SearchStats {
    int64_t probes = 0, expansions = 0, reexpansions = 0, cache_hits = 0, terminals = 0, deferred = 0;
    int64_t batches = 0, redistributions = 0, collapses = 0, best_changes = 0;
    double seconds = 0, net_seconds = 0, prepare_seconds = 0, apply_seconds = 0, redistribute_seconds = 0;
    double refresh_seconds = 0;  // part of redistribute_seconds
    // Finer profile. Thread-seconds summed over the prepare threads: replay (path + makeMove), moves (legal moves
    // and the game-over checks), encode (tokens, children, diffs, flags). Wall seconds: select, pack (network
    // inputs), backup (flush), collapse.
    double replay_seconds = 0, moves_seconds = 0, encode_seconds = 0;
    int64_t full_refreshes = 0, sweeps = 0, swept_nodes = 0, candidates = 0;
    double wait_seconds = 0;  // the CPU idle, waiting for the GPU
    double gather_seconds = 0;  // part of select_seconds
    double select_seconds = 0, pack_seconds = 0, backup_seconds = 0, collapse_seconds = 0;
    float effort = 0;
    int max_depth = 0;
    size_t peak_storage = 0;
    int64_t evaluations() const { return probes + expansions + reexpansions; }
};

class Search {
public:
    using Info = std::function<void(const std::string&)>;

    explicit Search(Evaluator& net, Params params = {});
    ~Search();

    void set_position(const chess::Board& board) { root_board_ = board; }
    // Searches the position; returns the move to play (Move::NO_MOVE if the game is over).
    chess::Move run(const Limits& limits, const std::atomic<bool>* stop = nullptr, const Info& info = {});

    // No search: one expansion of the position, and the move with the best network q.
    chess::Move prior_best();
    std::vector<RootLine> root_lines() const;  // every root move, best first
    std::string report(bool multipv) const;   // UCI info lines for the current state
    const SearchStats& stats() const { return stats_; }
    const Tree& tree() const { return tree_; }
    Params& params() { return params_; }
    float sigma_q() const { return sigma_q_; }
    void set_multipv(int lines) { multipv_ = lines; }

private:
    enum Kind : uint8_t { PROBE, EXPAND, REEXPAND };
    // A leaf action. w_node: the realization weight of `node`; w_edge: of the edge (node, slot).
    struct Action {
        float key, w_node, w_edge;
        int32_t node;
        uint16_t slot;
        uint8_t kind;
        bool operator<(const Action& o) const { return key < o.key; }
    };
    enum Status : uint8_t { NET, TERMINAL, CACHED, DEFERRED };
    struct Work {
        Action a;
        uint8_t status;
        float terminal;  // the edge's value (parent's view) when TERMINAL
        uint64_t hash;
        int32_t cached;
        int32_t net_index;    // probe index, or expansion board index
        int32_t move_offset;  // first move of the expansion in the batch
        uint8_t tokens[65];
        std::vector<uint16_t> moves;
        std::vector<uint8_t> flags;
        std::vector<uint8_t> children;
        std::vector<MoveDiff> diffs;
        std::vector<float> q;
        float v;
        float t_replay, t_moves, t_encode;  // profile (seconds)
        // Digested (in parallel, before apply): the new node's edges, logit V and complexity.
        std::vector<Edge> edges;
        float v_logit, complexity;
    };
    struct Belief {
        float mu, sigma, trend;
        bool proven;
    };

    // A batch of actions: their work, the network's inputs and outputs, and the storage it reserved.
    struct Batch {
        std::vector<Work> work;
        int count = 0, probes = 0, boards = 0;
        std::vector<uint8_t> probe_boards, parents, children;
        std::vector<MoveDiff> diffs;
        std::vector<float> probe_v, expand_v, expand_q;
        size_t nodes = 0, edges = 0;
        double net_seconds = 0;
    };

    // Tree setup and the batch cycle. Two batches are in the pipeline: while the GPU evaluates one, the CPU
    // applies the one before and selects and prepares the one after (section 9a).
    void expand_root();
    void stage(const std::vector<Action>& actions, Batch& b);  // prepare and pack; marks its edges in flight
    void launch(Batch& b);                                     // the network, on the GPU thread
    void wait_gpu();                                           // until the GPU thread is idle
    void complete(Batch& b);                                   // applies a batch the GPU finished; backs up
    void finish(Batch& b) { wait_gpu(); complete(b); }
    void drain();                                              // finishes the batch in flight, if any
    void run_batch(const std::vector<Action>& actions);        // stage, launch, finish
    void gpu_loop();
    void prepare(Work& w) const;
    void apply(Work& w, const Batch& b);
    // The stored edges of a new node, best q first: the best k_store, then forcing moves up to max_stored, then
    // the tail (the rest; its q at least `tail_q`). q are logits. Returns the node's complexity |v - best q|.
    float make_edges(int n, const uint16_t* moves, const uint8_t* flags, const float* q, float v, bool all,
                     float tail_q, std::vector<Edge>& out) const;
    void digest(Work& w, const Batch& b) const;  // the edges of an expansion or a cache hit, before apply
    int32_t build_node(int32_t parent, uint16_t slot, uint64_t hash, float v, const std::vector<Edge>& edges,
                       float complexity);
    void reexpand(int32_t node, const Work& w);
    void fill_expansion(chess::Board& board, const chess::Movelist& moves, Work& w) const;
    void select(int count, std::vector<Action>& out);

    // Beliefs.
    float leaf_sigma(const Node& n) const { return sigma_q_ * (1.f + params_.kappa * n.complexity); }
    Belief edge_belief(const Node& n, const Edge& e) const;
    bool update_node(int32_t node);           // recomputes mu, sigma, proven from the edges; true if changed
    void add_effort(int32_t node, float cost);  // to the node and every ancestor
    void mark(int32_t node);                    // its beliefs need recomputing
    void flush();                               // recomputes marked nodes deepest first, marking parents that change
    void allocation(int32_t node, float* a) const;  // effort weights of the node's edges
    // Every leaf action whose key (realization weight / cost) is at least `threshold`, by a sweep from the root
    // that skips subtrees whose weight is below it.
    void gather(float threshold, std::vector<Action>& out);
    // One node of the sweep: its qualifying actions to `out`, its qualifying children to `stack`.
    void sweep_node(int32_t node, float w_node, float threshold, std::vector<Action>& out,
                    std::vector<std::pair<int32_t, float>>& stack) const;
    void size_weights() {
        if (weight_.size() < tree_.edge_slots()) weight_.resize(tree_.edge_slots() + tree_.edge_slots() / 2);
    }
    void learn_sigma(float target, float q);

    // Redistribution (section 9) and the root plan (section 8a).
    void redistribute(double elapsed);
    void refresh(int32_t node);
    void plan_root();
    void collapse(size_t target);
    void collapse_edge(int32_t node, uint16_t slot);
    int leader() const;
    int final_choice() const;  // the root edge to play (Params::final_rule)
    std::vector<chess::Move> principal_line(int32_t node, int slot) const;

    Evaluator& net_;
    Params params_;
    chess::Board root_board_;
    Tree tree_;
    std::vector<Action> candidates_;
    std::vector<std::pair<int32_t, float>> stack_;
    std::vector<std::vector<Action>> thread_candidates_;
    std::vector<std::vector<std::pair<int32_t, float>>> thread_stacks_;
    std::vector<uint8_t> changed_;
    std::vector<int32_t> touched_;  // nodes that got effort since the last redistribution
    std::vector<int32_t> learned_;  // ... and those that learned a trend at it
    float threshold_ = 0;           // the gather threshold, adapted batch to batch
    std::vector<float> root_share_, root_pi_;
    std::vector<std::vector<int32_t>> dirty_;  // by depth
    std::vector<float> weight_;  // per edge slot: its allocation weight, refreshed with its node's beliefs
    float sigma_q_;
    float effort_at_epoch_ = 0, sigma_q_refreshed_ = 0;
    int batches_since_epoch_ = 0;
    int last_leader_ = -1;
    bool decided_ = false, unstable_ = true, solved_ = false, storage_full_ = false;
    int multipv_ = 1;
    SearchStats stats_;
    std::chrono::steady_clock::time_point start_;
    // The pipeline.
    Batch batches_[2];
    int next_batch_ = 0;
    Batch* inflight_ = nullptr;
    size_t reserved_nodes_ = 0, reserved_edges_ = 0;  // storage the batch in flight will take
    size_t selected_nodes_ = 0, selected_edges_ = 0;  // ... and the one just selected
    std::thread gpu_;
    std::mutex gpu_mutex_;
    std::condition_variable gpu_cv_;
    Batch* gpu_job_ = nullptr;
    bool gpu_done_ = true, gpu_quit_ = false;
};

}  // namespace hybrid
