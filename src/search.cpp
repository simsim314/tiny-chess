#include "search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "encode.hpp"

#include <omp.h>

namespace hybrid {

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Whether the game is over at `board`; `value` is then the side to move's. `moves` gets the playable moves.
bool game_over(const chess::Board& board, chess::Movelist& moves, float& value) {
    playable_moves(board, moves);
    if (moves.empty()) {
        value = board.inCheck() ? -MATE : 0.f;
        return true;
    }
    if (board.isHalfMoveDraw() || board.isInsufficientMaterial() || board.isRepetition(1)) {
        value = 0.f;
        return true;
    }
    return false;
}

uint8_t move_flags(const chess::Board& board, chess::Move move) {
    uint8_t flags = 0;
    if (board.isCapture(move)) flags |= CAPTURE;
    if (move.typeOf() == chess::Move::PROMOTION) flags |= PROMOTION;
    if (board.givesCheck(move) != chess::CheckType::NO_CHECK) flags |= CHECK;
    return flags;
}

std::string score_text(float mu) {
    if (is_win(mu)) return "mate " + std::to_string((mate_plies(mu) + 1) / 2);
    if (is_loss(mu)) return "mate -" + std::to_string(mate_plies(mu) / 2);
    return "cp " + std::to_string(static_cast<int>(std::lround(mu * CP_PER_LOGIT)));
}

constexpr float W_MIN = 1e-12f;  // realization weights below this get no effort

}  // namespace

Search::Search(Evaluator& net, Params params)
    : net_(net), params_(params), tree_(params.storage_bytes), sigma_q_(params.sigma_q) {
    gpu_ = std::thread([this] { gpu_loop(); });
}

Search::~Search() {
    {
        std::lock_guard<std::mutex> lock(gpu_mutex_);
        gpu_quit_ = true;
    }
    gpu_cv_.notify_all();
    gpu_.join();
}

// ---------------------------------------------------------------------------------------------------------
// Beliefs (section 7)

Search::Belief Search::edge_belief(const Node& n, const Edge& e) const {
    switch (e.state) {
        case PRIOR: return {e.q, leaf_sigma(n), 0.f, false};
        case PROBED: return {e.mu, sigma_q_ * params_.sigma_v_ratio, 0.f, false};
        case TAIL: return {e.mu, leaf_sigma(n) * params_.tail_sigma, 0.f, false};
        case EXPANDED: {
            const Node& c = tree_.node(e.child);
            return {negate_value(c.mu), c.sigma, -c.trend, c.proven != 0};
        }
        case COLLAPSED: return {e.mu, e.sigma, e.trend, false};
        default: return {e.mu, 0.f, 0.f, true};  // PROVEN
    }
}

bool Search::update_node(int32_t index) {
    Node& n = tree_.node(index);
    const Edge* e = tree_.edges(index);
    const int k = n.edge_count;
    float s[Tree::MAX_EDGES], p[Tree::MAX_EDGES], pi[Tree::MAX_EDGES];
    bool exact[Tree::MAX_EDGES];
    float mu = -MATE * 2;
    bool all_proven = true, proven_win = false;
    for (int j = 0; j < k; ++j) {
        const Belief b = edge_belief(n, e[j]);
        s[j] = b.sigma;
        exact[j] = b.proven;
        p[j] = b.proven ? b.mu : b.mu + std::clamp(b.trend, -params_.t_max, params_.t_max);
        if (b.proven) proven_win = proven_win || is_win(b.mu);
        else all_proven = false;
        mu = std::max(mu, b.mu);
    }
    float sigma = 0;
    const bool proven = proven_win || all_proven;
    size_weights();  // flush sizes it before its parallel levels, so this never resizes there
    float* weight = &weight_[n.first_edge];
    if (proven) std::fill(weight, weight + k, 0.f);
    if (!proven) {
        prob_of_best(p, s, k, pi);
        float var = 0;
        for (int j = 0; j < k; ++j) {
            var += pi[j] * s[j] * s[j];
            weight[j] = exact[j] || pi[j] < params_.pi_cut ? 0.f : pi[j];  // proven edges get no effort
        }
        var = params_.rho * var + n.volatility * n.volatility;
        if (n.summary_effort > 0) {  // rebuilt from a collapsed summary: it fades as new effort arrives
            const float own = std::max(n.effort - n.summary_effort, 0.f);
            const float w = n.summary_effort / (n.summary_effort + own);
            mu = w * n.summary_mu + (1 - w) * mu;
            var = w * n.summary_sigma * n.summary_sigma + (1 - w) * var;
        }
        sigma = std::sqrt(var);
        if (params_.sigma_decay > 0) sigma /= std::sqrt(1.f + n.effort / params_.sigma_decay);
    }
    // The best action key below, per unit of this node's weight (for the selection sweep's pruning).
    float reach = 0;
    if (!proven) {
        const bool beam_full = params_.beam > 0 && n.expanded >= params_.beam;
        const float probe = 1 / params_.probe_cost, expand = 1 / params_.expand_cost;
        for (int j = 0; j < k; ++j) {
            if (weight[j] <= 0) continue;
            float r = 0;
            switch (e[j].state) {
                case PRIOR: r = probe; break;
                case PROBED:
                case COLLAPSED: r = beam_full ? 0.f : expand; break;
                case TAIL: r = expand; break;
                case EXPANDED: r = tree_.node(e[j].child).reach; break;
                default: break;
            }
            reach = std::max(reach, weight[j] * r);
        }
    }
    const bool changed = std::fabs(mu - n.mu) > 1e-4f || std::fabs(sigma - n.sigma) > 1e-4f ||
                         proven != (n.proven != 0) || std::fabs(reach - n.reach) > 1e-2f * std::max(reach, n.reach);
    n.mu = mu;
    n.sigma = sigma;
    n.proven = proven;
    n.reach = reach;
    return changed;
}

void Search::allocation(int32_t index, float* a) const {
    const Node& n = tree_.node(index);
    const int k = n.edge_count;
    if (index == tree_.root) {
        for (int j = 0; j < k; ++j) a[j] = j < static_cast<int>(root_share_.size()) ? root_share_[j] : 0.f;
        return;
    }
    std::copy(&weight_[n.first_edge], &weight_[n.first_edge] + k, a);  // as of the node's last update
}

void Search::add_effort(int32_t index, float cost) {
    for (int32_t i = index; i >= 0; i = tree_.node(i).parent) {
        Node& n = tree_.node(i);
        n.effort += cost;
        if (!n.touched) {
            n.touched = 1;
            touched_.push_back(i);
        }
    }
    stats_.effort += cost;
}

void Search::mark(int32_t index) {
    Node& n = tree_.node(index);
    if (n.dirty) return;
    n.dirty = 1;
    if (dirty_.size() <= n.depth) dirty_.resize(n.depth + 1u);
    dirty_[n.depth].push_back(index);
}

// One backup per batch: every touched node is recomputed once, deepest first, and a parent only when its child
// changed by more than 1e-4. Nodes of one depth do not read each other, so a level runs in parallel.
void Search::flush() {
    size_weights();
    for (size_t d = dirty_.size(); d-- > 0;) {
        std::vector<int32_t>& level = dirty_[d];
        const int count = static_cast<int>(level.size());
        changed_.assign(level.size(), 0);
#pragma omp parallel for num_threads(params_.threads) schedule(dynamic, 64) if (count >= 512)
        for (int i = 0; i < count; ++i) {
            Node& n = tree_.node(level[static_cast<size_t>(i)]);
            n.dirty = 0;
            if (!n.live) continue;  // collapsed since it was marked
            changed_[static_cast<size_t>(i)] = update_node(level[static_cast<size_t>(i)]);
            if (n.effort_snap == 0) {  // a new node: its first snapshot
                n.mu_snap = n.mu;
                n.effort_snap = n.effort;
            }
        }
        for (int i = 0; i < count; ++i) {
            const Node& n = tree_.node(level[static_cast<size_t>(i)]);
            if (changed_[static_cast<size_t>(i)] && n.parent >= 0) mark(n.parent);
        }
        level.clear();
    }
}

void Search::learn_sigma(float target, float q) {
    const float err = target - q, r = params_.sigma_learn;
    sigma_q_ = std::clamp(std::sqrt((1 - r) * sigma_q_ * sigma_q_ + r * err * err), 0.05f, 3.f);
}

// ---------------------------------------------------------------------------------------------------------
// Selection (section 8): the best leaf actions by realization weight per unit cost

void Search::sweep_node(int32_t index, float w_node, float threshold, std::vector<Action>& out,
                        std::vector<std::pair<int32_t, float>>& stack) const {
    const float cheapest = std::min(params_.probe_cost, params_.expand_cost);
    float a[Tree::MAX_EDGES];
    allocation(index, a);
    const Node& n = tree_.node(index);
    const Edge* e = tree_.edges(index);
    const bool beam_full = params_.beam > 0 && n.expanded >= params_.beam;
    for (int j = 0; j < n.edge_count; ++j) {
        const float w = w_node * a[j];
        if (w < threshold * cheapest || w < W_MIN) continue;  // no action below reaches the threshold
        if (e[j].flags & INFLIGHT) continue;                  // on the GPU already
        const uint16_t slot = static_cast<uint16_t>(j);
        switch (e[j].state) {
            case PRIOR:
                if (w >= threshold * params_.probe_cost) out.push_back({w / params_.probe_cost, w_node, w, index, slot, PROBE});
                break;
            case PROBED:
            case COLLAPSED:
                if (!beam_full && w >= threshold * params_.expand_cost)
                    out.push_back({w / params_.expand_cost, w_node, w, index, slot, EXPAND});
                break;
            case TAIL:
                if (w >= threshold * params_.expand_cost)
                    out.push_back({w / params_.expand_cost, w_node, w, index, slot, REEXPAND});
                break;
            case EXPANDED:
                if (w * tree_.node(e[j].child).reach >= threshold) stack.emplace_back(e[j].child, w);
                break;
            default: break;
        }
    }
}

// Breadth-first from the root until there are enough independent subtrees, then the subtrees in parallel.
void Search::gather(float threshold, std::vector<Action>& out) {
    out.clear();
    const int threads = std::max(1, params_.threads);
    std::vector<std::pair<int32_t, float>> frontier{{tree_.root, 1.f}}, next;
    while (!frontier.empty() && static_cast<int>(frontier.size()) < 16 * threads) {
        next.clear();
        for (const auto& [index, w] : frontier) sweep_node(index, w, threshold, out, next);
        stats_.swept_nodes += static_cast<int64_t>(frontier.size());
        frontier.swap(next);
        if (threads == 1) break;
    }
    const int count = static_cast<int>(frontier.size());
    if (count == 0) return;
    thread_candidates_.resize(static_cast<size_t>(threads));
    thread_stacks_.resize(static_cast<size_t>(threads));
    int64_t swept = 0;
#pragma omp parallel num_threads(threads) reduction(+ : swept)
    {
        const int t = omp_get_thread_num();
        std::vector<Action>& found = thread_candidates_[static_cast<size_t>(t)];
        std::vector<std::pair<int32_t, float>>& stack = thread_stacks_[static_cast<size_t>(t)];
        found.clear();
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < count; ++i) {
            stack.assign(1, frontier[static_cast<size_t>(i)]);
            while (!stack.empty()) {
                const auto [index, w] = stack.back();
                stack.pop_back();
                ++swept;
                sweep_node(index, w, threshold, found, stack);
            }
        }
    }
    stats_.swept_nodes += swept;
    for (const auto& found : thread_candidates_) out.insert(out.end(), found.begin(), found.end());
}

void Search::select(int count, std::vector<Action>& out) {
    out.clear();
    // The threshold is the last batch's, lowered until enough actions qualify.
    float t = threshold_ > 0 ? threshold_ : 1.f / static_cast<float>(4 * count);
    for (;;) {
        const auto tg = Clock::now();
        gather(t, candidates_);
        stats_.gather_seconds += since(tg);
        ++stats_.sweeps;
        stats_.candidates += static_cast<int64_t>(candidates_.size());
        if (static_cast<int>(candidates_.size()) >= count || t <= W_MIN) break;
        t = std::max(W_MIN, t / 2);
    }
    // Best first; ties by position in the tree, so the order is deterministic.
    auto better = [](const Action& x, const Action& y) {
        if (x.key != y.key) return x.key > y.key;
        if (x.node != y.node) return x.node < y.node;
        return x.slot < y.slot;
    };
    // The best `count` first (only they are sorted, unless storage or the beam turns some away), and the next
    // batch's threshold: just below the key of the (3/2 count)-th candidate, so one sweep usually finds enough
    // while collecting few more than needed.
    const size_t n = candidates_.size(), top = std::min(n, static_cast<size_t>(count));
    const size_t target = static_cast<size_t>(count) * 3 / 2;
    if (top < n) std::nth_element(candidates_.begin(), candidates_.begin() + static_cast<long>(top), candidates_.end(), better);
    if (target < n) {
        std::nth_element(candidates_.begin() + static_cast<long>(top), candidates_.begin() + static_cast<long>(target),
                         candidates_.end(), better);
        threshold_ = std::max(W_MIN, 0.9f * candidates_[target].key);
    } else {
        threshold_ = t;
    }
    std::sort(candidates_.begin(), candidates_.begin() + static_cast<long>(top), better);
    size_t sorted = top;
    std::unordered_map<int32_t, int> pending;  // expansions per node in this batch (the beam cap)
    size_t nodes = 0, edges = 0;
    for (size_t i = 0; i < n && static_cast<int>(out.size()) < count; ++i) {
        if (i == sorted) {  // some were turned away: the next best, in order
            sorted = std::min(n, sorted + static_cast<size_t>(count));
            std::partial_sort(candidates_.begin() + static_cast<long>(i), candidates_.begin() + static_cast<long>(sorted),
                              candidates_.end(), better);
        }
        const Action& a = candidates_[i];
        if (a.kind == EXPAND && params_.beam > 0 && tree_.node(a.node).expanded + pending[a.node] >= params_.beam)
            continue;
        if (a.kind != PROBE) {
            const size_t need = a.kind == EXPAND ? static_cast<size_t>(params_.max_stored + 1)
                                                 : tree_.node(a.node).edge_count + static_cast<size_t>(params_.k_store);
            if (!tree_.fits(reserved_nodes_ + nodes + (a.kind == EXPAND), reserved_edges_ + edges + need)) {
                storage_full_ = true;  // the next redistribution collapses; this action waits
                continue;
            }
            nodes += a.kind == EXPAND;
            edges += need;
            if (a.kind == EXPAND) ++pending[a.node];
        }
        out.push_back(a);
    }
    selected_nodes_ = nodes;
    selected_edges_ = edges;
}

// ---------------------------------------------------------------------------------------------------------
// One batch: replay and encode (CPU threads), the two network actions (GPU), apply and back up

void Search::fill_expansion(chess::Board& board, const chess::Movelist& moves, Work& w) const {
    encode(board, w.tokens, EpMode::Legal);
    const size_t n = moves.size();
    const bool children = net_.reads_children();
    w.moves.resize(n);
    w.flags.resize(n);
    w.children.resize(children ? n * POSITION_WIDTH : 0);
    w.diffs.resize(n);
    uint8_t child[POSITION_WIDTH], touched[16];
    for (size_t i = 0; i < n; ++i) {
        const chess::Move move = moves[static_cast<int>(i)];
        w.moves[i] = move.move();
        w.flags[i] = move_flags(board, move);
        int count = 0;
        child_tokens(w.tokens, board, move, child, touched, count);  // the parent's tokens, patched
        move_diff_at(w.tokens, child, touched, count, 0, w.diffs[i]);
        if (children) std::memcpy(&w.children[i * POSITION_WIDTH], child, POSITION_WIDTH);
    }
}

void Search::prepare(Work& w) const {
    const auto t0 = Clock::now();
    chess::Board board = root_board_;
    std::vector<uint16_t> path;
    tree_.path(w.a.node, path);
    for (uint16_t m : path) board.makeMove(chess::Move(m));
    w.status = NET;
    w.cached = -1;
    w.t_moves = w.t_encode = 0;
    chess::Movelist moves;
    if (w.a.kind == REEXPAND) {
        w.hash = board.hash();
        const auto t1 = Clock::now();
        playable_moves(board, moves);
        const auto t2 = Clock::now();
        fill_expansion(board, moves, w);
        w.t_replay = std::chrono::duration<float>(t1 - t0).count();
        w.t_moves = std::chrono::duration<float>(t2 - t1).count();
        w.t_encode = std::chrono::duration<float>(Clock::now() - t2).count();
        return;
    }
    const chess::Move move(tree_.edges(w.a.node)[w.a.slot].move);
    const int passed = is_double_push(board, move) ? (move.from().index() + move.to().index()) / 2 : -1;
    board.makeMove(move);
    w.hash = board.hash();
    const auto t1 = Clock::now();
    w.t_replay = std::chrono::duration<float>(t1 - t0).count();
    float value;
    const bool over = game_over(board, moves, value);
    const auto t2 = Clock::now();
    w.t_moves = std::chrono::duration<float>(t2 - t1).count();
    if (over) {
        w.status = TERMINAL;
        w.terminal = negate_value(value);
        return;
    }
    if (w.a.kind == PROBE) {
        encode(board, w.tokens, EpMode::AfterDoublePush, passed);
        w.t_encode = std::chrono::duration<float>(Clock::now() - t2).count();
        return;
    }
    const int32_t hit = tree_.cached(w.hash);
    if (hit >= 0) {
        w.status = CACHED;
        w.cached = hit;
        return;
    }
    fill_expansion(board, moves, w);
    w.t_encode = std::chrono::duration<float>(Clock::now() - t2).count();
}

void Search::stage(const std::vector<Action>& actions, Batch& b) {
    const int count = static_cast<int>(actions.size());
    b.count = count;
    b.nodes = selected_nodes_;
    b.edges = selected_edges_;
    if (static_cast<int>(b.work.size()) < count) b.work.resize(static_cast<size_t>(count));
    auto t0 = Clock::now();
    for (int i = 0; i < count; ++i) {
        const Action& a = actions[static_cast<size_t>(i)];
        b.work[static_cast<size_t>(i)].a = a;
        if (a.kind == EXPAND) ++tree_.node(a.node).expanded;  // reserved for the beam cap
        tree_.edges(a.node)[a.slot].flags |= INFLIGHT;
    }
#pragma omp parallel for num_threads(params_.threads) schedule(dynamic, 8)
    for (int i = 0; i < count; ++i) prepare(b.work[static_cast<size_t>(i)]);
    const auto tp = Clock::now();
    for (int i = 0; i < count; ++i) {
        const Work& w = b.work[static_cast<size_t>(i)];
        stats_.replay_seconds += w.t_replay;
        stats_.moves_seconds += w.t_moves;
        stats_.encode_seconds += w.t_encode;
    }

    // Network batches. A position reached twice in one batch waits for the first (then it is a cache hit).
    std::unordered_set<uint64_t> seen;
    b.probe_boards.clear();
    b.parents.clear();
    b.children.clear();
    b.diffs.clear();
    int probes = 0, boards = 0;
    for (int i = 0; i < count; ++i) {
        Work& w = b.work[static_cast<size_t>(i)];
        if (w.status != NET) continue;
        if (w.a.kind == PROBE) {
            w.net_index = probes++;
            b.probe_boards.insert(b.probe_boards.end(), w.tokens, w.tokens + POSITION_WIDTH);
            continue;
        }
        if (w.a.kind == EXPAND && !seen.insert(w.hash).second) {
            w.status = DEFERRED;
            continue;
        }
        w.net_index = boards;
        w.move_offset = static_cast<int32_t>(b.diffs.size());
        b.parents.insert(b.parents.end(), w.tokens, w.tokens + POSITION_WIDTH);
        b.children.insert(b.children.end(), w.children.begin(), w.children.end());
        for (MoveDiff d : w.diffs) {
            d.parent = boards;
            b.diffs.push_back(d);
        }
        ++boards;
    }
    b.probes = probes;
    b.boards = boards;
    b.probe_v.resize(static_cast<size_t>(probes));
    b.expand_v.resize(static_cast<size_t>(boards));
    b.expand_q.resize(b.diffs.size());
    auto t1 = Clock::now();
    stats_.prepare_seconds += std::chrono::duration<double>(t1 - t0).count();
    stats_.pack_seconds += std::chrono::duration<double>(t1 - tp).count();
}

void Search::gpu_loop() {
    std::unique_lock<std::mutex> lock(gpu_mutex_);
    for (;;) {
        gpu_cv_.wait(lock, [this] { return gpu_quit_ || gpu_job_ != nullptr; });
        if (gpu_quit_) return;
        Batch& b = *gpu_job_;
        lock.unlock();
        const auto t0 = Clock::now();
        if (b.probes) net_.evaluate(b.probe_boards.data(), b.probes, b.probe_v.data());
        if (b.boards)
            net_.expand(b.parents.data(), b.boards, b.children.data(), b.diffs.data(), static_cast<int>(b.diffs.size()),
                        b.expand_v.data(), b.expand_q.data());
        b.net_seconds = since(t0);
        lock.lock();
        gpu_job_ = nullptr;
        gpu_done_ = true;
        gpu_cv_.notify_all();
    }
}

void Search::launch(Batch& b) {
    {
        std::lock_guard<std::mutex> lock(gpu_mutex_);
        gpu_job_ = &b;
        gpu_done_ = false;
    }
    gpu_cv_.notify_all();
    inflight_ = &b;
    reserved_nodes_ = b.nodes;
    reserved_edges_ = b.edges;
}

void Search::wait_gpu() {
    const auto t0 = Clock::now();
    std::unique_lock<std::mutex> lock(gpu_mutex_);
    gpu_cv_.wait(lock, [this] { return gpu_done_; });
    stats_.wait_seconds += since(t0);
}

void Search::complete(Batch& b) {
    const auto t1 = Clock::now();
    stats_.net_seconds += b.net_seconds;
    if (inflight_ == &b) {
        inflight_ = nullptr;
        reserved_nodes_ = reserved_edges_ = 0;
    }
#pragma omp parallel for num_threads(params_.threads) schedule(dynamic, 16)
    for (int i = 0; i < b.count; ++i) digest(b.work[static_cast<size_t>(i)], b);
    for (int i = 0; i < b.count; ++i) apply(b.work[static_cast<size_t>(i)], b);
    const auto t2 = Clock::now();
    flush();
    stats_.backup_seconds += since(t2);
    stats_.apply_seconds += since(t1);
    ++stats_.batches;
    stats_.peak_storage = std::max(stats_.peak_storage, tree_.used());
}

void Search::drain() {
    if (inflight_) finish(*inflight_);
}

void Search::run_batch(const std::vector<Action>& actions) {
    if (actions.empty()) return;
    drain();
    Batch& b = batches_[next_batch_];
    next_batch_ ^= 1;
    stage(actions, b);
    launch(b);
    finish(b);
}

float Search::make_edges(int n, const uint16_t* moves, const uint8_t* flags, const float* q, float v, bool all,
                        float tail_q, std::vector<Edge>& out) const {
    int order[Tree::MAX_EDGES];
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order, order + n, [&](int a, int b) { return q[a] > q[b]; });
    out.clear();
    float best = -MATE, tail = tail_q;
    bool rest = tail_q > -MATE;
    for (int i = 0; i < n; ++i) {
        const int j = order[i];
        if (all || i < params_.k_store || (flags[j] && static_cast<int>(out.size()) < params_.max_stored)) {
            out.push_back(Edge{moves[j], flags[j], PRIOR, q[j], q[j], 0.f, 0.f, {-1}});
            best = std::max(best, q[j]);
        } else {
            tail = rest ? std::max(tail, q[j]) : q[j];
            rest = true;
        }
    }
    if (rest) out.push_back(Edge{0, 0, TAIL, tail, tail, 0.f, 0.f, {-1}});
    return std::fabs(v - best);
}

void Search::digest(Work& w, const Batch& b) const {
    if (w.a.kind != EXPAND || (w.status != NET && w.status != CACHED)) return;
    uint16_t moves[Tree::MAX_EDGES];
    uint8_t flags[Tree::MAX_EDGES];
    float q[Tree::MAX_EDGES];
    int n = 0;
    float tail_q = -MATE;
    if (w.status == NET) {
        w.v_logit = logit(b.expand_v[static_cast<size_t>(w.net_index)]);
        n = static_cast<int>(w.moves.size());
        for (int i = 0; i < n; ++i) {
            moves[i] = w.moves[static_cast<size_t>(i)];
            flags[i] = w.flags[static_cast<size_t>(i)];
            q[i] = logit(b.expand_q[static_cast<size_t>(w.move_offset + i)]);
        }
    } else {  // the network's outputs for the same position: moves, flags and q (not its search results)
        const Node& src = tree_.node(w.cached);
        const Edge* se = tree_.edges(w.cached);
        w.v_logit = src.v;
        for (int j = 0; j < src.edge_count; ++j) {
            if (se[j].state == TAIL) {
                tail_q = se[j].q;
                continue;
            }
            moves[n] = se[j].move;
            flags[n] = se[j].flags & static_cast<uint8_t>(~INFLIGHT);
            q[n] = se[j].q;
            ++n;
        }
    }
    w.complexity = make_edges(n, moves, flags, q, w.v_logit, false, tail_q, w.edges);
}

int32_t Search::build_node(int32_t parent, uint16_t slot, uint64_t hash, float v, const std::vector<Edge>& edges,
                           float complexity) {
    const int32_t index = tree_.new_node(static_cast<int>(edges.size()), parent, slot);
    Node& node = tree_.node(index);
    node.hash = hash;
    node.v = v;
    node.complexity = complexity;
    std::copy(edges.begin(), edges.end(), tree_.edges(index));
    tree_.remember(hash, index);
    return index;
}

void Search::reexpand(int32_t index, const Work& w) {
    const int old = tree_.node(index).edge_count;
    std::unordered_set<uint16_t> stored;
    for (int j = 0; j < old - 1; ++j) stored.insert(tree_.edges(index)[j].move);
    std::vector<int> rest;
    for (size_t i = 0; i < w.moves.size(); ++i)
        if (!stored.count(w.moves[i])) rest.push_back(static_cast<int>(i));
    std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return w.q[a] > w.q[b]; });
    const int take = std::min<int>(params_.k_store, static_cast<int>(rest.size()));
    const bool more = static_cast<int>(rest.size()) > take;
    tree_.resize_edges(index, old - 1 + take + more);
    Edge* e = tree_.edges(index);
    for (int i = 0; i < take; ++i) {
        const int j = rest[static_cast<size_t>(i)];
        const float ql = logit(w.q[j]);
        e[old - 1 + i] = Edge{w.moves[j], w.flags[j], PRIOR, ql, ql, 0.f, 0.f, {-1}};
    }
    if (more) {
        const float ql = logit(w.q[rest[static_cast<size_t>(take)]]);
        e[old - 1 + take] = Edge{0, 0, TAIL, ql, ql, 0.f, 0.f, {-1}};
    }
}

void Search::apply(Work& w, const Batch& b) {
    const Action& a = w.a;
    tree_.edges(a.node)[a.slot].flags &= static_cast<uint8_t>(~INFLIGHT);
    // An expansion reserved a child for the beam cap at staging; it gives it back if no child is built.
    if (a.kind == EXPAND && (w.status == DEFERRED || w.status == TERMINAL)) --tree_.node(a.node).expanded;
    if (w.status == DEFERRED) {  // selected again next batch, then a cache hit
        ++stats_.deferred;
        return;
    }
    if (a.kind == PROBE) {
        Edge& e = tree_.edges(a.node)[a.slot];
        if (w.status == TERMINAL) {
            e.state = PROVEN;
            e.mu = w.terminal;
            e.sigma = 0;
            ++stats_.terminals;
        } else {
            const float target = -logit(b.probe_v[static_cast<size_t>(w.net_index)]);
            learn_sigma(target, e.q);
            e.mu = params_.probe_weight * target + (1 - params_.probe_weight) * e.q;
            e.state = PROBED;
        }
        ++stats_.probes;
        add_effort(a.node, params_.probe_cost);
        mark(a.node);
        return;
    }
    if (a.kind == REEXPAND) {
        w.v = b.expand_v[static_cast<size_t>(w.net_index)];
        w.q.assign(b.expand_q.begin() + w.move_offset, b.expand_q.begin() + w.move_offset + w.moves.size());
        reexpand(a.node, w);
        ++stats_.reexpansions;
        add_effort(a.node, params_.expand_cost);
        update_node(a.node);
        mark(a.node);
        return;
    }

    // EXPAND
    Edge& e = tree_.edges(a.node)[a.slot];
    if (w.status == TERMINAL) {
        e.state = PROVEN;
        e.mu = w.terminal;
        e.sigma = 0;
        ++stats_.terminals;
        add_effort(a.node, params_.probe_cost);
        mark(a.node);
        return;
    }
    const uint8_t was = e.state;
    const float q = e.q, summary_mu = e.mu, summary_sigma = e.sigma;
    const float summary_effort = was == COLLAPSED ? e.summary_effort : 0.f;
    const int32_t c = build_node(a.node, a.slot, w.hash, w.v_logit, w.edges, w.complexity);
    if (w.status == CACHED) ++stats_.cache_hits;
    else ++stats_.expansions;
    Edge& edge = tree_.edges(a.node)[a.slot];  // the arenas may have moved
    edge.state = EXPANDED;
    edge.child = c;
    Node& child = tree_.node(c);
    learn_sigma(-child.v, q);
    if (was == COLLAPSED) {
        child.summary_mu = negate_value(summary_mu);
        child.summary_sigma = summary_sigma;
        child.summary_effort = summary_effort;
        child.effort = summary_effort;
    }
    child.effort += params_.expand_cost;
    mark(c);  // its beliefs come with the backup (which also takes its first snapshot)
    stats_.max_depth = std::max<int>(stats_.max_depth, child.depth);
    add_effort(a.node, params_.expand_cost);
    mark(a.node);
}

// ---------------------------------------------------------------------------------------------------------
// The root

void Search::expand_root() {
    Batch& b = batches_[0];
    if (b.work.empty()) b.work.resize(1);
    Work& w = b.work[0];
    chess::Board board = root_board_;
    chess::Movelist moves;
    playable_moves(board, moves);
    fill_expansion(board, moves, w);
    float v = 0;
    w.q.resize(w.moves.size());
    net_.expand(w.tokens, 1, w.children.data(), w.diffs.data(), static_cast<int>(w.diffs.size()), &v, w.q.data());
    for (float& x : w.q) x = logit(x);
    const float complexity = make_edges(static_cast<int>(w.moves.size()), w.moves.data(), w.flags.data(), w.q.data(),
                                        logit(v), true, -MATE, w.edges);
    tree_.root = build_node(-1, 0, board.hash(), logit(v), w.edges, complexity);
    Node& root = tree_.node(tree_.root);
    root.effort = params_.expand_cost;
    stats_.effort = params_.expand_cost;
    ++stats_.expansions;
    update_node(tree_.root);
    root.mu_snap = root.mu;
    root.effort_snap = root.effort;
    root_share_.assign(root.edge_count, 1.f / static_cast<float>(root.edge_count));
}

int Search::final_choice() const {
    const int lead = leader();
    if (params_.final_rule == 0) return lead;
    const Node& r = tree_.node(tree_.root);
    const Edge* e = tree_.edges(tree_.root);
    const float best_p = sigmoid(edge_belief(r, e[lead]).mu);
    int pick = lead;
    float best = -1e30f;
    for (int j = 0; j < r.edge_count; ++j) {
        const Belief b = edge_belief(r, e[j]);
        if (b.proven && is_win(b.mu)) return j;  // a proven win is played
        float key;
        if (params_.final_rule == 1) {
            key = b.mu - params_.final_z * b.sigma;
        } else {
            if (sigmoid(b.mu) < best_p - params_.final_margin) continue;
            key = e[j].state == EXPANDED ? tree_.node(e[j].child).effort : 0.f;
        }
        if (key > best) {
            best = key;
            pick = j;
        }
    }
    return pick;
}

chess::Move Search::prior_best() {
    stats_ = {};
    tree_.clear();
    chess::Movelist moves;
    playable_moves(root_board_, moves);
    if (moves.empty()) return chess::Move(chess::Move::NO_MOVE);
    expand_root();
    return chess::Move(tree_.edges(tree_.root)[0].move);  // the root's edges are sorted by q
}

int Search::leader() const {
    const Node& r = tree_.node(tree_.root);
    const Edge* e = tree_.edges(tree_.root);
    int best = 0;
    float best_mu = -2 * MATE, best_effort = -1;
    for (int j = 0; j < r.edge_count; ++j) {
        const Belief b = edge_belief(r, e[j]);
        const float effort = e[j].state == EXPANDED ? tree_.node(e[j].child).effort : 0.f;
        if (b.mu > best_mu + 1e-6f || (b.mu > best_mu - 1e-6f && effort > best_effort)) {
            best = j;
            best_mu = b.mu;
            best_effort = effort;
        }
    }
    return best;
}

void Search::plan_root() {
    const Node& r = tree_.node(tree_.root);
    const Edge* e = tree_.edges(tree_.root);
    const int k = r.edge_count;
    std::vector<float> m(k), s(k), p(k);
    std::vector<char> proven(k);
    for (int j = 0; j < k; ++j) {
        const Belief b = edge_belief(r, e[j]);
        m[j] = b.mu;
        s[j] = b.sigma;
        p[j] = b.proven ? b.mu : b.mu + std::clamp(b.trend, -params_.t_max, params_.t_max);
        proven[j] = b.proven;
    }
    root_pi_.assign(k, 0.f);
    prob_of_best(m.data(), s.data(), k, root_pi_.data());
    const int lead = leader();
    // Viable: a real chance to be best, or close to the leader. Proven moves need no effort.
    std::vector<int> viable;
    const float lead_p = sigmoid(m[lead]);
    for (int j = 0; j < k; ++j)
        if (!proven[j] && (root_pi_[j] >= params_.pi_viable || sigmoid(m[j]) >= lead_p - params_.margin))
            viable.push_back(j);
    // Challenger: the viable move most likely to beat the leader (projected values).
    int challenger = -1;
    float best_chance = -1;
    for (int j : viable) {
        if (j == lead) continue;
        const float var = s[j] * s[j] + s[lead] * s[lead];
        const float chance = var > 0 ? Phi((p[j] - p[lead]) / std::sqrt(var)) : (p[j] >= p[lead] ? 1.f : 0.f);
        if (chance > best_chance) {
            best_chance = chance;
            challenger = j;
        }
    }
    root_share_.assign(k, 0.f);
    // Moves that are not viable keep effort in proportion to their chance of being best (below the floor), so
    // a move the prior underrates can still be found; viable ones get at least the floor.
    float rest = 0;
    for (int j = 0; j < k; ++j) {
        if (proven[j] || std::find(viable.begin(), viable.end(), j) != viable.end()) continue;
        root_share_[j] = std::min(root_pi_[j], params_.share_min);
        rest += root_share_[j];
    }
    if (rest > 0.25f) {
        for (float& x : root_share_) x *= 0.25f / rest;
        rest = 0.25f;
    }
    const bool lead_open = !proven[lead];
    const int others = static_cast<int>(viable.size()) - lead_open - (challenger >= 0);
    const float floor = others > 0 ? std::min(params_.share_min, 0.5f * (1 - rest) / static_cast<float>(others)) : 0.f;
    const float contested = 1.f - rest - floor * static_cast<float>(std::max(others, 0));
    for (int j : viable) root_share_[j] = floor;
    if (lead_open && challenger >= 0) {
        root_share_[lead] = params_.beta * contested;
        root_share_[challenger] = (1 - params_.beta) * contested;
    } else if (lead_open) {
        root_share_[lead] = contested;
    } else if (challenger >= 0) {
        root_share_[challenger] = contested;
    }
    const bool changed = last_leader_ >= 0 && lead != last_leader_;
    if (changed) ++stats_.best_changes;
    last_leader_ = lead;
    unstable_ = changed || root_pi_[lead] < params_.pi_unstable;
    decided_ = root_pi_[lead] >= params_.pi_stop;
    solved_ = r.proven || (proven[lead] && is_win(m[lead])) ||
              std::all_of(root_share_.begin(), root_share_.end(), [](float x) { return x <= 0; });
}

// ---------------------------------------------------------------------------------------------------------
// Redistribution (section 9) and storage (section 5b)

void Search::refresh(int32_t root) {
    std::vector<std::pair<int32_t, bool>> stack{{root, false}};
    while (!stack.empty()) {
        const auto [index, done] = stack.back();
        stack.pop_back();
        if (done) {
            update_node(index);
            continue;
        }
        stack.emplace_back(index, true);
        const Node& n = tree_.node(index);
        const Edge* e = tree_.edges(index);
        for (int j = 0; j < n.edge_count; ++j)
            if (e[j].state == EXPANDED) stack.emplace_back(e[j].child, false);
    }
}

void Search::collapse_edge(int32_t index, uint16_t slot) {
    Edge& e = tree_.edges(index)[slot];
    const int32_t c = e.child;
    const Belief b = edge_belief(tree_.node(index), e);
    const float effort = tree_.node(c).effort;
    e.mu = b.mu;
    e.sigma = b.proven ? 0.f : b.sigma;
    e.trend = b.trend;
    if (b.proven) {
        e.state = PROVEN;
        e.child = -1;
    } else {
        e.state = COLLAPSED;
        e.summary_effort = effort;
    }
    tree_.free_subtree(c);
    --tree_.node(index).expanded;
    mark(index);
    ++stats_.collapses;
}

void Search::collapse(size_t target) {
    struct Item {
        float w;
        int depth;
        int32_t node;
        uint16_t slot;
    };
    std::vector<Item> items;
    std::vector<std::pair<int32_t, float>> stack{{tree_.root, 1.f}};
    float a[Tree::MAX_EDGES];
    while (!stack.empty()) {
        const auto [index, w_node] = stack.back();
        stack.pop_back();
        allocation(index, a);
        const Node& n = tree_.node(index);
        const Edge* e = tree_.edges(index);
        for (int j = 0; j < n.edge_count; ++j) {
            if (e[j].state != EXPANDED) continue;
            const float w = w_node * a[j];
            items.push_back({w, n.depth, index, static_cast<uint16_t>(j)});
            stack.emplace_back(e[j].child, w);
        }
    }
    // Lowest weight first; among equals, the deepest (smallest) subtrees.
    std::sort(items.begin(), items.end(), [](const Item& x, const Item& y) {
        return x.w != y.w ? x.w < y.w : x.depth > y.depth;
    });
    for (const Item& it : items) {
        if (tree_.used() <= target) break;
        if (!tree_.node(it.node).live || tree_.edges(it.node)[it.slot].state != EXPANDED) continue;
        collapse_edge(it.node, it.slot);
    }
}

void Search::redistribute(double elapsed) {
    drain();  // it changes and frees nodes the batch in flight refers to
    const auto t0 = Clock::now();
    // 1. Learn trend and volatility where effort grew; those nodes (and, through flush, their ancestors) get new
    // beliefs. When the learned sigma_q has drifted, every node is recomputed.
    const bool full = std::fabs(sigma_q_ - sigma_q_refreshed_) > params_.sigma_refresh * sigma_q_refreshed_;
    // A node learns once its effort grew by trend_growth (log2 of the growth divides the change, so a small
    // growth would make a noisy trend); until then its snapshot stays and the change accumulates.
    learned_.clear();
    for (const int32_t i : touched_) {
        Node& n = tree_.node(i);
        if (!n.live || !n.touched) continue;  // freed (or freed and reused) since
        n.touched = 0;
        if (n.proven) {
            n.trend = n.volatility = 0;
            learned_.push_back(i);
        } else if (n.effort_snap > 0 && n.effort >= n.effort_snap * (1 + params_.trend_growth)) {
            const float change = n.mu - n.mu_snap;
            const float growth = std::log2(n.effort / n.effort_snap);
            const float trend = params_.trend_ema * n.trend + (1 - params_.trend_ema) * change / growth;
            const float volatility =
                params_.volatility_ema * n.volatility + (1 - params_.volatility_ema) * std::fabs(change);
            // Recompute only where it matters: the node's sigma (volatility) and its parent's split (trend).
            const bool moved = std::fabs(trend - n.trend) > 1e-3f || std::fabs(volatility - n.volatility) > 1e-3f;
            n.trend = trend;
            n.volatility = volatility;
            learned_.push_back(i);
            if (moved && !full) {
                mark(i);
                if (n.parent >= 0) mark(n.parent);
            }
        }
    }
    touched_.clear();
    // 2. Beliefs bottom-up with the new volatility and trends, then new snapshots where a node learned.
    const auto t1 = Clock::now();
    if (full) {
        refresh(tree_.root);
        ++stats_.full_refreshes;
        sigma_q_refreshed_ = sigma_q_;
    } else {
        flush();
    }
    for (const int32_t i : learned_) {
        Node& n = tree_.node(i);
        n.mu_snap = n.mu;
        n.effort_snap = n.effort;
    }
    stats_.refresh_seconds += since(t1);
    // 3. The root plan, 4. storage.
    plan_root();
    const auto tc = Clock::now();
    if (storage_full_ || tree_.used() > static_cast<size_t>(params_.high_water * static_cast<float>(tree_.budget()))) {
        collapse(static_cast<size_t>(params_.low_water * static_cast<float>(tree_.budget())));
        flush();
    }
    storage_full_ = false;
    stats_.collapse_seconds += since(tc);
    effort_at_epoch_ = tree_.node(tree_.root).effort;
    batches_since_epoch_ = 0;
    ++stats_.redistributions;
    stats_.redistribute_seconds += since(t0);
    (void)elapsed;
}

// ---------------------------------------------------------------------------------------------------------
// The search loop

chess::Move Search::run(const Limits& limits, const std::atomic<bool>* stop, const Info& info) {
    start_ = Clock::now();
    stats_ = {};
    tree_.clear();
    tree_.set_budget(params_.storage_bytes);
    touched_.clear();
    threshold_ = 0;
    inflight_ = nullptr;
    reserved_nodes_ = reserved_edges_ = 0;
    decided_ = solved_ = storage_full_ = false;
    unstable_ = true;
    last_leader_ = -1;
    batches_since_epoch_ = 0;
    sigma_q_refreshed_ = 0;

    chess::Movelist moves;
    playable_moves(root_board_, moves);
    if (moves.empty()) return chess::Move(chess::Move::NO_MOVE);
    expand_root();
    const int root_moves = tree_.node(tree_.root).edge_count;
    auto out_of_budget = [&] {
        if (stop && stop->load()) return true;
        if (limits.nodes > 0 && stats_.evaluations() >= limits.nodes) return true;
        if (limits.maximum > 0 && since(start_) >= limits.maximum) return true;
        return false;
    };

    if (root_moves > 1 || limits.infinite) {
        // Every root move expanded, then two plies under the best three when the budget allows.
        std::vector<Action> first;
        for (int j = 0; j < root_moves; ++j)
            first.push_back({1.f, 1.f, 1.f, tree_.root, static_cast<uint16_t>(j), EXPAND});
        if (limits.nodes > 0) first.resize(std::min<size_t>(first.size(), static_cast<size_t>(std::max<int64_t>(limits.nodes - 1, 1))));
        run_batch(first);
        if (limits.nodes == 0 || limits.nodes >= 20 * static_cast<int64_t>(root_moves)) {
            std::vector<int> order(static_cast<size_t>(root_moves));
            std::iota(order.begin(), order.end(), 0);
            const Node& r = tree_.node(tree_.root);
            std::sort(order.begin(), order.end(), [&](int x, int y) {
                return edge_belief(r, tree_.edges(tree_.root)[x]).mu > edge_belief(r, tree_.edges(tree_.root)[y]).mu;
            });
            std::vector<Action> second;
            for (int i = 0; i < std::min(3, root_moves); ++i) {
                const Edge& e = tree_.edges(tree_.root)[order[static_cast<size_t>(i)]];
                if (e.state != EXPANDED) continue;
                const Node& c = tree_.node(e.child);
                const int width = params_.beam > 0 ? std::min<int>(params_.beam, c.edge_count) : c.edge_count;
                for (int j = 0; j < width; ++j)
                    if (tree_.edges(e.child)[j].state == PRIOR)
                        second.push_back({1.f, 1.f, 1.f, e.child, static_cast<uint16_t>(j), EXPAND});
            }
            run_batch(second);
        }
        redistribute(since(start_));
    } else {
        plan_root();
    }

    double last_info = 0;
    while (root_moves > 1 || limits.infinite) {
        if (out_of_budget()) break;
        const double elapsed = since(start_);
        if (!limits.infinite) {
            if (solved_) break;
            if (limits.nominal > 0) {
                if (decided_ && elapsed >= limits.minimum) break;
                if (elapsed >= limits.nominal && !unstable_) break;
            }
        }
        int count = std::clamp(static_cast<int>(stats_.effort / 4), 64, params_.batch);
        if (limits.nodes > 0) {
            const int64_t left = limits.nodes - stats_.evaluations() - (inflight_ ? inflight_->count : 0);
            if (left <= 0) {  // the batch in flight may end the search
                drain();
                continue;
            }
            count = static_cast<int>(std::min<int64_t>(count, left));
        }
        std::vector<Action> actions;
        const auto ts = Clock::now();
        select(count, actions);
        stats_.select_seconds += since(ts);
        if (actions.empty()) {
            if (inflight_) {  // its results may open new actions
                drain();
                continue;
            }
            redistribute(elapsed);  // collapses when storage is full
            select(count, actions);
            if (actions.empty()) break;  // every line is proven, cut or out of storage
        }
        // The pipeline: this batch is prepared while the GPU evaluates the previous one, goes to the GPU, and
        // the previous one is applied while the GPU evaluates this one.
        Batch& batch = batches_[next_batch_];
        next_batch_ ^= 1;
        stage(actions, batch);
        Batch* previous = inflight_;
        wait_gpu();
        launch(batch);
        if (previous) complete(*previous);
        ++batches_since_epoch_;
        const float effort = tree_.node(tree_.root).effort;
        // An epoch: effort grew by epoch_growth, or epoch_batches batches passed and it grew by at least 15%
        // (each redistribution touches the whole tree, so epochs must stay geometric; and deterministic, so that
        // `go nodes` is reproducible).
        const bool due = batches_since_epoch_ >= params_.epoch_batches && effort >= 1.15f * effort_at_epoch_;
        if (effort >= (1 + params_.epoch_growth) * effort_at_epoch_ || due || storage_full_ ||
            tree_.used() > static_cast<size_t>(params_.high_water * static_cast<float>(tree_.budget())))
            redistribute(since(start_));
        if (info && since(start_) - last_info >= 1.0) {
            last_info = since(start_);
            info(report(multipv_ > 1));
        }
    }
    drain();
    plan_root();
    stats_.seconds = since(start_);
    if (info) info(report(multipv_ > 1));
    return chess::Move(tree_.edges(tree_.root)[final_choice()].move);
}

// ---------------------------------------------------------------------------------------------------------
// Reporting

std::vector<chess::Move> Search::principal_line(int32_t index, int slot) const {
    std::vector<chess::Move> line;
    while (line.size() < 64) {
        const Edge& e = tree_.edges(index)[slot];
        if (e.state == TAIL) break;
        line.emplace_back(e.move);
        if (e.state != EXPANDED) break;
        index = e.child;
        const Node& n = tree_.node(index);
        if (n.edge_count == 0) break;
        float best = -2 * MATE;
        for (int j = 0; j < n.edge_count; ++j) {
            const float mu = edge_belief(n, tree_.edges(index)[j]).mu;
            if (mu > best) {
                best = mu;
                slot = j;
            }
        }
    }
    return line;
}

std::vector<RootLine> Search::root_lines() const {
    std::vector<RootLine> lines;
    if (tree_.root < 0) return lines;
    const Node& r = tree_.node(tree_.root);
    const Edge* e = tree_.edges(tree_.root);
    for (int j = 0; j < r.edge_count; ++j) {
        const Belief b = edge_belief(r, e[j]);
        RootLine line;
        line.move = chess::Move(e[j].move);
        line.mu = b.mu;
        line.sigma = b.sigma;
        line.trend = b.trend;
        line.proven = b.proven;
        line.pi = j < static_cast<int>(root_pi_.size()) ? root_pi_[j] : 0.f;
        line.share = j < static_cast<int>(root_share_.size()) ? root_share_[j] : 0.f;
        line.viable = line.share > 0;
        line.effort = e[j].state == EXPANDED ? tree_.node(e[j].child).effort
                      : e[j].state == COLLAPSED ? e[j].summary_effort : 0.f;
        line.pv = principal_line(tree_.root, j);
        lines.push_back(std::move(line));
    }
    const int lead = leader();
    std::stable_sort(lines.begin(), lines.end(), [&](const RootLine& x, const RootLine& y) {
        if (x.move == chess::Move(e[lead].move)) return y.move != x.move;
        if (y.move == chess::Move(e[lead].move)) return false;
        return x.mu > y.mu;
    });
    return lines;
}

std::string Search::report(bool multipv) const {
    std::ostringstream out;
    const double seconds = std::max(since(start_), 1e-6);
    const auto lines = root_lines();
    const int64_t nodes = stats_.evaluations();
    const int hashfull = static_cast<int>(std::min<size_t>(1000, tree_.used() * 1000 / std::max<size_t>(tree_.budget(), 1)));
    const int count = multipv ? std::max(1, multipv_) : 1;
    for (int i = 0; i < count && i < static_cast<int>(lines.size()); ++i) {
        const RootLine& l = lines[static_cast<size_t>(i)];
        if (i > 0 && !l.viable) break;
        out << "info depth " << l.pv.size() << " seldepth " << stats_.max_depth + 1;
        if (multipv) out << " multipv " << i + 1;
        out << " score " << score_text(l.mu) << " nodes " << nodes << " nps "
            << static_cast<int64_t>(static_cast<double>(nodes) / seconds) << " hashfull " << hashfull << " time "
            << static_cast<int64_t>(seconds * 1000) << " pv";
        for (const chess::Move& m : l.pv) out << ' ' << chess::uci::moveToUci(m);
        out << '\n';
    }
    out << "info string plan";
    for (const RootLine& l : lines) {
        if (!l.viable && !l.proven && &l != &lines.front()) continue;
        char buffer[160];
        std::snprintf(buffer, sizeof buffer, " | %s share %.2f pi %.2f p %.3f sd %.2f trend %+.2f effort %.0f%s",
                      chess::uci::moveToUci(l.move).c_str(), l.share, l.pi, sigmoid(l.mu), l.sigma, l.trend, l.effort,
                      l.proven ? " proven" : "");
        out << buffer;
    }
    out << '\n';
    return out.str();
}

}  // namespace hybrid
