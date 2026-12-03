#include "playouts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "encode.hpp"

namespace hybrid {

namespace {

using Clock = std::chrono::steady_clock;

double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

uint64_t splitmix(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double uniform(uint64_t& state) { return static_cast<double>(splitmix(state) >> 11) * 0x1.0p-53; }

}  // namespace

void Playouts::finish(Game& g, double score) {
    g.done = true;
    PlayoutLine& line = lines_[static_cast<size_t>(g.root)];
    ++line.games;
    line.score += score;
    line.plies += g.plies;
    ++stats_.games;
}

chess::Move Playouts::run(const Limits& limits, const std::atomic<bool>* stop, const Info& info) {
    const double start = now();
    stats_ = {};
    lines_.clear();
    chess::Movelist root_moves;
    playable_moves(root_board_, root_moves);
    if (root_moves.empty()) return chess::Move(chess::Move::NO_MOVE);
    const int k = root_moves.size();
    for (int j = 0; j < k; ++j) lines_.push_back({root_moves[j]});
    const chess::Color root_side = root_board_.sideToMove();
    const int count = limits.nodes > 0 ? static_cast<int>(limits.nodes) : params_.games;

    std::vector<Game> games(static_cast<size_t>(std::max(count, k)));
    for (size_t i = 0; i < games.size(); ++i) {
        Game& g = games[i];
        g.root = static_cast<int>(i % static_cast<size_t>(k));
        g.board = root_board_;
        g.board.makeMove(root_moves[g.root]);
        g.plies = 1;
        g.rng = params_.seed * 0x2545F4914F6CDD1DULL + i;
    }
    const bool children = net_.reads_children();
    auto score_for_root = [&](chess::Color side, double side_score) {
        return side == root_side ? side_score : 1.0 - side_score;
    };
    std::vector<int> active;
    std::vector<uint8_t> parents, child_tokens_all;
    std::vector<MoveDiff> diffs;
    std::vector<int> offsets;
    std::vector<float> v, q;
    double last_info = 0;

    for (;;) {
        // Out of time (or stopped): every unfinished game is scored by its last V.
        const double elapsed = now() - start;
        const bool out = (stop && stop->load()) || (limits.maximum > 0 && elapsed >= limits.nominal);
        // 1. Game over? Else the inputs for its expansion (CPU threads).
#pragma omp parallel for num_threads(params_.threads) schedule(dynamic, 64)
        for (size_t i = 0; i < games.size(); ++i) {
            Game& g = games[i];
            if (g.done) continue;
            playable_moves(g.board, g.moves);
            if (g.moves.empty() || g.board.isHalfMoveDraw() || g.board.isInsufficientMaterial() ||
                g.board.isRepetition(1) || out)
                continue;  // resolved serially below
            encode(g.board, g.tokens, EpMode::Legal);
            g.diffs.resize(static_cast<size_t>(g.moves.size()));
            if (children) g.children.resize(static_cast<size_t>(g.moves.size()) * POSITION_WIDTH);
            uint8_t child[POSITION_WIDTH], touched[16];
            for (int m = 0; m < g.moves.size(); ++m) {
                int n = 0;
                child_tokens(g.tokens, g.board, g.moves[m], child, touched, n);
                move_diff_at(g.tokens, child, touched, n, 0, g.diffs[static_cast<size_t>(m)]);
                if (children) std::memcpy(&g.children[static_cast<size_t>(m) * POSITION_WIDTH], child, POSITION_WIDTH);
            }
        }
        active.clear();
        for (size_t i = 0; i < games.size(); ++i) {
            Game& g = games[i];
            if (g.done) continue;
            if (g.moves.empty()) {  // mate or stalemate
                const bool mate = g.board.inCheck();
                finish(g, mate ? score_for_root(g.board.sideToMove(), 0.0) : 0.5);
                ++(mate ? stats_.mates : stats_.draws);
            } else if (g.board.isHalfMoveDraw() || g.board.isInsufficientMaterial() || g.board.isRepetition(1)) {
                finish(g, 0.5);
                ++stats_.draws;
            } else if (out) {
                if (g.last >= 0) {
                    finish(g, g.last);
                    ++stats_.unfinished;
                } else {
                    g.done = true;
                }
            } else {
                active.push_back(static_cast<int>(i));
            }
        }
        if (active.empty()) break;

        // 2. One batch: V of every active game's position and q of its moves.
        parents.clear();
        diffs.clear();
        child_tokens_all.clear();
        offsets.assign(active.size() + 1, 0);
        for (size_t a = 0; a < active.size(); ++a) {
            Game& g = games[static_cast<size_t>(active[a])];
            parents.insert(parents.end(), g.tokens, g.tokens + POSITION_WIDTH);
            for (MoveDiff d : g.diffs) {
                d.parent = static_cast<int32_t>(a);
                diffs.push_back(d);
            }
            if (children) child_tokens_all.insert(child_tokens_all.end(), g.children.begin(), g.children.end());
            offsets[a + 1] = static_cast<int>(diffs.size());
        }
        v.resize(active.size());
        q.resize(diffs.size());
        const double t0 = now();
        net_.expand(parents.data(), static_cast<int>(active.size()), child_tokens_all.data(), diffs.data(),
                    static_cast<int>(diffs.size()), v.data(), q.data());
        stats_.net_seconds += now() - t0;
        stats_.plies += static_cast<int64_t>(active.size());

        // 3. Adjudicate, or sample a move and play it (CPU threads).
#pragma omp parallel for num_threads(params_.threads) schedule(dynamic, 64)
        for (size_t a = 0; a < active.size(); ++a) {
            Game& g = games[static_cast<size_t>(active[a])];
            const chess::Color side = g.board.sideToMove();
            const float value = v[a];
            g.last = static_cast<float>(score_for_root(side, value));
            const int winner = value >= params_.adjudicate ? static_cast<int>(side)
                               : value <= 1 - params_.adjudicate ? static_cast<int>(~side) : -1;
            g.streak = winner >= 0 && winner == g.streak_color ? g.streak + 1 : (winner >= 0 ? 1 : 0);
            g.streak_color = winner;
            if (g.streak >= params_.adjudicate_plies || g.plies >= params_.max_plies) continue;  // scored serially
            const int first = offsets[a], n = offsets[a + 1] - first;
            int pick = 0;
            if (params_.temperature <= 0) {
                for (int m = 1; m < n; ++m)
                    if (q[static_cast<size_t>(first + m)] > q[static_cast<size_t>(first + pick)]) pick = m;
            } else {
                float best = -1e9f, w[256];
                for (int m = 0; m < n; ++m) best = std::max(best, logit(q[static_cast<size_t>(first + m)]));
                double total = 0;
                for (int m = 0; m < n; ++m) {
                    w[m] = std::exp((logit(q[static_cast<size_t>(first + m)]) - best) / params_.temperature);
                    total += w[m];
                }
                double r = uniform(g.rng) * total;
                for (pick = 0; pick < n - 1; ++pick) {
                    r -= w[pick];
                    if (r <= 0) break;
                }
            }
            g.board.makeMove(g.moves[pick]);
            ++g.plies;
        }
        for (size_t a = 0; a < active.size(); ++a) {
            Game& g = games[static_cast<size_t>(active[a])];
            if (g.streak >= params_.adjudicate_plies) {
                finish(g, score_for_root(static_cast<chess::Color>(g.streak_color), 1.0));
                ++stats_.adjudicated;
            } else if (g.plies >= params_.max_plies) {
                finish(g, g.last);
                ++stats_.capped;
            }
        }
        if (info && now() - start - last_info >= 1.0) {
            last_info = now() - start;
            info(report(1));
        }
    }
    stats_.seconds = now() - start;
    if (info) info(report(1));
    return lines().front().move;
}

std::vector<PlayoutLine> Playouts::lines() const {
    std::vector<PlayoutLine> out = lines_;
    std::stable_sort(out.begin(), out.end(), [](const PlayoutLine& x, const PlayoutLine& y) {
        if (x.games == 0 || y.games == 0) return x.games > y.games;
        return x.mean() > y.mean();
    });
    return out;
}

std::string Playouts::report(int multipv) const {
    std::ostringstream out;
    const auto sorted = lines();
    const double seconds = std::max(stats_.seconds > 0 ? stats_.seconds : 1e-3, 1e-3);
    for (int i = 0; i < std::max(1, multipv) && i < static_cast<int>(sorted.size()); ++i) {
        const PlayoutLine& l = sorted[static_cast<size_t>(i)];
        const double p = std::clamp(l.mean(), 1e-4, 1 - 1e-4);
        out << "info depth 1 seldepth " << (l.games ? static_cast<int>(l.plies / l.games) : 0);
        if (multipv > 1) out << " multipv " << i + 1;
        out << " score cp " << std::lround(std::log(p / (1 - p)) * CP_PER_LOGIT) << " nodes " << stats_.plies
            << " nps " << static_cast<int64_t>(stats_.plies / seconds) << " pv " << chess::uci::moveToUci(l.move)
            << '\n';
    }
    out << "info string playouts " << stats_.games << " games " << stats_.plies << " plies (mate " << stats_.mates
        << ", draw " << stats_.draws << ", adjudicated " << stats_.adjudicated << ", capped " << stats_.capped
        << ", unfinished " << stats_.unfinished << ")";
    for (size_t i = 0; i < sorted.size() && i < 6; ++i) {
        char buffer[96];
        std::snprintf(buffer, sizeof buffer, " | %s %.3f n %d", chess::uci::moveToUci(sorted[i].move).c_str(),
                      sorted[i].mean(), sorted[i].games);
        out << buffer;
    }
    out << '\n';
    return out.str();
}

}  // namespace hybrid
