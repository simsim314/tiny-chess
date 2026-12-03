// Flat Monte Carlo on the GPU: thousands of games played to the end from the position, the network choosing
// every move, each root move starting an equal share of them; the root move with the best score is played.
// All games advance in lockstep, so each ply is one batch of expansions.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../third_party/chess.hpp"
#include "evaluator.hpp"
#include "search.hpp"

namespace hybrid {

struct PlayoutParams {
    int games = 10000;
    // Each move is sampled with probability proportional to exp(logit q / temperature); 0 = always the best q.
    float temperature = 0.5f;
    int max_plies = 300;          // then the value network scores the game (expected score)
    float adjudicate = 0.98f;     // V above this for the same side on `adjudicate_plies` plies in a row: a win
    int adjudicate_plies = 4;
    int threads = 4;
    uint64_t seed = 20261202;
};

struct PlayoutLine {
    chess::Move move;
    int games = 0;          // finished (or scored) games that started with this move
    double score = 0;       // their total, for the side to move at the root (win 1, draw 0.5)
    double plies = 0;       // their total length
    double mean() const { return games ? score / games : 0.0; }
};

struct PlayoutStats {
    int64_t plies = 0, games = 0, mates = 0, draws = 0, adjudicated = 0, capped = 0, unfinished = 0;
    double seconds = 0, net_seconds = 0;
};

class Playouts {
public:
    using Info = std::function<void(const std::string&)>;

    Playouts(Evaluator& net, PlayoutParams params = {}) : net_(net), params_(params) {}

    void set_position(const chess::Board& board) { root_board_ = board; }
    // Plays the games (`limits.nodes` > 0 sets their number); returns the best root move.
    chess::Move run(const Limits& limits, const std::atomic<bool>* stop = nullptr, const Info& info = {});

    std::vector<PlayoutLine> lines() const;  // every root move, best first
    std::string report(int multipv) const;
    const PlayoutStats& stats() const { return stats_; }
    PlayoutParams& params() { return params_; }

private:
    struct Game {
        chess::Board board;
        chess::Movelist moves;
        int root = 0;          // index of its root move
        int plies = 0;         // after the root position
        bool done = false;
        int streak = 0;        // plies in a row with V beyond `adjudicate` for the same colour
        int streak_color = -1;
        float last = -1;       // expected score for the root side from the last V (-1: none yet)
        uint64_t rng = 0;
        uint8_t tokens[65];
        std::vector<MoveDiff> diffs;
        std::vector<uint8_t> children;
    };
    void finish(Game& g, double score);  // score for the root side

    Evaluator& net_;
    PlayoutParams params_;
    chess::Board root_board_;
    std::vector<PlayoutLine> lines_;
    PlayoutStats stats_;
    double started_ = 0;
};

}  // namespace hybrid
