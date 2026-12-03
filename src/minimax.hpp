// A reference, not a player: full-width negamax with the network to a fixed depth. Every move is searched to
// depth - 1 plies and the last ply is the network's q (the mover's win probability after the move), so depth 1
// is the network's best q. Level by level, each level one batch of expansions; each root move separately, so a
// level stays a GPU-sized batch. It answers whether the selective search loses value the network has.
#pragma once

#include <vector>

#include "../third_party/chess.hpp"
#include "evaluator.hpp"

namespace hybrid {

struct MinimaxResult {
    chess::Move best;
    float value = 0;            // logit, side to move
    int64_t expansions = 0;
    std::vector<std::pair<chess::Move, float>> moves;  // each root move's value
};

class Minimax {
public:
    Minimax(Evaluator& net, int threads) : net_(net), threads_(threads) {}
    MinimaxResult run(const chess::Board& root, int depth);

private:
    // Values (logits, each board's side to move) of `boards` searched `depth` plies (depth >= 1).
    void search(std::vector<chess::Board>& boards, int depth, std::vector<float>& values, int64_t& expansions);

    Evaluator& net_;
    int threads_;
};

}  // namespace hybrid
