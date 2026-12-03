// What the search asks of a network: the two actions of docs/search.md section 5b. The real network runs
// on the GPU (CudaEvaluator) or the CPU reference (CpuEvaluator); tests plug in fake nets.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "net.hpp"

namespace hybrid {

class Evaluator {
public:
    virtual ~Evaluator() = default;
    // V of each board (65 tokens each): the side to move's win probability.
    virtual void evaluate(const uint8_t* boards, int count, float* v) = 0;
    // V of each parent and Q of each move: the parent mover's win probability after the move. `children` holds
    // the 65 child tokens of each move (fake nets read them; the real one reads the diffs).
    virtual void expand(const uint8_t* parents, int boards, const uint8_t* children, const MoveDiff* moves,
                        int count, float* v, float* q) = 0;
    // Whether expand reads `children` (fake nets do); if not, the search does not build them.
    virtual bool reads_children() const { return true; }
};

// Splits batches so that no call exceeds `max_boards` boards or `max_moves` moves. `Net` has evaluate(boards,
// count, v) and expand(parents, boards, moves, count, v, q) like CudaNet.
template <typename Net>
void chunked_expand(Net& net, int max_boards, int max_moves, const uint8_t* parents, int boards,
                    const MoveDiff* moves, int count, float* v, float* q) {
    std::vector<MoveDiff> local;
    int board = 0, move = 0;
    while (board < boards) {
        int end_board = board, end_move = move;
        while (end_board < boards && end_board - board < max_boards) {
            int m = end_move;
            while (m < count && moves[m].parent == end_board) ++m;
            if (m - move > max_moves && end_board > board) break;
            end_move = m;
            ++end_board;
        }
        local.assign(moves + move, moves + end_move);
        for (auto& d : local) d.parent -= board;
        net.expand(parents + static_cast<size_t>(board) * 65, end_board - board, local.data(), end_move - move,
                   v + board, q + move);
        board = end_board;
        move = end_move;
    }
}

class CpuEvaluator : public Evaluator {
public:
    explicit CpuEvaluator(const NetWeights& weights) : weights_(weights) {}
    void evaluate(const uint8_t* boards, int count, float* v) override {
        NetOutput out;
        expand_cpu(weights_, boards, count, nullptr, 0, out);
        std::copy(out.v.begin(), out.v.end(), v);
    }
    void expand(const uint8_t* parents, int boards, const uint8_t*, const MoveDiff* moves, int count, float* v,
                float* q) override {
        NetOutput out;
        expand_cpu(weights_, parents, boards, moves, count, out);
        std::copy(out.v.begin(), out.v.end(), v);
        std::copy(out.q.begin(), out.q.end(), q);
    }
    bool reads_children() const override { return false; }

private:
    const NetWeights& weights_;
};

// Defined in net_cuda.cu; nullptr-safe factory so code without CUDA can still link the CPU path.
std::unique_ptr<Evaluator> make_cuda_evaluator(const NetWeights& weights, int max_boards, int max_moves,
                                               int device = 0);

}  // namespace hybrid
