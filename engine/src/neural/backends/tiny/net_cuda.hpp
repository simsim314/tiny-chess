// The network on the GPU: the two actions the search uses.
//   evaluate  boards -> V                         (~50-70K multiply-adds per board)
//   expand    boards and their moves -> V and Q   (~150K per board with ~30 moves)
#pragma once

#include <cstdint>

#include "net.hpp"

namespace hybrid {

class CudaNet {
public:
    // Uploads the weights (some transposed for coalesced reads) and allocates buffers for batches of up to
    // `max_boards` boards and `max_moves` moves.
    CudaNet(const NetWeights& weights, int max_boards, int max_moves, int device = 0);
    ~CudaNet();
    CudaNet(const CudaNet&) = delete;
    CudaNet& operator=(const CudaNet&) = delete;

    // V of each board (65 tokens each).
    void evaluate(const uint8_t* boards, int count, float* v);

    // V of each parent and Q of each move (MoveDiff.parent indexes `parents`). `chosen` (3 per board) is
    // optional, for tests.
    void expand(const uint8_t* parents, int boards, const MoveDiff* moves, int count, float* v, float* q,
                int32_t* chosen = nullptr);

    // The same with moves as MoveCodes decoded on the GPU (the wide kernel only: returns false otherwise).
    // `first` has boards + 1 entries; a board may have at most MAX_BOARD_MOVES moves.
    bool expand_codes(const uint8_t* parents, int boards, const int* first, const uint16_t* codes, int count,
                      float* v, float* q);

    // Asynchronous fused call (see Evaluator::launch): the handle holds a stream context until finish.
    int launch(const uint8_t* boards, int count, const int* first, const uint16_t* codes, int moves, bool taps);
    void finish(int handle, int count, int moves, float* v, float* q);

    int max_boards() const { return max_boards_; }
    int max_moves() const { return max_moves_; }

    struct Device;  // device buffers and weights (net_cuda.cu)

private:
    void trunk(const uint8_t* boards, int count, bool taps);

    int max_boards_, max_moves_;
    Device* d_;
};

}  // namespace hybrid
