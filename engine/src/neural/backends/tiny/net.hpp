// The network: TopExpertsWithMoves from chess_tiny/expert_value.py (80 residual experts of 10 blocks, the
// gate's top 3 per board, a 32-bin value head, and the side net that scores every move from the trunk's streams).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hybrid {

namespace arch {
constexpr int EXPERTS = 80, EMBEDDING = 128, WIDTH = 32, LAYERS = 10, BINS = 32, ACTIVE = 3;
constexpr int MOVE_WIDTH = 32, TAPS = 4, HIDDEN = 8;
constexpr int ROWS = 64 * 16;                      // embedding rows: square x token
constexpr int SPAN = LAYERS * TAPS;                // taps per chosen expert
constexpr int READ_IN = ACTIVE * SPAN;             // 120
constexpr int TAP_IN = WIDTH + MOVE_WIDTH;         // 64
constexpr int MAX_CHANGES = 8;                     // squares a move can change (castling with rights: 5-6)
constexpr float LAYER_NORM_EPS = 1e-5f;
}  // namespace arch

// The squares a move changes, in the parent's mover frame (side to move as White): exactly what
// TopExpertsWithMoves.move_codes reads from the parent and child boards.
struct MoveDiff {
    int32_t parent;  // index of the parent board in the batch
    uint8_t count;
    uint8_t square[arch::MAX_CHANGES];
    uint8_t before[arch::MAX_CHANGES];
    uint8_t after[arch::MAX_CHANGES];
};

// A move as the GPU decodes it (MoveCode): from | to << 6 | kind << 12, squares in the parent's mover frame (the
// side to move as White, as lc0's Move), kind 0 a plain move, 1 castling (the king "takes" its rook), 2 en passant,
// 3 a queen promotion. The kernel derives the MoveDiff from the parent's tokens, exactly as move_diff_at does.
enum MoveKind : uint16_t { MOVE_PLAIN = 0, MOVE_CASTLING = 1, MOVE_EN_PASSANT = 2, MOVE_QUEEN_PROMOTION = 3 };
constexpr int MAX_BOARD_MOVES = 256;  // moves one board may have in a coded batch (legal chess: at most 218)
inline uint16_t move_code(int from, int to, MoveKind kind) {
    return static_cast<uint16_t>(from | (to << 6) | (kind << 12));
}

// The parent and child boards (65 tokens each, absolute frame) -> the changed squares in the parent's mover
// frame. Returns false if more than MAX_CHANGES squares differ.
bool move_diff(const uint8_t* parent, const uint8_t* child, int32_t parent_index, MoveDiff& out);
// The same, looking only at `squares` (absolute frame; repeats allowed): every square where the boards differ
// must be among them, as child_tokens reports.
bool move_diff_at(const uint8_t* parent, const uint8_t* child, const uint8_t* squares, int count,
                  int32_t parent_index, MoveDiff& out);

// Parameters, as in the PyTorch state dict (same names and layouts, row-major).
struct NetWeights {
    std::vector<float> embeddings;    // (1024, 128)
    std::vector<float> norm_weight, norm_bias;  // (128)
    std::vector<float> gate_weight;   // (80, 128)
    std::vector<float> gate_bias;     // (80)
    std::vector<float> route_bias;    // (80)
    std::vector<float> input_weight;  // (80, 128, 32)
    std::vector<float> input_bias;    // (80, 1, 32)
    std::vector<float> layer_weight;  // (10, 80, 32, 32)  [l][k][in][out]
    std::vector<float> layer_bias;    // (10, 80, 1, 32)
    std::vector<float> head_weight;   // (32, 96)
    std::vector<float> head_bias;     // (32)
    std::vector<float> move_from, move_to, move_capture;  // (1024, 32)
    std::vector<float> tap_weight;    // (80, 10, 64, 4)  [k][l][in][tap]; in < 32: board stream, else move code
    std::vector<float> tap_bias;      // (80, 10, 4)
    std::vector<float> read0_weight;  // (8, 120)
    std::vector<float> read0_bias;    // (8)
    std::vector<float> read2_weight;  // (1, 8)
    std::vector<float> read2_bias;    // (1)

    // Reads the .pt checkpoint and checks every name and shape.
    static NetWeights load(const std::string& checkpoint);
};

// Network outputs for a batch. v and q are win probabilities for the side to move (q: after the move).
struct NetOutput {
    std::vector<float> v;                         // per board
    std::vector<float> q;                         // per move
    std::vector<std::array<int32_t, 3>> chosen;   // per board: the gate's experts, by weight (for tests)
};

// Plain C++ reference of the forward pass: readable, single-threaded, the ground truth for the CUDA kernels.
void expand_cpu(const NetWeights& weights, const uint8_t* parents, int boards, const MoveDiff* moves, int count,
                NetOutput& out);

}  // namespace hybrid
