// Reference forward pass of TopExpertsWithMoves (chess_tiny/expert_value.py), written for clarity, not speed.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "checkpoint.hpp"
#include "net.hpp"

namespace hybrid {
namespace {

using namespace arch;

// A board flipped top to bottom with colours swapped is the same game for the other side (MIRROR_TOKEN).
constexpr uint8_t MIRROR_TOKEN[16] = {0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 13, 15, 14};
// Native tokens 13-15 (en passant, castling rooks) also add the empty / rook row (BASE_TOKEN).
constexpr uint8_t BASE_TOKEN[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 4, 10};
// Side-to-move pieces, the en-passant mark and the mover's castling rook (MOVER_TOKENS).
constexpr bool MOVER_TOKEN[16] = {false, true, true, true, true, true, true, false,
                                  false, false, false, false, false, true, true, false};

// Board tokens with the side to move as White.
void mover_frame(const uint8_t* board, bool flip, uint8_t* out) {
    for (int s = 0; s < 64; ++s) out[s] = flip ? MIRROR_TOKEN[board[s ^ 56]] : board[s];
}

std::vector<float> take(std::map<std::string, Tensor>& tensors, const std::string& name,
                        std::vector<int64_t> shape) {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("checkpoint has no " + name);
    if (it->second.shape != shape) throw std::runtime_error("checkpoint " + name + " has an unexpected shape");
    return std::move(it->second.data);
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

bool move_diff(const uint8_t* parent, const uint8_t* child, int32_t parent_index, MoveDiff& out) {
    const bool flip = parent[64] != 0;
    uint8_t before[64], after[64];
    mover_frame(parent, flip, before);
    mover_frame(child, flip, after);  // the child in the parent's frame
    out.parent = parent_index;
    out.count = 0;
    for (int s = 0; s < 64; ++s) {
        if (before[s] == after[s]) continue;
        if (out.count == MAX_CHANGES) return false;
        out.square[out.count] = static_cast<uint8_t>(s);
        out.before[out.count] = before[s];
        out.after[out.count++] = after[s];
    }
    return true;
}

bool move_diff_at(const uint8_t* parent, const uint8_t* child, const uint8_t* squares, int count,
                  int32_t parent_index, MoveDiff& out) {
    const bool flip = parent[64] != 0;
    // Mover-frame squares in increasing order, as move_diff emits them.
    uint8_t frame[16];
    int n = 0;
    for (int i = 0; i < count; ++i) {
        const uint8_t s = static_cast<uint8_t>(flip ? squares[i] ^ 56 : squares[i]);
        int at = n;
        while (at > 0 && frame[at - 1] > s) --at;
        if (at > 0 && frame[at - 1] == s) continue;
        for (int k = n; k > at; --k) frame[k] = frame[k - 1];
        frame[at] = s;
        ++n;
    }
    out.parent = parent_index;
    out.count = 0;
    for (int i = 0; i < n; ++i) {
        const int s = frame[i];
        const uint8_t before = flip ? MIRROR_TOKEN[parent[s ^ 56]] : parent[s];
        const uint8_t after = flip ? MIRROR_TOKEN[child[s ^ 56]] : child[s];
        if (before == after) continue;
        if (out.count == MAX_CHANGES) return false;
        out.square[out.count] = static_cast<uint8_t>(s);
        out.before[out.count] = before;
        out.after[out.count++] = after;
    }
    return true;
}

NetWeights NetWeights::load(const std::string& checkpoint) {
    auto t = read_state_dict(checkpoint);
    NetWeights w;
    w.embeddings = take(t, "embeddings", {ROWS, EMBEDDING});
    w.norm_weight = take(t, "norm.weight", {EMBEDDING});
    w.norm_bias = take(t, "norm.bias", {EMBEDDING});
    w.gate_weight = take(t, "gate.weight", {EXPERTS, EMBEDDING});
    w.gate_bias = take(t, "gate.bias", {EXPERTS});
    w.route_bias = take(t, "route_bias", {EXPERTS});
    w.input_weight = take(t, "input_weight", {EXPERTS, EMBEDDING, WIDTH});
    w.input_bias = take(t, "input_bias", {EXPERTS, 1, WIDTH});
    w.layer_weight = take(t, "layer_weight", {LAYERS, EXPERTS, WIDTH, WIDTH});
    w.layer_bias = take(t, "layer_bias", {LAYERS, EXPERTS, 1, WIDTH});
    w.head_weight = take(t, "head.weight", {BINS, ACTIVE * WIDTH});
    w.head_bias = take(t, "head.bias", {BINS});
    w.move_from = take(t, "move_from", {ROWS, MOVE_WIDTH});
    w.move_to = take(t, "move_to", {ROWS, MOVE_WIDTH});
    w.move_capture = take(t, "move_capture", {ROWS, MOVE_WIDTH});
    w.tap_weight = take(t, "tap_weight", {EXPERTS, LAYERS, TAP_IN, TAPS});
    w.tap_bias = take(t, "tap_bias", {EXPERTS, LAYERS, TAPS});
    w.read0_weight = take(t, "read.0.weight", {HIDDEN, READ_IN});
    w.read0_bias = take(t, "read.0.bias", {HIDDEN});
    w.read2_weight = take(t, "read.2.weight", {1, HIDDEN});
    w.read2_bias = take(t, "read.2.bias", {1});
    return w;
}

void expand_cpu(const NetWeights& w, const uint8_t* parents, int boards, const MoveDiff* moves, int count,
                NetOutput& out) {
    out.v.assign(boards, 0.0f);
    out.q.assign(count, 0.0f);
    out.chosen.assign(boards, {0, 0, 0});
    // Per board, for the moves: the chosen experts and the board half of every tap.
    std::vector<float> board_taps(static_cast<size_t>(boards) * READ_IN);

    for (int b = 0; b < boards; ++b) {
        const uint8_t* board = parents + static_cast<size_t>(b) * 65;
        uint8_t tokens[64];
        mover_frame(board, board[64] != 0, tokens);

        // Embedding sum, then LayerNorm.
        float code[EMBEDDING] = {};
        for (int s = 0; s < 64; ++s) {
            const float* row = &w.embeddings[(16 * s + BASE_TOKEN[tokens[s]]) * EMBEDDING];
            for (int d = 0; d < EMBEDDING; ++d) code[d] += row[d];
            if (tokens[s] >= 13) {
                const float* extra = &w.embeddings[(16 * s + tokens[s]) * EMBEDDING];
                for (int d = 0; d < EMBEDDING; ++d) code[d] += extra[d];
            }
        }
        float mean = 0, variance = 0;
        for (float x : code) mean += x;
        mean /= EMBEDDING;
        for (float x : code) variance += (x - mean) * (x - mean);
        variance /= EMBEDDING;
        const float scale = 1.0f / std::sqrt(variance + LAYER_NORM_EPS);
        for (int d = 0; d < EMBEDDING; ++d) code[d] = (code[d] - mean) * scale * w.norm_weight[d] + w.norm_bias[d];

        // Gate: softmax for the weights, logits + route_bias for the choice of the top 3.
        float logits[EXPERTS];
        float largest = -INFINITY;
        for (int e = 0; e < EXPERTS; ++e) {
            float sum = w.gate_bias[e];
            for (int d = 0; d < EMBEDDING; ++d) sum += w.gate_weight[e * EMBEDDING + d] * code[d];
            logits[e] = sum;
            largest = std::max(largest, sum);
        }
        float probability[EXPERTS], total = 0;
        for (int e = 0; e < EXPERTS; ++e) total += probability[e] = std::exp(logits[e] - largest);
        for (float& p : probability) p /= total;
        int order[EXPERTS];
        std::iota(order, order + EXPERTS, 0);
        std::partial_sort(order, order + ACTIVE, order + EXPERTS, [&](int a, int c) {
            return logits[a] + w.route_bias[a] > logits[c] + w.route_bias[c];
        });
        int chosen[ACTIVE] = {order[0], order[1], order[2]};
        std::stable_sort(chosen, chosen + ACTIVE, [&](int a, int c) { return probability[a] > probability[c]; });
        float weight[ACTIVE], weight_sum = 0;
        for (int k = 0; k < ACTIVE; ++k) weight_sum += weight[k] = probability[chosen[k]];
        for (float& x : weight) x /= weight_sum;
        for (int k = 0; k < ACTIVE; ++k) out.chosen[b][k] = chosen[k];

        // The three experts, keeping the stream after every block for the taps.
        float slots[ACTIVE * WIDTH];
        for (int k = 0; k < ACTIVE; ++k) {
            const int e = chosen[k];
            float h[WIDTH];
            for (int j = 0; j < WIDTH; ++j) {
                float sum = w.input_bias[e * WIDTH + j];
                for (int d = 0; d < EMBEDDING; ++d) sum += code[d] * w.input_weight[(e * EMBEDDING + d) * WIDTH + j];
                h[j] = sum;
            }
            for (int l = 0; l < LAYERS; ++l) {
                const float* weight_l = &w.layer_weight[((l * EXPERTS + e) * WIDTH) * WIDTH];
                const float* bias_l = &w.layer_bias[(l * EXPERTS + e) * WIDTH];
                float next[WIDTH];
                for (int j = 0; j < WIDTH; ++j) {
                    float sum = bias_l[j];
                    for (int i = 0; i < WIDTH; ++i) sum += h[i] * weight_l[i * WIDTH + j];
                    next[j] = h[j] + std::max(sum, 0.0f);
                }
                std::copy(next, next + WIDTH, h);
                for (int t = 0; t < TAPS; ++t) {
                    float sum = 0;
                    for (int d = 0; d < WIDTH; ++d) sum += h[d] * w.tap_weight[((e * LAYERS + l) * TAP_IN + d) * TAPS + t];
                    board_taps[static_cast<size_t>(b) * READ_IN + k * SPAN + l * TAPS + t] = sum;
                }
            }
            for (int j = 0; j < WIDTH; ++j) slots[k * WIDTH + j] = weight[k] * h[j];
        }

        // Value head: softmax over 32 bins, expected bin centre (linspace(0, 1, 32)).
        float bins[BINS], top = -INFINITY;
        for (int o = 0; o < BINS; ++o) {
            float sum = w.head_bias[o];
            for (int i = 0; i < ACTIVE * WIDTH; ++i) sum += w.head_weight[o * ACTIVE * WIDTH + i] * slots[i];
            bins[o] = sum;
            top = std::max(top, sum);
        }
        float mass = 0, expected = 0;
        for (int o = 0; o < BINS; ++o) {
            const float p = std::exp(bins[o] - top);
            mass += p;
            expected += p * static_cast<float>(o) / (BINS - 1);
        }
        out.v[b] = expected / mass;
    }

    // Side net: move code from the changed squares, taps, read-out.
    for (int m = 0; m < count; ++m) {
        const MoveDiff& move = moves[m];
        float code[MOVE_WIDTH] = {};
        for (int i = 0; i < move.count; ++i) {
            const int s = move.square[i], left = move.before[i], came = move.after[i];
            if (left != 0) {
                const bool mover = MOVER_TOKEN[left];
                const float* row = mover ? &w.move_from[(16 * s + left) * MOVE_WIDTH]
                                         : &w.move_capture[(16 * s + left) * MOVE_WIDTH];
                for (int d = 0; d < MOVE_WIDTH; ++d) code[d] += mover ? row[d] : -row[d];
            }
            if (came != 0) {
                const float* row = &w.move_to[(16 * s + came) * MOVE_WIDTH];
                for (int d = 0; d < MOVE_WIDTH; ++d) code[d] += row[d];
            }
        }
        float taps[READ_IN];
        for (int k = 0; k < ACTIVE; ++k) {
            const int e = out.chosen[move.parent][k];
            for (int l = 0; l < LAYERS; ++l) {
                for (int t = 0; t < TAPS; ++t) {
                    float sum = board_taps[static_cast<size_t>(move.parent) * READ_IN + k * SPAN + l * TAPS + t] +
                                w.tap_bias[(e * LAYERS + l) * TAPS + t];
                    for (int d = 0; d < MOVE_WIDTH; ++d) {
                        sum += code[d] * w.tap_weight[((e * LAYERS + l) * TAP_IN + WIDTH + d) * TAPS + t];
                    }
                    taps[k * SPAN + l * TAPS + t] = std::max(sum, 0.0f);
                }
            }
        }
        float score = w.read2_bias[0];
        for (int j = 0; j < HIDDEN; ++j) {
            float sum = w.read0_bias[j];
            for (int i = 0; i < READ_IN; ++i) sum += w.read0_weight[j * READ_IN + i] * taps[i];
            score += w.read2_weight[j] * std::max(sum, 0.0f);
        }
        out.q[m] = sigmoid(score);
    }
}

}  // namespace hybrid
