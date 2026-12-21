// CUDA forward pass of TopExpertsWithMoves, matching net_cpu.cpp (the reference) to float32 rounding.
//
//   embed_gate  one block (128 threads) per board: embedding sum, LayerNorm, gate, top 3
//   experts     one warp per (board, slot): input layer + 10 residual blocks; optional board taps
//   head        one warp per board: 96 -> 32 bins, softmax, expected value
//   moves       one warp per move: move code, 120 taps, 120 -> 8 -> 1, sigmoid
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "net_cuda.hpp"
#include "evaluator.hpp"

namespace hybrid {
namespace {

using namespace arch;

#define CUDA_CHECK(call)                                                                              \
    do {                                                                                              \
        cudaError_t error_ = (call);                                                                  \
        if (error_ != cudaSuccess) {                                                                  \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error_) + " at " +   \
                                     __FILE__ + ":" + std::to_string(__LINE__));                      \
        }                                                                                             \
    } while (0)

constexpr unsigned FULL = 0xffffffffu;
constexpr int WARPS = 4;  // warps per block in the warp-per-item kernels

__constant__ uint8_t c_mirror[16] = {0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 13, 15, 14};
__constant__ uint8_t c_base[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 4, 10};
__constant__ bool c_mover[16] = {false, true, true, true, true, true, true, false,
                                 false, false, false, false, false, true, true, false};

__device__ __forceinline__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(FULL, x, offset);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
    for (int offset = 16; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(FULL, x, offset));
    return x;
}

struct Weights {
    const float *embeddings, *norm_weight, *norm_bias, *gate_t, *gate_bias, *route_bias;
    const float *input_weight, *input_bias, *layer_weight, *layer_bias, *head_t, *head_bias;
    const float *move_from, *move_to, *move_capture, *tap_weight, *tap_move_t, *tap_bias;
    const float *read0_weight, *read0_bias, *read2_weight, *read2_bias;
    // wide kernel: move rows already multiplied by each expert's move taps, (3 tables, expert, row, SPAN):
    // table 0 = move_from, 1 = -move_capture, 2 = move_to
    const float* move_pre;
    // int8 experts: weights as (expert, input / 4, output, 4) bytes with a scale per (expert, output)
    const int* input_q;      // (80, 32, 32) int32 = 4 int8 each
    const float* input_scale;  // (80, 32)
    const int* layer_q;      // (10, 80, 8, 32)
    const float* layer_scale;  // (10, 80, 32)
};

// ---------------------------------------------------------------- embed + gate

__global__ void embed_gate(Weights w, const uint8_t* boards, int count, float* code_out, int* chosen_out,
                           float* weight_out) {
    const int b = blockIdx.x;
    if (b >= count) return;
    const int d = threadIdx.x;  // 0..127
    __shared__ uint8_t tokens[64];
    __shared__ float code[EMBEDDING];
    __shared__ float logits[EXPERTS];
    __shared__ float reduce[EMBEDDING / 32];
    const uint8_t* board = boards + static_cast<size_t>(b) * 65;
    if (d < 64) {
        const bool flip = board[64] != 0;
        tokens[d] = flip ? c_mirror[board[d ^ 56]] : board[d];
    }
    __syncthreads();
    float sum = 0;
    for (int s = 0; s < 64; ++s) {
        const int t = tokens[s];
        sum += w.embeddings[(16 * s + c_base[t]) * EMBEDDING + d];
        if (t >= 13) sum += w.embeddings[(16 * s + t) * EMBEDDING + d];
    }
    // LayerNorm over the 128 columns (biased variance, eps 1e-5).
    const int warp = d >> 5, lane = d & 31;
    float part = warp_sum(sum);
    if (lane == 0) reduce[warp] = part;
    __syncthreads();
    const float mean = (reduce[0] + reduce[1] + reduce[2] + reduce[3]) / EMBEDDING;
    __syncthreads();
    const float centred = sum - mean;
    part = warp_sum(centred * centred);
    if (lane == 0) reduce[warp] = part;
    __syncthreads();
    const float variance = (reduce[0] + reduce[1] + reduce[2] + reduce[3]) / EMBEDDING;
    const float value = centred * rsqrtf(variance + LAYER_NORM_EPS) * w.norm_weight[d] + w.norm_bias[d];
    code[d] = value;
    code_out[static_cast<size_t>(b) * EMBEDDING + d] = value;
    __syncthreads();
    if (d < EXPERTS) {
        float g = w.gate_bias[d];
        for (int i = 0; i < EMBEDDING; ++i) g += w.gate_t[i * EXPERTS + d] * code[i];
        logits[d] = g;
    }
    __syncthreads();
    if (d == 0) {
        float largest = -INFINITY;
        for (int e = 0; e < EXPERTS; ++e) largest = fmaxf(largest, logits[e]);
        float total = 0;
        for (int e = 0; e < EXPERTS; ++e) total += expf(logits[e] - largest);
        int pick[ACTIVE];
        for (int k = 0; k < ACTIVE; ++k) {  // top 3 of logits + route_bias, first index on ties
            int best = -1;
            float best_score = -INFINITY;
            for (int e = 0; e < EXPERTS; ++e) {
                bool taken = false;
                for (int j = 0; j < k; ++j) taken |= pick[j] == e;
                const float score = logits[e] + w.route_bias[e];
                if (!taken && (best < 0 || score > best_score)) best = e, best_score = score;
            }
            pick[k] = best;
        }
        float p[ACTIVE];
        for (int k = 0; k < ACTIVE; ++k) p[k] = expf(logits[pick[k]] - largest) / total;
        for (int i = 1; i < ACTIVE; ++i) {  // order by gate probability, stable
            for (int j = i; j > 0 && p[j] > p[j - 1]; --j) {
                const float tp = p[j]; p[j] = p[j - 1]; p[j - 1] = tp;
                const int te = pick[j]; pick[j] = pick[j - 1]; pick[j - 1] = te;
            }
        }
        const float norm = p[0] + p[1] + p[2];
        for (int k = 0; k < ACTIVE; ++k) {
            chosen_out[b * ACTIVE + k] = pick[k];
            weight_out[b * ACTIVE + k] = p[k] / norm;
        }
    }
}

// ---------------------------------------------------------------- experts

__global__ void experts(Weights w, const float* code, const int* chosen, const float* weight, int pairs, bool taps,
                        float* board_taps, float* slots) {
    const int pair = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (pair >= pairs) return;
    const int lane = threadIdx.x & 31;
    const int b = pair / ACTIVE;
    const int e = chosen[pair];
    float c[EMBEDDING / 32];
    for (int i = 0; i < EMBEDDING / 32; ++i) c[i] = code[static_cast<size_t>(b) * EMBEDDING + 32 * i + lane];
    float h = w.input_bias[e * WIDTH + lane];
    const float* input = w.input_weight + static_cast<size_t>(e) * EMBEDDING * WIDTH;
    for (int i = 0; i < EMBEDDING / 32; ++i) {
        for (int src = 0; src < 32; ++src) {
            h += __shfl_sync(FULL, c[i], src) * input[(32 * i + src) * WIDTH + lane];
        }
    }
    for (int l = 0; l < LAYERS; ++l) {
        const float* layer = w.layer_weight + (static_cast<size_t>(l) * EXPERTS + e) * WIDTH * WIDTH;
        float acc = w.layer_bias[(l * EXPERTS + e) * WIDTH + lane];
        for (int i = 0; i < WIDTH; ++i) acc += __shfl_sync(FULL, h, i) * layer[i * WIDTH + lane];
        h += fmaxf(acc, 0.0f);
        if (taps) {  // board half of tap (e, l): sum_d h[d] * T[e][l][d][t], lane = d
            const float4 tw = reinterpret_cast<const float4*>(w.tap_weight)[(e * LAYERS + l) * TAP_IN + lane];
            const float t0 = warp_sum(h * tw.x), t1 = warp_sum(h * tw.y), t2 = warp_sum(h * tw.z),
                        t3 = warp_sum(h * tw.w);
            if (lane == 0) {
                float* out = board_taps + static_cast<size_t>(pair) * SPAN + l * TAPS;
                out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
            }
        }
    }
    slots[static_cast<size_t>(pair) * WIDTH + lane] = weight[pair] * h;
}

// ---------------------------------------------------------------- value head

__global__ void head(Weights w, const float* slots, int count, float* v) {
    const int b = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (b >= count) return;
    const int o = threadIdx.x & 31;  // bin
    const float* x = slots + static_cast<size_t>(b) * ACTIVE * WIDTH;
    float logit = w.head_bias[o];
    for (int i = 0; i < ACTIVE * WIDTH; ++i) logit += w.head_t[i * BINS + o] * x[i];
    const float largest = warp_max(logit);
    const float p = expf(logit - largest);
    const float mass = warp_sum(p);
    const float expected = warp_sum(p * (static_cast<float>(o) / (BINS - 1)));
    if (o == 0) v[b] = expected / mass;
}

// ---------------------------------------------------------------- side net

__global__ void moves(Weights w, const MoveDiff* diffs, int count, const int* chosen, const float* board_taps,
                      float* q) {
    const int m = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (m >= count) return;
    const int lane = threadIdx.x & 31;
    const MoveDiff& move = diffs[m];
    float code = 0;  // column `lane` of the move code
    for (int i = 0; i < move.count; ++i) {
        const int s = move.square[i], left = move.before[i], came = move.after[i];
        if (left != 0) {
            code += c_mover[left] ? w.move_from[(16 * s + left) * MOVE_WIDTH + lane]
                                  : -w.move_capture[(16 * s + left) * MOVE_WIDTH + lane];
        }
        if (came != 0) code += w.move_to[(16 * s + came) * MOVE_WIDTH + lane];
    }
    // Lane holds taps o = lane and o = lane + 32 (lanes 0..7) of each chosen expert: 40 per expert.
    float u[ACTIVE][2];
    for (int k = 0; k < ACTIVE; ++k) {
        const int pair = move.parent * ACTIVE + k;
        const int e = chosen[pair];
        const float* base = board_taps + static_cast<size_t>(pair) * SPAN;
        const float* transposed = w.tap_move_t + static_cast<size_t>(e) * MOVE_WIDTH * SPAN;
        float a0 = base[lane] + w.tap_bias[e * SPAN + lane];
        float a1 = lane < SPAN - 32 ? base[lane + 32] + w.tap_bias[e * SPAN + lane + 32] : 0.0f;
        for (int d = 0; d < MOVE_WIDTH; ++d) {
            const float cd = __shfl_sync(FULL, code, d);
            a0 += cd * transposed[d * SPAN + lane];
            if (lane < SPAN - 32) a1 += cd * transposed[d * SPAN + lane + 32];
        }
        u[k][0] = fmaxf(a0, 0.0f);
        u[k][1] = lane < SPAN - 32 ? fmaxf(a1, 0.0f) : 0.0f;
    }
    float score = w.read2_bias[0];
    for (int j = 0; j < HIDDEN; ++j) {
        float part = 0;
        for (int k = 0; k < ACTIVE; ++k) {
            part += w.read0_weight[j * READ_IN + k * SPAN + lane] * u[k][0];
            if (lane < SPAN - 32) part += w.read0_weight[j * READ_IN + k * SPAN + lane + 32] * u[k][1];
        }
        const float hidden = warp_sum(part) + w.read0_bias[j];
        score += w.read2_weight[j] * fmaxf(hidden, 0.0f);
    }
    if (lane == 0) q[m] = 1.0f / (1.0f + expf(-score));
}


// ---------------------------------------------------------------- fused: one block per board
// The whole forward pass of one board in one launch: embedding, gate and top 3 (128 threads), its three experts
// (one warp each, board taps kept in shared memory), the value head (warp 0), then this board's moves (all four
// warps, a move per warp). Each lane does exactly the arithmetic of the separate kernels above.

__global__ void fused(Weights w, const uint8_t* boards, int count, const int* first_move, const MoveDiff* diffs,
                      bool taps, float* v_out, float* q_out) {
    const int b = blockIdx.x;
    if (b >= count) return;
    const int d = threadIdx.x;  // 0..127
    const int warp = d >> 5, lane = d & 31;
    __shared__ uint8_t tokens[64];
    __shared__ float code[EMBEDDING];
    __shared__ float logits[EXPERTS];
    __shared__ float reduce[EMBEDDING / 32];
    __shared__ int chosen[ACTIVE];
    __shared__ float weight[ACTIVE];
    __shared__ float slots[ACTIVE * WIDTH];
    __shared__ float board_taps[ACTIVE * SPAN];

    // embed + gate (as embed_gate)
    const uint8_t* board = boards + static_cast<size_t>(b) * 65;
    if (d < 64) {
        const bool flip = board[64] != 0;
        tokens[d] = flip ? c_mirror[board[d ^ 56]] : board[d];
    }
    __syncthreads();
    float sum = 0;
    for (int s = 0; s < 64; ++s) {
        const int t = tokens[s];
        sum += w.embeddings[(16 * s + c_base[t]) * EMBEDDING + d];
        if (t >= 13) sum += w.embeddings[(16 * s + t) * EMBEDDING + d];
    }
    float part = warp_sum(sum);
    if (lane == 0) reduce[warp] = part;
    __syncthreads();
    const float mean = (reduce[0] + reduce[1] + reduce[2] + reduce[3]) / EMBEDDING;
    __syncthreads();
    const float centred = sum - mean;
    part = warp_sum(centred * centred);
    if (lane == 0) reduce[warp] = part;
    __syncthreads();
    const float variance = (reduce[0] + reduce[1] + reduce[2] + reduce[3]) / EMBEDDING;
    code[d] = centred * rsqrtf(variance + LAYER_NORM_EPS) * w.norm_weight[d] + w.norm_bias[d];
    __syncthreads();
    if (d < EXPERTS) {
        float g = w.gate_bias[d];
        for (int i = 0; i < EMBEDDING; ++i) g += w.gate_t[i * EXPERTS + d] * code[i];
        logits[d] = g;
    }
    __syncthreads();
    if (d == 0) {
        float largest = -INFINITY;
        for (int e = 0; e < EXPERTS; ++e) largest = fmaxf(largest, logits[e]);
        float total = 0;
        for (int e = 0; e < EXPERTS; ++e) total += expf(logits[e] - largest);
        int pick[ACTIVE];
        for (int k = 0; k < ACTIVE; ++k) {
            int best = -1;
            float best_score = -INFINITY;
            for (int e = 0; e < EXPERTS; ++e) {
                bool taken = false;
                for (int j = 0; j < k; ++j) taken |= pick[j] == e;
                const float score = logits[e] + w.route_bias[e];
                if (!taken && (best < 0 || score > best_score)) best = e, best_score = score;
            }
            pick[k] = best;
        }
        float p[ACTIVE];
        for (int k = 0; k < ACTIVE; ++k) p[k] = expf(logits[pick[k]] - largest) / total;
        for (int i = 1; i < ACTIVE; ++i) {
            for (int j = i; j > 0 && p[j] > p[j - 1]; --j) {
                const float tp = p[j]; p[j] = p[j - 1]; p[j - 1] = tp;
                const int te = pick[j]; pick[j] = pick[j - 1]; pick[j - 1] = te;
            }
        }
        const float norm = p[0] + p[1] + p[2];
        for (int k = 0; k < ACTIVE; ++k) {
            chosen[k] = pick[k];
            weight[k] = p[k] / norm;
        }
    }
    __syncthreads();

    // experts (as experts): warp k runs slot k
    if (warp < ACTIVE) {
        const int k = warp;
        const int e = chosen[k];
        float c[EMBEDDING / 32];
        for (int i = 0; i < EMBEDDING / 32; ++i) c[i] = code[32 * i + lane];
        float h = w.input_bias[e * WIDTH + lane];
        const float* input = w.input_weight + static_cast<size_t>(e) * EMBEDDING * WIDTH;
        for (int i = 0; i < EMBEDDING / 32; ++i) {
            for (int src = 0; src < 32; ++src) h += __shfl_sync(FULL, c[i], src) * input[(32 * i + src) * WIDTH + lane];
        }
        for (int l = 0; l < LAYERS; ++l) {
            const float* layer = w.layer_weight + (static_cast<size_t>(l) * EXPERTS + e) * WIDTH * WIDTH;
            float acc = w.layer_bias[(l * EXPERTS + e) * WIDTH + lane];
            for (int i = 0; i < WIDTH; ++i) acc += __shfl_sync(FULL, h, i) * layer[i * WIDTH + lane];
            h += fmaxf(acc, 0.0f);
            if (taps) {
                const float4 tw = reinterpret_cast<const float4*>(w.tap_weight)[(e * LAYERS + l) * TAP_IN + lane];
                const float t0 = warp_sum(h * tw.x), t1 = warp_sum(h * tw.y), t2 = warp_sum(h * tw.z),
                            t3 = warp_sum(h * tw.w);
                if (lane == 0) {
                    float* out = board_taps + k * SPAN + l * TAPS;
                    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
                }
            }
        }
        slots[k * WIDTH + lane] = weight[k] * h;
    }
    __syncthreads();

    // value head (as head), warp 0
    if (warp == 0) {
        const int o = lane;
        float logit = w.head_bias[o];
        for (int i = 0; i < ACTIVE * WIDTH; ++i) logit += w.head_t[i * BINS + o] * slots[i];
        const float largest = warp_max(logit);
        const float p = expf(logit - largest);
        const float mass = warp_sum(p);
        const float expected = warp_sum(p * (static_cast<float>(o) / (BINS - 1)));
        if (o == 0) v_out[b] = expected / mass;
    }
    if (!taps) return;

    // this board's moves (as moves): a move per warp
    const int begin = first_move[b], end = first_move[b + 1];
    for (int m = begin + warp; m < end; m += 4) {
        const MoveDiff& move = diffs[m];
        float mcode = 0;
        for (int i = 0; i < move.count; ++i) {
            const int s = move.square[i], left = move.before[i], came = move.after[i];
            if (left != 0) {
                mcode += c_mover[left] ? w.move_from[(16 * s + left) * MOVE_WIDTH + lane]
                                       : -w.move_capture[(16 * s + left) * MOVE_WIDTH + lane];
            }
            if (came != 0) mcode += w.move_to[(16 * s + came) * MOVE_WIDTH + lane];
        }
        float u[ACTIVE][2];
        for (int k = 0; k < ACTIVE; ++k) {
            const int e = chosen[k];
            const float* base = board_taps + k * SPAN;
            const float* transposed = w.tap_move_t + static_cast<size_t>(e) * MOVE_WIDTH * SPAN;
            float a0 = base[lane] + w.tap_bias[e * SPAN + lane];
            float a1 = lane < SPAN - 32 ? base[lane + 32] + w.tap_bias[e * SPAN + lane + 32] : 0.0f;
            for (int dd = 0; dd < MOVE_WIDTH; ++dd) {
                const float cd = __shfl_sync(FULL, mcode, dd);
                a0 += cd * transposed[dd * SPAN + lane];
                if (lane < SPAN - 32) a1 += cd * transposed[dd * SPAN + lane + 32];
            }
            u[k][0] = fmaxf(a0, 0.0f);
            u[k][1] = lane < SPAN - 32 ? fmaxf(a1, 0.0f) : 0.0f;
        }
        float score = w.read2_bias[0];
        for (int j = 0; j < HIDDEN; ++j) {
            float pp = 0;
            for (int k = 0; k < ACTIVE; ++k) {
                pp += w.read0_weight[j * READ_IN + k * SPAN + lane] * u[k][0];
                if (lane < SPAN - 32) pp += w.read0_weight[j * READ_IN + k * SPAN + lane + 32] * u[k][1];
            }
            const float hidden = warp_sum(pp) + w.read0_bias[j];
            score += w.read2_weight[j] * fmaxf(hidden, 0.0f);
        }
        if (lane == 0) q_out[m] = 1.0f / (1.0f + expf(-score));
    }
}


// ---------------------------------------------------------------- wide: one 384-thread block per board
// Same network, shorter critical path: every phase is spread over 12 warps instead of running a 32-step chain on
// one warp, and a move's 3 x 40 tap inputs are gathered from precomputed (row x tap-matrix) tables, so a move is
// ~24 loads and adds instead of 3 x 32 x 40 multiply-adds. Sums are reassociated: results equal the reference to
// float rounding (~1e-6).
#ifdef TINY_CLOCKS
__device__ long long g_clocks[1024][12];
#define STAMP(i) if (d == 0) g_clocks[b][i] = clock64();
#else
#define STAMP(i)
#endif
constexpr int WIDE = 384;
constexpr int WIDE_WARPS = WIDE / 32;

__device__ __forceinline__ float i8(int packed, int j) { return static_cast<float>(static_cast<signed char>(packed >> (8 * j))); }

// A MoveCode -> its MoveDiff, from the parent's tokens in the mover frame (`tok`): the squares child_tokens
// touches, then move_diff_at (increasing squares, each once, unchanged ones dropped). The same for every lane.
__device__ void decode_move(const uint8_t* tok, uint16_t code, MoveDiff& out) {
    const int from = code & 63, to = (code >> 6) & 63, kind = code >> 12;
    uint8_t sq[12], val[12];
    int n = 0;
    auto get = [&](int s) -> uint8_t {
        for (int i = n - 1; i >= 0; --i)
            if (sq[i] == s) return val[i];
        return tok[s];
    };
    auto touch = [&](int s, uint8_t v) {
        sq[n] = static_cast<uint8_t>(s);
        val[n++] = v;
    };
    for (int s = 0; s < 64; ++s)  // the old en-passant mark goes (at most one)
        if (tok[s] == 13) touch(s, 0);
    uint8_t piece = tok[from];
    if (piece == 14) piece = 4;  // a rook that moves loses its right
    auto lose_rights = [&] {     // the mover's king moved: both its rooks lose their rights
        if (get(0) == 14) touch(0, 4);
        if (get(7) == 14) touch(7, 4);
    };
    if (kind == 1) {
        const bool king_side = to > from;
        touch(from, 0);
        touch(to, 0);
        touch(king_side ? 6 : 2, 6);
        touch(king_side ? 5 : 3, 4);
        lose_rights();
    } else if (kind == 2) {
        touch(from, 0);
        touch(to, piece);
        touch(to - 8, 0);
    } else if (kind == 3) {
        touch(from, 0);
        touch(to, 5);
    } else {
        touch(from, 0);
        touch(to, piece);
        if (piece == 6) lose_rights();
        else if (piece == 1 && to - from == 16) touch((from + to) / 2, 13);
    }
    uint8_t order[12];
    int m = 0;
    for (int i = 0; i < n; ++i) {
        const uint8_t s = sq[i];
        int at = m;
        while (at > 0 && order[at - 1] > s) --at;
        if (at > 0 && order[at - 1] == s) continue;
        for (int k = m; k > at; --k) order[k] = order[k - 1];
        order[at] = s;
        ++m;
    }
    out.parent = 0;
    out.count = 0;
    for (int i = 0; i < m; ++i) {
        const int s = order[i];
        const uint8_t before = tok[s], after = get(s);
        if (before == after || out.count == MAX_CHANGES) continue;
        out.square[out.count] = static_cast<uint8_t>(s);
        out.before[out.count] = before;
        out.after[out.count++] = after;
    }
}

template <bool Q8, bool CODES>
__global__ void __launch_bounds__(WIDE, 3) wide(Weights w, const uint8_t* boards, int count, const int* first_move,
                                             const MoveDiff* diffs, const uint16_t* codes, bool taps, float* v_out,
                                             float* q_out) {
    const int b = blockIdx.x;
    if (b >= count) return;
    const int d = threadIdx.x;
    const int warp = d >> 5, lane = d & 31;

    STAMP(0)
    __shared__ uint8_t tokens[64];
    __shared__ float part_e[3][EMBEDDING];
    __shared__ float code[EMBEDDING];
    __shared__ float part_g[4][EXPERTS];
    __shared__ float logits[EXPERTS];
    __shared__ float reduce[4];
    __shared__ int chosen[ACTIVE];
    __shared__ float weight[ACTIVE];
    __shared__ float part_h[2][ACTIVE][4][WIDTH];
    __shared__ float part_v[ACTIVE][BINS];
    __shared__ float board_taps[ACTIVE][SPAN];
    __shared__ MoveDiff coded[CODES ? MAX_BOARD_MOVES : 1];  // CODES: this board's moves, decoded here

    const uint8_t* board = boards + static_cast<size_t>(b) * 65;
    if (d < 64) {
        const bool flip = board[64] != 0;
        tokens[d] = flip ? c_mirror[board[d ^ 56]] : board[d];
    }
    __syncthreads();
    if (CODES && taps) {  // read only after the barriers below
        const int begin = first_move[b], end = first_move[b + 1];
        for (int i = d; i < end - begin; i += WIDE) decode_move(tokens, codes[begin + i], coded[i]);
    }
    {
        const int g = d >> 7, dim = d & 127;
        float sum = 0;
#pragma unroll
        for (int s = g; s < 64; s += 3) {
            const int t = tokens[s];
            sum += __ldg(&w.embeddings[(16 * s + c_base[t]) * EMBEDDING + dim]);
            if (t >= 13) sum += __ldg(&w.embeddings[(16 * s + t) * EMBEDDING + dim]);
        }
        part_e[g][dim] = sum;
    }
    __syncthreads();
    STAMP(1)

    float sum = 0;
    if (d < EMBEDDING) {
        sum = part_e[0][d] + part_e[1][d] + part_e[2][d];
        const float p = warp_sum(sum);
        if (lane == 0) reduce[warp] = p;
    }
    __syncthreads();
    const float mean = (reduce[0] + reduce[1] + reduce[2] + reduce[3]) / EMBEDDING;
    __syncthreads();
    if (d < EMBEDDING) {
        const float c = sum - mean;
        const float p = warp_sum(c * c);
        if (lane == 0) reduce[warp] = p;
    }
    __syncthreads();
    if (d < EMBEDDING) {
        const float variance = (reduce[0] + reduce[1] + reduce[2] + reduce[3]) / EMBEDDING;
        code[d] = (sum - mean) * rsqrtf(variance + LAYER_NORM_EPS) * w.norm_weight[d] + w.norm_bias[d];
    }
    __syncthreads();
    STAMP(2)

    // gate: 4 threads per expert logit, 32 inputs each
    if (d < 4 * EXPERTS) {
        const int o = d % EXPERTS, q = d / EXPERTS;
        float g = 0;
#pragma unroll 8
        for (int i = 32 * q; i < 32 * q + 32; ++i) g += __ldg(&w.gate_t[i * EXPERTS + o]) * code[i];
        part_g[q][o] = g;
    }
    __syncthreads();
    if (d < EXPERTS) logits[d] = w.gate_bias[d] + ((part_g[0][d] + part_g[1][d]) + (part_g[2][d] + part_g[3][d]));
    __syncthreads();
    STAMP(3)

    // top 3 by logit + route bias (ties: lowest index), weights = softmax of the logits, renormalised over the 3
    if (warp == 0) {
        float l[3], score[3];
        float largest = -INFINITY;
        for (int i = 0; i < 3; ++i) {
            const int e = lane + 32 * i;
            l[i] = e < EXPERTS ? logits[e] : -INFINITY;
            score[i] = e < EXPERTS ? l[i] + w.route_bias[e] : -INFINITY;
            largest = fmaxf(largest, l[i]);
        }
        largest = warp_max(largest);
        float total = 0;
        for (int i = 0; i < 3; ++i) total += lane + 32 * i < EXPERTS ? expf(l[i] - largest) : 0.0f;
        total = warp_sum(total);
        int pick[ACTIVE];
        for (int k = 0; k < ACTIVE; ++k) {
            int best = 1 << 30;
            float best_score = -INFINITY;
            for (int i = 0; i < 3; ++i) {
                const int e = lane + 32 * i;
                bool taken = false;
                for (int j = 0; j < k; ++j) taken |= pick[j] == e;
                if (e < EXPERTS && !taken && (best == (1 << 30) || score[i] > best_score)) best = e, best_score = score[i];
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float os = __shfl_xor_sync(FULL, best_score, offset);
                const int oe = __shfl_xor_sync(FULL, best, offset);
                if (os > best_score || (os == best_score && oe < best)) best_score = os, best = oe;
            }
            pick[k] = best;
        }
        if (lane == 0) {
            float p[ACTIVE];
            for (int k = 0; k < ACTIVE; ++k) p[k] = expf(logits[pick[k]] - largest) / total;
            for (int i = 1; i < ACTIVE; ++i) {
                for (int j = i; j > 0 && p[j] > p[j - 1]; --j) {
                    const float tp = p[j]; p[j] = p[j - 1]; p[j - 1] = tp;
                    const int te = pick[j]; pick[j] = pick[j - 1]; pick[j - 1] = te;
                }
            }
            const float norm = p[0] + p[1] + p[2];
            for (int k = 0; k < ACTIVE; ++k) {
                chosen[k] = pick[k];
                weight[k] = p[k] / norm;
            }
        }
    }
    __syncthreads();


    STAMP(4)
    // The moves' table rows depend only on the moves and the chosen experts: start pulling them into L2 now, so
    // the move phase after the experts finds them there.
    if (taps) {
        const int begin = first_move[b], end = first_move[b + 1];
        for (int p = d; p < (end - begin) * ACTIVE; p += WIDE) {
            const MoveDiff& move = CODES ? coded[p / ACTIVE] : diffs[begin + p / ACTIVE];
            const float* base = w.move_pre + static_cast<size_t>(chosen[p % ACTIVE]) * ROWS * SPAN;
            for (int i = 0; i < move.count; ++i) {
                const int sq = move.square[i], left = move.before[i], came = move.after[i];
                if (left != 0) {
                    const float* row = base + ((c_mover[left] ? 0 : 1) * EXPERTS * ROWS + 16 * sq + left) * SPAN;
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(row));
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(row + SPAN - 1));
                }
                if (came != 0) {
                    const float* row = base + (2 * EXPERTS * ROWS + 16 * sq + came) * SPAN;
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(row));
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(row + SPAN - 1));
                }
            }
        }
    }
    // experts: 4 warps per chosen expert; each warp sums a quarter of the inputs, every warp of the expert keeps
    // the full stream h in registers (identical copies), partial sums go through shared memory (double buffered)
    const int k = warp >> 2, quarter = warp & 3;
    const int e = chosen[k];
    float h;
    {
        float acc = 0;
        if (Q8) {
            const int* input = w.input_q + static_cast<size_t>(e) * (EMBEDDING / 4) * WIDTH;
#pragma unroll
            for (int i4 = 8 * quarter; i4 < 8 * quarter + 8; ++i4) {
                const int packed = __ldg(&input[i4 * WIDTH + lane]);
                for (int j = 0; j < 4; ++j) acc += code[4 * i4 + j] * i8(packed, j);
            }
        } else {
            const float* input = w.input_weight + static_cast<size_t>(e) * EMBEDDING * WIDTH;
#pragma unroll 8
            for (int i = 32 * quarter; i < 32 * quarter + 32; ++i) acc += code[i] * __ldg(&input[i * WIDTH + lane]);
        }
        part_h[1][k][quarter][lane] = acc;
        __syncthreads();
        const float sum_in = (part_h[1][k][0][lane] + part_h[1][k][1][lane]) + (part_h[1][k][2][lane] + part_h[1][k][3][lane]);
        h = w.input_bias[e * WIDTH + lane] + (Q8 ? w.input_scale[e * WIDTH + lane] * sum_in : sum_in);
    }
    // int8: every layer's weights, bias, scale and tap column for this thread are loaded up front (~50 registers),
    // so the layer loop never waits on memory
    int wq[Q8 ? LAYERS : 1][2];
    float bq[Q8 ? LAYERS : 1], sq[Q8 ? LAYERS : 1], tq[Q8 ? LAYERS : 1];
    if (Q8) {
#pragma unroll
        for (int l = 0; l < LAYERS; ++l) {
            const int* layer = w.layer_q + (static_cast<size_t>(l) * EXPERTS + e) * (WIDTH / 4) * WIDTH;
            wq[l][0] = __ldg(&layer[(2 * quarter) * WIDTH + lane]);
            wq[l][1] = __ldg(&layer[(2 * quarter + 1) * WIDTH + lane]);
            bq[l] = __ldg(&w.layer_bias[(l * EXPERTS + e) * WIDTH + lane]);
            sq[l] = __ldg(&w.layer_scale[(l * EXPERTS + e) * WIDTH + lane]);
            tq[l] = taps ? __ldg(&w.tap_weight[((e * LAYERS + l) * TAP_IN + lane) * TAPS + quarter]) : 0.0f;
        }
    }
    float hs[Q8 ? LAYERS : 1];  // int8: the stream after each layer, for the board taps after the loop
#pragma unroll
    for (int l = 0; l < LAYERS; ++l) {
        float acc = 0;
        if (Q8) {
            float acc1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += __shfl_sync(FULL, h, 8 * quarter + j) * i8(wq[l][0], j);
                acc1 += __shfl_sync(FULL, h, 8 * quarter + 4 + j) * i8(wq[l][1], j);
            }
            acc += acc1;
        } else {
            const float* layer = w.layer_weight + (static_cast<size_t>(l) * EXPERTS + e) * WIDTH * WIDTH;
#pragma unroll
            for (int i = 8 * quarter; i < 8 * quarter + 8; ++i) acc += __shfl_sync(FULL, h, i) * __ldg(&layer[i * WIDTH + lane]);
        }
        part_h[l & 1][k][quarter][lane] = acc;
        __syncthreads();
        const float sum_l = (part_h[l & 1][k][0][lane] + part_h[l & 1][k][1][lane]) +
                            (part_h[l & 1][k][2][lane] + part_h[l & 1][k][3][lane]);
        const float a = Q8 ? bq[l] + sq[l] * sum_l : w.layer_bias[(l * EXPERTS + e) * WIDTH + lane] + sum_l;
        h += fmaxf(a, 0.0f);
        if (Q8) {
            hs[l] = h;
        } else if (taps) {
            const float4 tw = reinterpret_cast<const float4*>(w.tap_weight)[(e * LAYERS + l) * TAP_IN + lane];
            const float c = quarter == 0 ? tw.x : quarter == 1 ? tw.y : quarter == 2 ? tw.z : tw.w;
            const float t = warp_sum(h * c);
            if (lane == 0) board_taps[k][l * TAPS + quarter] = t;
        }
    }

    STAMP(5)
    if (Q8 && taps) {
        float t[LAYERS];
#pragma unroll
        for (int l = 0; l < LAYERS; ++l) t[l] = hs[l] * tq[l];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int l = 0; l < LAYERS; ++l) t[l] += __shfl_xor_sync(FULL, t[l], offset);
        }
        if (lane == 0) {
#pragma unroll
            for (int l = 0; l < LAYERS; ++l) board_taps[k][l * TAPS + quarter] = t[l];
        }
    }
    // value head: warp (k, 0) sums slot k's 32 inputs for every bin
    if (quarter == 0) {
        const float x = weight[k] * h;
        float logit = 0;
#pragma unroll 8
        for (int i = 0; i < WIDTH; ++i) logit += __ldg(&w.head_t[(k * WIDTH + i) * BINS + lane]) * __shfl_sync(FULL, x, i);
        part_v[k][lane] = logit;
    }
    __syncthreads();
    if (warp == 0) {
        const float logit = w.head_bias[lane] + (part_v[0][lane] + part_v[1][lane] + part_v[2][lane]);
        const float largest = warp_max(logit);
        const float p = expf(logit - largest);
        const float mass = warp_sum(p);
        const float expected = warp_sum(p * (static_cast<float>(lane) / (BINS - 1)));
        if (lane == 0) v_out[b] = expected / mass;
    }

    STAMP(6)
    if (!taps) return;

    // moves: a move per warp; lane j holds tap inputs j and j + 32 (j < 8) of each chosen expert
    const int begin = first_move[b], end = first_move[b + 1];
    const bool second = lane < SPAN - 32;
    for (int m = begin + warp; m < end; m += WIDE_WARPS) {
        const MoveDiff& move = CODES ? coded[m - begin] : diffs[m];
        float u0[ACTIVE], u1[ACTIVE];
        const int changes = move.count;
#pragma unroll
        for (int kk = 0; kk < ACTIVE; ++kk) {
            const int ee = chosen[kk];
            float a0 = board_taps[kk][lane] + __ldg(&w.tap_bias[ee * SPAN + lane]);
            float a1 = second ? board_taps[kk][lane + 32] + __ldg(&w.tap_bias[ee * SPAN + lane + 32]) : 0.0f;
            u0[kk] = a0;
            u1[kk] = a1;
        }
        // rows of the changed squares, each multiplied into all 3 experts: up to 4 squares unrolled, rest looped
        auto add_square = [&](int i) {
            const int sq = move.square[i], left = move.before[i], came = move.after[i];
            const int r_left = ((c_mover[left] ? 0 : 1) * EXPERTS * ROWS + 16 * sq + left) * SPAN;
            const int r_came = (2 * EXPERTS * ROWS + 16 * sq + came) * SPAN;
#pragma unroll
            for (int kk = 0; kk < ACTIVE; ++kk) {
                const float* base = w.move_pre + static_cast<size_t>(chosen[kk]) * ROWS * SPAN;
                if (left != 0) {
                    u0[kk] += __ldg(&base[r_left + lane]);
                    if (second) u1[kk] += __ldg(&base[r_left + lane + 32]);
                }
                if (came != 0) {
                    u0[kk] += __ldg(&base[r_came + lane]);
                    if (second) u1[kk] += __ldg(&base[r_came + lane + 32]);
                }
            }
        };
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (i < changes) add_square(i);
        for (int i = 4; i < changes; ++i) add_square(i);
#pragma unroll
        for (int kk = 0; kk < ACTIVE; ++kk) {
            u0[kk] = fmaxf(u0[kk], 0.0f);
            u1[kk] = second ? fmaxf(u1[kk], 0.0f) : 0.0f;
        }
        float pp[HIDDEN];
#pragma unroll
        for (int j = 0; j < HIDDEN; ++j) {
            float x = 0;
#pragma unroll
            for (int kk = 0; kk < ACTIVE; ++kk) {
                x += __ldg(&w.read0_weight[j * READ_IN + kk * SPAN + lane]) * u0[kk];
                if (second) x += __ldg(&w.read0_weight[j * READ_IN + kk * SPAN + lane + 32]) * u1[kk];
            }
            pp[j] = x;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int j = 0; j < HIDDEN; ++j) pp[j] += __shfl_xor_sync(FULL, pp[j], offset);
        }
        if (lane == 0) {
            float score = w.read2_bias[0];
            for (int j = 0; j < HIDDEN; ++j) score += w.read2_weight[j] * fmaxf(pp[j] + w.read0_bias[j], 0.0f);
            q_out[m] = 1.0f / (1.0f + expf(-score));
        }
    }
    __syncthreads();
    STAMP(7)
}

// move_pre[t][e][r][j] = sum_d table_t[r][d] * tap_move_t[e][d][j] (table 1 negated): one thread per output
__global__ void precompute_moves(const float* from, const float* capture, const float* to, const float* tap_move,
                                 float* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(3) * EXPERTS * ROWS * SPAN;
    if (i >= total) return;
    const int j = i % SPAN;
    const int r = (i / SPAN) % ROWS;
    const int e = (i / (static_cast<size_t>(SPAN) * ROWS)) % EXPERTS;
    const int t = i / (static_cast<size_t>(SPAN) * ROWS * EXPERTS);
    const float* row = (t == 0 ? from : t == 1 ? capture : to) + static_cast<size_t>(r) * MOVE_WIDTH;
    double acc = 0;
    for (int d = 0; d < MOVE_WIDTH; ++d) acc += static_cast<double>(row[d]) * tap_move[(static_cast<size_t>(e) * MOVE_WIDTH + d) * SPAN + j];
    out[i] = static_cast<float>(t == 1 ? -acc : acc);
}

std::vector<float> transpose(const std::vector<float>& m, int rows, int cols) {
    std::vector<float> t(m.size());
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) t[static_cast<size_t>(c) * rows + r] = m[static_cast<size_t>(r) * cols + c];
    return t;
}

int blocks(int items, int per_block) { return (items + per_block - 1) / per_block; }

}  // namespace

struct CudaNet::Device {
    std::vector<float*> allocations;
    Weights w{};
    uint8_t* boards = nullptr;
    MoveDiff* diffs = nullptr;
    float *code = nullptr, *weight = nullptr, *board_taps = nullptr, *slots = nullptr, *v = nullptr, *q = nullptr;
    int* chosen = nullptr;
    // One stream and pinned host buffers: every copy is asynchronous and a call synchronises once.
    cudaStream_t stream = nullptr;
    uint8_t* h_boards = nullptr;
    MoveDiff* h_diffs = nullptr;
    float *h_v = nullptr, *h_q = nullptr;
    // Fused path: inputs (first-move offsets, diffs, boards) and outputs (v, q) each in one packed buffer, per
    // context: calls from different search threads run on their own streams at the same time.
    struct Context {
        cudaStream_t stream = nullptr;
        uint8_t *h_in = nullptr, *d_in = nullptr;
        float *h_out = nullptr, *d_out = nullptr;
        std::chrono::steady_clock::time_point started;  // the call in flight (profile)
    };
    std::vector<Context> contexts;
    std::vector<int> free_contexts;
    std::mutex context_mutex, separate_mutex;
    std::condition_variable context_ready;
    size_t in_bytes = 0;
    int acquire() {
        std::unique_lock<std::mutex> lock(context_mutex);
        context_ready.wait(lock, [&] { return !free_contexts.empty(); });
        const int c = free_contexts.back();
        free_contexts.pop_back();
        return c;
    }
    void release(int c) {
        {
            std::lock_guard<std::mutex> lock(context_mutex);
            free_contexts.push_back(c);
        }
        context_ready.notify_one();
    }
    bool use_fused = true;
    bool use_wide = true;
    bool use_q8 = false;

    const float* upload(const std::vector<float>& host) {
        float* device = nullptr;
        CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
        allocations.push_back(device);
        return device;
    }

    template <typename T>
    T* buffer(size_t count) {
        void* device = nullptr;
        CUDA_CHECK(cudaMalloc(&device, count * sizeof(T)));
        allocations.push_back(static_cast<float*>(device));
        return static_cast<T*>(device);
    }
};

CudaNet::CudaNet(const NetWeights& n, int max_boards, int max_moves, int device)
    : max_boards_(max_boards), max_moves_(max_moves), d_(new Device) {
    CUDA_CHECK(cudaSetDevice(device));
    {
      // How a thread waits for its call: TINY_SYNC=spin (CUDA's default here: a core per waiting thread), yield
      // (spin with sched_yield, leaving the core to other search threads) or block (sleep until done).
      const char* sync = std::getenv("TINY_SYNC");
      const std::string mode = sync ? sync : "yield";
      const unsigned flags = mode == "spin" ? cudaDeviceScheduleSpin
                             : mode == "block" ? cudaDeviceScheduleBlockingSync
                                               : cudaDeviceScheduleYield;
      cudaSetDeviceFlags(flags);  // fails harmlessly if the context already exists
      cudaGetLastError();
    }
    Weights& w = d_->w;
    w.embeddings = d_->upload(n.embeddings);
    w.norm_weight = d_->upload(n.norm_weight);
    w.norm_bias = d_->upload(n.norm_bias);
    w.gate_t = d_->upload(transpose(n.gate_weight, EXPERTS, EMBEDDING));  // (128, 80)
    w.gate_bias = d_->upload(n.gate_bias);
    w.route_bias = d_->upload(n.route_bias);
    w.input_weight = d_->upload(n.input_weight);
    w.input_bias = d_->upload(n.input_bias);
    w.layer_weight = d_->upload(n.layer_weight);
    w.layer_bias = d_->upload(n.layer_bias);
    w.head_t = d_->upload(transpose(n.head_weight, BINS, ACTIVE * WIDTH));  // (96, 32)
    w.head_bias = d_->upload(n.head_bias);
    w.move_from = d_->upload(n.move_from);
    w.move_to = d_->upload(n.move_to);
    w.move_capture = d_->upload(n.move_capture);
    w.tap_weight = d_->upload(n.tap_weight);
    // Move half of the taps as (expert, move column d, layer x tap): 40 consecutive floats per (e, d).
    std::vector<float> tap_move(static_cast<size_t>(EXPERTS) * MOVE_WIDTH * SPAN);
    for (int e = 0; e < EXPERTS; ++e)
        for (int l = 0; l < LAYERS; ++l)
            for (int d = 0; d < MOVE_WIDTH; ++d)
                for (int t = 0; t < TAPS; ++t)
                    tap_move[(static_cast<size_t>(e) * MOVE_WIDTH + d) * SPAN + l * TAPS + t] =
                        n.tap_weight[((static_cast<size_t>(e) * LAYERS + l) * TAP_IN + WIDTH + d) * TAPS + t];
    w.tap_move_t = d_->upload(tap_move);
    {
        // wide kernel: each move row times each expert's move tap matrix (double precision, then float), on the GPU
        const size_t total = static_cast<size_t>(3) * EXPERTS * ROWS * SPAN;
        float* pre = d_->buffer<float>(total);
        precompute_moves<<<static_cast<unsigned>((total + 255) / 256), 256>>>(w.move_from, w.move_capture, w.move_to,
                                                                            w.tap_move_t, pre);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        w.move_pre = pre;
    }
    {
        // int8 experts: symmetric, one scale per (expert, output) column of each layer
        auto quantize = [](const float* m, int rows, int cols, std::vector<int>& packed, std::vector<float>& scale) {
            const size_t p0 = packed.size(), s0 = scale.size();
            packed.resize(p0 + static_cast<size_t>(rows / 4) * cols);
            scale.resize(s0 + cols);
            for (int c = 0; c < cols; ++c) {
                float largest = 0;
                for (int r = 0; r < rows; ++r) largest = std::max(largest, std::fabs(m[static_cast<size_t>(r) * cols + c]));
                const float sc = largest > 0 ? largest / 127.0f : 1.0f;
                scale[s0 + c] = sc;
                for (int r4 = 0; r4 < rows / 4; ++r4) {
                    uint32_t word = 0;
                    for (int j = 0; j < 4; ++j) {
                        const float x = m[static_cast<size_t>(4 * r4 + j) * cols + c] / sc;
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(x))));
                        word |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (8 * j);
                    }
                    packed[p0 + static_cast<size_t>(r4) * cols + c] = static_cast<int>(word);
                }
            }
        };
        std::vector<int> iq, lq;
        std::vector<float> is, ls;
        for (int e = 0; e < EXPERTS; ++e)
            quantize(&n.input_weight[static_cast<size_t>(e) * EMBEDDING * WIDTH], EMBEDDING, WIDTH, iq, is);
        for (int l = 0; l < LAYERS; ++l)
            for (int e = 0; e < EXPERTS; ++e)
                quantize(&n.layer_weight[(static_cast<size_t>(l) * EXPERTS + e) * WIDTH * WIDTH], WIDTH, WIDTH, lq, ls);
        auto upload_int = [&](const std::vector<int>& v) {
            int* dptr = d_->buffer<int>(v.size());
            CUDA_CHECK(cudaMemcpy(dptr, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
            return static_cast<const int*>(dptr);
        };
        w.input_q = upload_int(iq);
        w.layer_q = upload_int(lq);
        w.input_scale = d_->upload(is);
        w.layer_scale = d_->upload(ls);
    }
    w.tap_bias = d_->upload(n.tap_bias);
    w.read0_weight = d_->upload(n.read0_weight);
    w.read0_bias = d_->upload(n.read0_bias);
    w.read2_weight = d_->upload(n.read2_weight);
    w.read2_bias = d_->upload(n.read2_bias);

    const size_t boards = static_cast<size_t>(max_boards);
    d_->boards = d_->buffer<uint8_t>(boards * 65);
    d_->diffs = d_->buffer<MoveDiff>(static_cast<size_t>(max_moves));
    d_->code = d_->buffer<float>(boards * EMBEDDING);
    d_->chosen = d_->buffer<int>(boards * ACTIVE);
    d_->weight = d_->buffer<float>(boards * ACTIVE);
    d_->board_taps = d_->buffer<float>(boards * ACTIVE * SPAN);
    d_->slots = d_->buffer<float>(boards * ACTIVE * WIDTH);
    d_->v = d_->buffer<float>(boards);
    d_->q = d_->buffer<float>(static_cast<size_t>(max_moves));
    CUDA_CHECK(cudaStreamCreateWithFlags(&d_->stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMallocHost(&d_->h_boards, boards * 65));
    CUDA_CHECK(cudaMallocHost(&d_->h_diffs, static_cast<size_t>(max_moves) * sizeof(MoveDiff)));
    CUDA_CHECK(cudaMallocHost(&d_->h_v, boards * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&d_->h_q, static_cast<size_t>(max_moves) * sizeof(float)));
    d_->in_bytes = (boards + 1) * sizeof(int) + static_cast<size_t>(max_moves) * sizeof(MoveDiff) + boards * 65;
    const char* streams = std::getenv("TINY_STREAMS");
    const int contexts = std::max(1, streams ? std::atoi(streams) : 8);  // one per search thread (6 by default)
    d_->contexts.resize(contexts);
    for (int c = 0; c < contexts; ++c) {
        Device::Context& x = d_->contexts[c];
        CUDA_CHECK(cudaStreamCreateWithFlags(&x.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMallocHost(&x.h_in, d_->in_bytes));
        x.d_in = d_->buffer<uint8_t>(d_->in_bytes);
        CUDA_CHECK(cudaMallocHost(&x.h_out, (boards + static_cast<size_t>(max_moves)) * sizeof(float)));
        x.d_out = d_->buffer<float>(boards + static_cast<size_t>(max_moves));
        d_->free_contexts.push_back(c);
    }
    const char* kernels = std::getenv("TINY_KERNELS");
    d_->use_fused = !(kernels && std::string(kernels) == "separate");
    const char* weights_mode = std::getenv("TINY_WEIGHTS");
    d_->use_q8 = !(weights_mode && std::string(weights_mode) == "fp32");  // int8 experts by default; TINY_WEIGHTS=fp32 opts out
    d_->use_wide = !(kernels && (std::string(kernels) == "separate" || std::string(kernels) == "fused"));
}

CudaNet::~CudaNet() {
    for (float* p : d_->allocations) cudaFree(p);
    cudaFreeHost(d_->h_boards);
    cudaFreeHost(d_->h_diffs);
    cudaFreeHost(d_->h_v);
    cudaFreeHost(d_->h_q);
    for (auto& x : d_->contexts) {
        cudaFreeHost(x.h_in);
        cudaFreeHost(x.h_out);
        if (x.stream) cudaStreamDestroy(x.stream);
    }
    if (d_->stream) cudaStreamDestroy(d_->stream);
    delete d_;
}

void CudaNet::trunk(const uint8_t* boards, int count, bool taps) {
    if (count > max_boards_) throw std::runtime_error("CudaNet: batch larger than max_boards");
    cudaStream_t s = d_->stream;
    std::memcpy(d_->h_boards, boards, static_cast<size_t>(count) * 65);
    CUDA_CHECK(cudaMemcpyAsync(d_->boards, d_->h_boards, static_cast<size_t>(count) * 65, cudaMemcpyHostToDevice, s));
    embed_gate<<<count, EMBEDDING, 0, s>>>(d_->w, d_->boards, count, d_->code, d_->chosen, d_->weight);
    const int pairs = count * ACTIVE;
    experts<<<blocks(pairs, WARPS), 32 * WARPS, 0, s>>>(d_->w, d_->code, d_->chosen, d_->weight, pairs, taps,
                                                       d_->board_taps, d_->slots);
    head<<<blocks(count, WARPS), 32 * WARPS, 0, s>>>(d_->w, d_->slots, count, d_->v);
    CUDA_CHECK(cudaGetLastError());
}

// One launch, one copy in, one copy out. `diffs` must be ordered by parent (as the backend builds them).
double g_fused_seconds = 0;  // profiling: time inside run_fused (copies + kernel + sync)
long long g_fused_calls = 0;
struct FusedReport {
    ~FusedReport() {
        if (std::getenv("TINY_PROFILE"))
            std::fprintf(stderr, "tiny fused: %lld calls, %.1f ms total, %.3f ms per call\n", g_fused_calls,
                         g_fused_seconds * 1000, g_fused_calls ? g_fused_seconds * 1000 / g_fused_calls : 0.0);
    }
} g_fused_report;

// Queues one fused call on a free stream context and returns the context (held until finish_fused).
// `codes` (with `first_in`, boards + 1 entries): moves as MoveCodes for the wide kernel; otherwise `diffs`.
static int launch_fused(CudaNet::Device* dv, const Weights& w, const uint8_t* boards, int count,
                        const MoveDiff* diffs, int moves_count, bool taps, const int* first_in = nullptr,
                        const uint16_t* codes = nullptr) {
    const int context = dv->acquire();
    CudaNet::Device::Context& cx = dv->contexts[context];
    cx.started = std::chrono::steady_clock::now();
    const size_t offsets_bytes = static_cast<size_t>(count + 1) * sizeof(int);
    const size_t diffs_bytes = codes ? (static_cast<size_t>(moves_count) * sizeof(uint16_t) + 3) / 4 * 4
                                     : static_cast<size_t>(moves_count) * sizeof(MoveDiff);
    int* first = reinterpret_cast<int*>(cx.h_in);
    if (codes) {
        for (int b = 0; b <= count; ++b) first[b] = first_in[b] - first_in[0];
        std::memcpy(cx.h_in + offsets_bytes, codes, static_cast<size_t>(moves_count) * sizeof(uint16_t));
    } else {
        int m = 0;
        for (int b = 0; b < count; ++b) {
            first[b] = m;
            while (m < moves_count && diffs[m].parent == b) ++m;
        }
        first[count] = moves_count;
        if (m != moves_count) throw std::runtime_error("CudaNet: move diffs not ordered by parent");
        std::memcpy(cx.h_in + offsets_bytes, diffs, diffs_bytes);
    }
    std::memcpy(cx.h_in + offsets_bytes + diffs_bytes, boards, static_cast<size_t>(count) * 65);
    const size_t total = offsets_bytes + diffs_bytes + static_cast<size_t>(count) * 65;
    cudaStream_t s = cx.stream;
    CUDA_CHECK(cudaMemcpyAsync(cx.d_in, cx.h_in, total, cudaMemcpyHostToDevice, s));
    const int* d_first = reinterpret_cast<const int*>(cx.d_in);
    const MoveDiff* d_diffs = reinterpret_cast<const MoveDiff*>(cx.d_in + offsets_bytes);
    const uint16_t* d_codes = reinterpret_cast<const uint16_t*>(cx.d_in + offsets_bytes);
    const uint8_t* d_boards = cx.d_in + offsets_bytes + diffs_bytes;
    if (codes && dv->use_q8)
        wide<true, true><<<count, WIDE, 0, s>>>(w, d_boards, count, d_first, nullptr, d_codes, taps, cx.d_out,
                                                cx.d_out + count);
    else if (codes)
        wide<false, true><<<count, WIDE, 0, s>>>(w, d_boards, count, d_first, nullptr, d_codes, taps, cx.d_out,
                                                 cx.d_out + count);
    else if (dv->use_wide && dv->use_q8)
        wide<true, false><<<count, WIDE, 0, s>>>(w, d_boards, count, d_first, d_diffs, nullptr, taps, cx.d_out,
                                                 cx.d_out + count);
    else if (dv->use_wide)
        wide<false, false><<<count, WIDE, 0, s>>>(w, d_boards, count, d_first, d_diffs, nullptr, taps, cx.d_out,
                                                  cx.d_out + count);
    else
        fused<<<count, EMBEDDING, 0, s>>>(w, d_boards, count, d_first, d_diffs, taps, cx.d_out, cx.d_out + count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(cx.h_out, cx.d_out, (static_cast<size_t>(count) + moves_count) * sizeof(float),
                               cudaMemcpyDeviceToHost, s));
    return context;
}

// Waits for a launched call, copies V and Q out and frees its context.
static void finish_fused(CudaNet::Device* dv, int context, int count, int moves_count, float* v, float* q) {
    struct Release {
        CudaNet::Device* dv;
        int c;
        ~Release() { dv->release(c); }
    } release{dv, context};
    CudaNet::Device::Context& cx = dv->contexts[context];
    CUDA_CHECK(cudaStreamSynchronize(cx.stream));
    std::memcpy(v, cx.h_out, static_cast<size_t>(count) * sizeof(float));
    if (moves_count > 0) std::memcpy(q, cx.h_out + count, static_cast<size_t>(moves_count) * sizeof(float));
    std::lock_guard<std::mutex> lock(dv->separate_mutex);  // the profile counters
    g_fused_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - cx.started).count();
    ++g_fused_calls;
}

static void run_fused(CudaNet::Device* dv, const Weights& w, const uint8_t* boards, int count, const MoveDiff* diffs,
                      int moves_count, bool taps, float* v, float* q, const int* first_in = nullptr,
                      const uint16_t* codes = nullptr) {
    const int context = launch_fused(dv, w, boards, count, diffs, moves_count, taps, first_in, codes);
    finish_fused(dv, context, count, moves_count, v, q);
}

void CudaNet::evaluate(const uint8_t* boards, int count, float* v) {
    if (count <= 0) return;
    if (count > max_boards_) throw std::runtime_error("CudaNet: batch larger than max_boards");
    if (d_->use_fused) {
        run_fused(d_, d_->w, boards, count, nullptr, 0, false, v, nullptr);
        return;
    }
    std::lock_guard<std::mutex> lock(d_->separate_mutex);
    trunk(boards, count, false);
    CUDA_CHECK(cudaMemcpyAsync(d_->h_v, d_->v, static_cast<size_t>(count) * sizeof(float), cudaMemcpyDeviceToHost,
                               d_->stream));
    CUDA_CHECK(cudaStreamSynchronize(d_->stream));
    std::memcpy(v, d_->h_v, static_cast<size_t>(count) * sizeof(float));
}

void CudaNet::expand(const uint8_t* parents, int boards, const MoveDiff* diffs, int count, float* v, float* q,
                     int32_t* chosen) {
    if (boards <= 0) return;
    if (count > max_moves_) throw std::runtime_error("CudaNet: more moves than max_moves");
    if (d_->use_fused && !chosen) {
        if (boards > max_boards_) throw std::runtime_error("CudaNet: batch larger than max_boards");
        run_fused(d_, d_->w, parents, boards, diffs, count, true, v, q);
        return;
    }
    std::lock_guard<std::mutex> lock(d_->separate_mutex);
    trunk(parents, boards, true);
    cudaStream_t s = d_->stream;
    if (count > 0) {
        std::memcpy(d_->h_diffs, diffs, static_cast<size_t>(count) * sizeof(MoveDiff));
        CUDA_CHECK(cudaMemcpyAsync(d_->diffs, d_->h_diffs, static_cast<size_t>(count) * sizeof(MoveDiff),
                                   cudaMemcpyHostToDevice, s));
        moves<<<blocks(count, WARPS), 32 * WARPS, 0, s>>>(d_->w, d_->diffs, count, d_->chosen, d_->board_taps, d_->q);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(d_->h_q, d_->q, static_cast<size_t>(count) * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_->h_v, d_->v, static_cast<size_t>(boards) * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (count > 0) std::memcpy(q, d_->h_q, static_cast<size_t>(count) * sizeof(float));
    std::memcpy(v, d_->h_v, static_cast<size_t>(boards) * sizeof(float));
    if (chosen) {
        CUDA_CHECK(cudaMemcpy(chosen, d_->chosen, static_cast<size_t>(boards) * ACTIVE * sizeof(int),
                              cudaMemcpyDeviceToHost));
    }
}

bool CudaNet::expand_codes(const uint8_t* parents, int boards, const int* first, const uint16_t* codes, int count,
                           float* v, float* q) {
    if (!d_->use_fused || !d_->use_wide) return false;
    if (boards <= 0) return true;
    if (boards > max_boards_) throw std::runtime_error("CudaNet: batch larger than max_boards");
    if (count > max_moves_) throw std::runtime_error("CudaNet: more moves than max_moves");
    for (int b = 0; b < boards; ++b)
        if (first[b + 1] - first[b] > MAX_BOARD_MOVES) throw std::runtime_error("CudaNet: too many moves for a board");
    run_fused(d_, d_->w, parents, boards, nullptr, count, true, v, q, first, codes);
    return true;
}

int CudaNet::launch(const uint8_t* boards, int count, const int* first, const uint16_t* codes, int moves,
                    bool taps) {
    if (!d_->use_fused || (codes && !d_->use_wide)) return -1;
    if (count <= 0 || count > max_boards_ || moves > max_moves_) return -1;
    if (codes)
        for (int b = 0; b < count; ++b)
            if (first[b + 1] - first[b] > MAX_BOARD_MOVES) return -1;
    return launch_fused(d_, d_->w, boards, count, nullptr, moves, taps, codes ? first : nullptr, codes);
}

void CudaNet::finish(int handle, int count, int moves, float* v, float* q) {
    finish_fused(d_, handle, count, moves, v, q);
}

#ifdef TINY_CLOCKS
void tiny_read_clocks(long long* out, int blocks) { cudaMemcpyFromSymbol(out, g_clocks, blocks * 12 * sizeof(long long)); }
#endif

namespace {

// The search's view of the GPU network: batches of any size, split to the buffers' limits.
class CudaEvaluator : public Evaluator {
public:
    CudaEvaluator(const NetWeights& weights, int max_boards, int max_moves, int device)
        : net_(weights, max_boards, max_moves, device), device_(device) {}
    // The search calls from its own GPU thread: the device is set per call.
    void evaluate(const uint8_t* boards, int count, float* v) override {
        CUDA_CHECK(cudaSetDevice(device_));
        for (int start = 0; start < count; start += net_.max_boards())
            net_.evaluate(boards + static_cast<size_t>(start) * 65, std::min(net_.max_boards(), count - start),
                          v + start);
    }
    void expand(const uint8_t* parents, int boards, const uint8_t*, const MoveDiff* moves, int count, float* v,
                float* q) override {
        CUDA_CHECK(cudaSetDevice(device_));
        chunked_expand(net_, net_.max_boards(), net_.max_moves(), parents, boards, moves, count, v, q);
    }
    int launch(const uint8_t* boards, int count, const int* first, const uint16_t* codes, int moves,
               bool taps) override {
        CUDA_CHECK(cudaSetDevice(device_));
        return net_.launch(boards, count, first, codes, moves, taps);
    }
    void finish(int handle, int count, int moves, float* v, float* q) override {
        CUDA_CHECK(cudaSetDevice(device_));
        net_.finish(handle, count, moves, v, q);
    }
    bool expand_codes(const uint8_t* parents, int boards, const int* first, const uint16_t* codes, int count,
                      float* v, float* q) override {
        CUDA_CHECK(cudaSetDevice(device_));
        // Chunks within the buffers' limits; each chunk's `first` is rebased by run_fused.
        int board = 0;
        while (board < boards) {
            int end = board;
            while (end < boards && end - board < net_.max_boards() &&
                   (end == board || first[end + 1] - first[board] <= net_.max_moves()))
                ++end;
            if (!net_.expand_codes(parents + static_cast<size_t>(board) * 65, end - board, first + board,
                                   codes + first[board], first[end] - first[board], v + board, q + first[board]))
                return false;
            board = end;
        }
        return true;
    }
    bool reads_children() const override { return false; }

private:
    CudaNet net_;
    int device_;
};

}  // namespace

std::unique_ptr<Evaluator> make_cuda_evaluator(const NetWeights& weights, int max_boards, int max_moves,
                                               int device) {
    return std::make_unique<CudaEvaluator>(weights, max_boards, max_moves, device);
}

}  // namespace hybrid
