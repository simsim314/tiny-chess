// CUDA forward pass of TopExpertsWithMoves, matching net_cpu.cpp (the reference) to float32 rounding.
//
//   embed_gate  one block (128 threads) per board: embedding sum, LayerNorm, gate, top 3
//   experts     one warp per (board, slot): input layer + 10 residual blocks; optional board taps
//   head        one warp per board: 96 -> 32 bins, softmax, expected value
//   moves       one warp per move: move code, 120 taps, 120 -> 8 -> 1, sigmoid
#include <cuda_runtime.h>

#include <cstdio>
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
}

CudaNet::~CudaNet() {
    for (float* p : d_->allocations) cudaFree(p);
    delete d_;
}

void CudaNet::trunk(const uint8_t* boards, int count, bool taps) {
    if (count > max_boards_) throw std::runtime_error("CudaNet: batch larger than max_boards");
    CUDA_CHECK(cudaMemcpy(d_->boards, boards, static_cast<size_t>(count) * 65, cudaMemcpyHostToDevice));
    embed_gate<<<count, EMBEDDING>>>(d_->w, d_->boards, count, d_->code, d_->chosen, d_->weight);
    const int pairs = count * ACTIVE;
    experts<<<blocks(pairs, WARPS), 32 * WARPS>>>(d_->w, d_->code, d_->chosen, d_->weight, pairs, taps,
                                                 d_->board_taps, d_->slots);
    head<<<blocks(count, WARPS), 32 * WARPS>>>(d_->w, d_->slots, count, d_->v);
    CUDA_CHECK(cudaGetLastError());
}

void CudaNet::evaluate(const uint8_t* boards, int count, float* v) {
    if (count <= 0) return;
    trunk(boards, count, false);
    CUDA_CHECK(cudaMemcpy(v, d_->v, static_cast<size_t>(count) * sizeof(float), cudaMemcpyDeviceToHost));
}

void CudaNet::expand(const uint8_t* parents, int boards, const MoveDiff* diffs, int count, float* v, float* q,
                     int32_t* chosen) {
    if (boards <= 0) return;
    if (count > max_moves_) throw std::runtime_error("CudaNet: more moves than max_moves");
    trunk(parents, boards, true);
    if (count > 0) {
        CUDA_CHECK(cudaMemcpy(d_->diffs, diffs, static_cast<size_t>(count) * sizeof(MoveDiff), cudaMemcpyHostToDevice));
        moves<<<blocks(count, WARPS), 32 * WARPS>>>(d_->w, d_->diffs, count, d_->chosen, d_->board_taps, d_->q);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(q, d_->q, static_cast<size_t>(count) * sizeof(float), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaMemcpy(v, d_->v, static_cast<size_t>(boards) * sizeof(float), cudaMemcpyDeviceToHost));
    if (chosen) {
        CUDA_CHECK(cudaMemcpy(chosen, d_->chosen, static_cast<size_t>(boards) * ACTIVE * sizeof(int),
                              cudaMemcpyDeviceToHost));
    }
}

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
