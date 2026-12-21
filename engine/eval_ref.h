// The whole network in plain C++ on the CPU: the reference that the GPU kernels must match bit for bit.
// Read this file first: the GPU version (search/eval_*.cuh) computes exactly this, only split across threads.
//
//   1. features   rows of both views (features.cuh): ~30-130 int8 threat / pawn-pair rows + one int16 row per piece
//   2. accumulate acc[view] = bias + sum of the rows (int16, wrapping as Stockfish); psqt[view][8] likewise
//   3. transform  l0[j] = clamp(acc[j], 0, 255) * clamp(acc[j + 512], 0, 255) / 512 for both views (1024 x u8),
//                 the side to move's view first
//   4. layer stack bucket = (pieces - 1) / 4, quiet or violent stack: fc0 1024 -> 32; the first 32 outputs squared
//                 and plain (64 u8) -> fc1 -> 32; squared and plain again (128 u8) -> fc2 -> 1
//   5. value      v = psqt / 16 + positional / 16 in Stockfish's internal units; q = 2 E(v) - 1 in [-1, 1], where
//                 E is Stockfish's win-rate model (expected score)
//   6. move head  descriptor = the 128 stack activations + clamp(l0 . wa + ba) (64); per legal move
//                 x = clamp(descriptor + emb(piece, from) + emb(piece, to) + emb(captured, to) + emb(promotion)
//                 + emb(child is violent)), d = w2 . clamp(w1 x + b1) + b2 (one head per bucket x violent);
//                 the move's expected score is E(v + 600 d) and its prior is softmax(logit(E(v + 600 d)) / T)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "chess.cuh"
#include "features.cuh"
#include "net.h"

namespace ref {

using namespace gc;
using net::L1; using net::HALF; using net::ADIM; using net::DESC; using net::K2; using net::MAXF;

// Stockfish's win-rate model: expected score (win = 1, draw = 0.5) of a value v in internal units.
inline float expected_score(float v) {
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    return 0.5f * (1.0f + sig((v - net::IN_OFFSET) / net::IN_SCALING) - sig((-v - net::IN_OFFSET) / net::IN_SCALING));
}

struct Value {
    int v;                     // internal units (psqt / 16 + positional / 16)
    float q;                   // 2 E(v) - 1, the search's value for the side to move
    bool violent;
    int bucket;
    uint8_t cat[128];          // the stack's last-layer input (1.0 = 128): part of the move-head descriptor
    uint8_t l0[L1];            // transformed features (1.0 = 128)
};

inline Value evaluate(const net::Weights& w, const ThreatTable& tt, const Board& b) {
    Value o;
    o.violent = violent(b);
    o.bucket = bucket_of(b);
    int16_t acc[2][L1];
    int32_t ps[2][8];
    int32_t rows[MAXF];
    for (int p = 0; p < 2; ++p) {                             // p = 0: the side to move's view
        const int view = p == 0 ? b.stm : b.stm ^ 1;
        for (int j = 0; j < L1; ++j) acc[p][j] = w.bias[j];
        for (int j = 0; j < 8; ++j) ps[p][j] = 0;
        int ni8;
        const int n = view_rows(tt, b, view, rows, &ni8);
        for (int i = 0; i < n; ++i) {
            const int r = rows[i];
            if (r < net::ROWS_I8) for (int j = 0; j < L1; ++j) acc[p][j] = (int16_t)(acc[p][j] + w.ti8[(size_t)r * L1 + j]);
            else for (int j = 0; j < L1; ++j) acc[p][j] = (int16_t)(acc[p][j] + w.tpsq[(size_t)(r - net::ROWS_I8) * L1 + j]);
            for (int j = 0; j < 8; ++j) ps[p][j] += w.psqt[(size_t)r * 8 + j];
        }
        for (int j = 0; j < HALF; ++j) {                      // pairwise product of the two halves
            const int s0 = std::clamp<int>(acc[p][j], 0, 255), s1 = std::clamp<int>(acc[p][j + HALF], 0, 255);
            o.l0[HALF * p + j] = (uint8_t)((unsigned)(s0 * s1) / 512);
        }
    }
    const net::Stack& s = w.stacks[o.violent ? 1 : 0][o.bucket];
    int32_t f0[32], f1[32];
    for (int i = 0; i < 32; ++i) {
        int32_t x = s.b0[i];
        for (int j = 0; j < L1; ++j) x += (int32_t)s.w0[i][j] * o.l0[j];
        f0[i] = x;
    }
    for (int i = 0; i < 32; ++i) {                            // squared (scaled) and clipped activations
        o.cat[i] = (uint8_t)std::min<long long>(127, ((long long)f0[i] * f0[i]) >> (2 * 7 + 7));
        o.cat[32 + i] = (uint8_t)std::clamp(f0[i] >> 7, 0, 127);
    }
    for (int i = 0; i < 32; ++i) {
        int32_t x = s.b1[i];
        for (int j = 0; j < 64; ++j) x += (int32_t)s.w1[i][j] * o.cat[j];
        f1[i] = x;
    }
    for (int i = 0; i < 32; ++i) {
        o.cat[64 + i] = (uint8_t)std::min<long long>(127, ((long long)f1[i] * f1[i]) >> (2 * 6 + 7));
        o.cat[96 + i] = (uint8_t)std::clamp(f1[i] >> 6, 0, 127);
    }
    int32_t f2 = s.b2;
    for (int j = 0; j < 128; ++j) f2 += (int32_t)s.w2[j] * o.cat[j];
    const int32_t fwd = f2 + (f0[30] - f0[31]);               // Stockfish's skip connection from fc0
    const int32_t positional = (int32_t)(((int64_t)fwd * 600 * 16) / (128 * 64 * 2));
    const int32_t psqt = (ps[0][o.bucket] - ps[1][o.bucket]) / 2;
    o.v = psqt / 16 + positional / 16;
    o.q = 2.0f * expected_score((float)o.v) - 1.0f;
    return o;
}

// The move head's output d for every move: descriptor once, then one small MLP per move.
inline std::vector<float> move_scores(const net::Weights& w, const Value& o, const Board& b, const Move* moves, int n) {
    const net::MoveHead& h = w.head;
    float desc[DESC];
    for (int i = 0; i < 128; ++i) desc[i] = o.cat[i] / 128.0f;
    for (int k = 0; k < ADIM; ++k) {                          // projection of the transformed features
        int32_t x = 0;
        for (int j = 0; j < L1; ++j) x += (int32_t)o.l0[j] * h.wa[j][k];
        desc[128 + k] = std::clamp(x / (128.0f * 64.0f) + h.ba[k], 0.0f, 1.0f);
    }
    const int head = o.bucket + 8 * (int)o.violent;
    std::vector<float> d(n);
    for (int m = 0; m < n; ++m) {
        const MoveFeat f = move_feat(b, moves[m]);
        float z[K2];
        for (int k = 0; k < K2; ++k) z[k] = h.b1[head][k];
        for (int i = 0; i < DESC; ++i) {
            float x = desc[i] + h.e_from[f.piece * 64 + f.frm][i] + h.e_to[f.piece * 64 + f.to][i] +
                      h.e_promo[f.promo][i] + h.e_cvio[f.cvio][i];
            if (f.cap) x += h.e_cap[f.cap * 64 + f.to][i];
            x = std::clamp(x, 0.0f, 1.0f);
            for (int k = 0; k < K2; ++k) z[k] += x * (h.w1[head][i][k] / 64.0f);
        }
        float y = h.b2[head];
        for (int k = 0; k < K2; ++k) y += std::clamp(z[k], 0.0f, 1.0f) * h.w2[head][k];
        d[m] = y * 600.0f;                                    // in internal units, added to v
    }
    return d;
}

// Priors over the legal moves: softmax(logit(E(v + d)) / temp).
inline std::vector<float> priors(const Value& o, const std::vector<float>& d, float temp) {
    std::vector<float> l(d.size()), p(d.size());
    float top = -1e30f;
    for (size_t m = 0; m < d.size(); ++m) {
        const float s = std::clamp(expected_score(o.v + d[m]), 1e-6f, 1 - 1e-6f);
        l[m] = std::log(s / (1 - s)) / temp;
        top = std::max(top, l[m]);
    }
    double z = 0;
    for (float x : l) z += std::exp(x - top);
    for (size_t m = 0; m < d.size(); ++m) p[m] = (float)(std::exp(l[m] - top) / z);
    return p;
}

}  // namespace ref
