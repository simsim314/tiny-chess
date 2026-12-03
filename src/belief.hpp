// Beliefs about minimax values (docs/search.md section 7). Every value is a logit of the mover's win
// probability (expected score), so the parent's view of a child is the negation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hybrid {

// Proven results live far outside the network's range: a win is MATE minus MATE_STEP per ply, so shorter
// wins (and longer losses) are preferred.
constexpr float MATE = 30.f;
constexpr float MATE_BOUND = 20.f;  // |mu| above this is a proven win or loss
constexpr float MATE_STEP = 0.01f;
constexpr float NET_CLAMP = 1e-4f;  // network probabilities are clamped to [NET_CLAMP, 1 - NET_CLAMP]
constexpr float CP_PER_LOGIT = 1.f / 0.0024f;  // dataset p_win = sigmoid(0.0024 * Stockfish 14.1 cp)

inline float logit(float p) {
    p = std::min(std::max(p, NET_CLAMP), 1.f - NET_CLAMP);
    return std::log(p / (1.f - p));
}
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
// Normal CDF, logistic approximation (max error 1.4e-4): allocation does not need more.
inline float Phi(float z) { return 1.f / (1.f + std::exp(-z * (1.5976f + 0.070566f * z * z))); }
inline bool is_win(float mu) { return mu > MATE_BOUND; }
inline bool is_loss(float mu) { return mu < -MATE_BOUND; }

// A value one ply further up: negated, and a proven win or loss one ply longer.
inline float negate_value(float mu) {
    if (mu > MATE_BOUND) return -(mu - MATE_STEP);
    if (mu < -MATE_BOUND) return -(mu + MATE_STEP);
    return -mu;
}

// Plies to mate from a proven value (positive: we mate).
inline int mate_plies(float mu) { return static_cast<int>(std::lround((MATE - std::fabs(mu)) / MATE_STEP)); }

// The tunable constants of the search; UCI exposes them as options.
struct Params {
    // Beliefs.
    float sigma_q = 0.6f;        // spread of a prior q around the searched value; learned online
    float sigma_v_ratio = 0.6f;  // sigma of a probed edge = ratio * sigma_q
    float kappa = 0.25f;         // leaf sigma grows with the node's complexity |v - max q|
    float probe_weight = 0.7f;   // a probed edge's mu = w * (-logit V(child)) + (1 - w) * q
    float rho = 1.0f;            // sigma_n^2 = rho * sum pi sigma^2 + volatility^2
    float sigma_decay = 0.f;     // if > 0: a searched node's sigma times 1 / sqrt(1 + effort / sigma_decay)
    float tail_sigma = 1.5f;     // the tail edge's sigma multiplier
    float sigma_learn = 0.002f;  // EMA rate of the online sigma_q estimate
    float sigma_refresh = 0.2f;  // every node is recomputed when sigma_q drifted this much (touched ones always are)
    // Redistribution.
    float t_max = 0.3f;          // |trend| cap in the projected value mu'
    float trend_ema = 0.5f, volatility_ema = 0.5f;
    float trend_growth = 0.1f;   // trend and volatility are learned once a node's effort grew this much
    float epoch_growth = 0.25f;  // a redistribution when effort grew 25% ...
    int epoch_batches = 4;       // ... or after this many batches
    // Allocation.
    float pi_cut = 1e-4f;        // pi below this gets no effort until the next redistribution
    float probe_cost = 1.f, expand_cost = 3.f;
    // Root decision (section 8a).
    float pi_viable = 0.02f, margin = 0.05f, beta = 0.5f, share_min = 0.02f;
    float pi_stop = 0.98f, pi_unstable = 0.6f;
    // The move played: 0 = highest mu; 1 = highest mu - final_z * sigma (a lower bound); 2 = the most effort
    // among moves whose win probability is within final_margin of the best mu's.
    int final_rule = 0;
    float final_z = 1.f, final_margin = 0.03f;
    // Storage (section 5b).
    int k_store = 16;            // edges stored per node besides forcing moves ...
    int max_stored = 32;         // ... and at most this many before the tail
    int beam = 0;                // expanded children per node; 0 = no cap
    size_t storage_bytes = size_t{256} << 20;
    float high_water = 0.85f, low_water = 0.70f;
    // Batches.
    int batch = 4096;
    int threads = 4;             // CPU threads: staging, the selection sweep, digesting results, backup levels
};

// Probability that each item is the best under independent normal beliefs, with the leader b as reference:
// z_e = (m_e - m_b) / sqrt(s_e^2 + s_b^2), pi_e = Phi(z_e) / sum Phi(z). Returns b.
inline int prob_of_best(const float* m, const float* s, int n, float* pi) {
    int b = 0;
    for (int e = 1; e < n; ++e)
        if (m[e] > m[b]) b = e;
    float total = 0;
    for (int e = 0; e < n; ++e) {
        const float var = s[e] * s[e] + s[b] * s[b];
        float p;
        if (e == b) p = 0.5f;
        else if (var <= 1e-12f) p = m[e] >= m[b] ? 0.5f : 0.f;
        else p = Phi((m[e] - m[b]) / std::sqrt(var));
        pi[e] = p;
        total += p;
    }
    for (int e = 0; e < n; ++e) pi[e] /= total;
    return b;
}

}  // namespace hybrid
