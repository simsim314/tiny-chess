// Lazy PUCT search that lives entirely on the GPU (search.cu and search/*.cuh). The host only starts waves and
// watches the clock; the tree, the positions and the network evaluation all stay in GPU memory.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "chess.cuh"

namespace net { struct Weights; }

namespace gs {

struct Params {
    // PUCT as lc0: cpuct(N) = cpuct + cpuct_factor * ln(1 + N / cpuct_base); relative first-play urgency fpu
    float cpuct = 2.3f, cpuct_base = 38739.f, cpuct_factor = 5.88f, fpu = 0.9f;
    float policy_temp = 0.84f;    // prior = softmax(logit(expected score of the move) / policy_temp)
    int expand_visits = 4;        // lazy: a node is expanded by the visit that finds it with >= this many visits;
                                  // until then its visits reuse its value (no move generation, no move head)
    int wave_max = 16384;         // descents per wave at most
    int wave_div = 16;            // descents per wave <= root visits / wave_div (and >= wave_min)
    int wave_min = 32;
};

struct Limits { long nodes = 0; double seconds = 0; };

struct RootMove { gc::Move move; int visits; float q, p; };

struct Result {
    gc::Move best = 0;
    long visits = 0, evals = 0, expansions = 0, lost = 0, terminals = 0, waves = 0;
    long incremental = 0, full = 0, big = 0;   // accumulators from the parent's slot / rebuilt; block-kernel leaves
    long check_bad = -1, check_total = 0;   // check build (-DSFGPU_CHECK): incremental accumulators that differ
                                            // from a full rebuild, of all incremental ones
    double seconds = 0;
    float q = 0;                  // root value for the side to move, in [-1, 1]
    std::vector<gc::Move> pv;
    std::vector<RootMove> root;
};

class Search {
public:
    // gpu_mb: GPU memory to use in MB (0: ~4.3 GB, the defaults); most of it is tree and accumulator slots.
    explicit Search(const net::Weights& w, int gpu_mb = 0, int device = 0);
    ~Search();
    Params params;
    // history: Zobrist keys of the game positions before the root (oldest first), for repetitions
    Result run(const gc::Board& root, const std::vector<uint64_t>& history, const Limits& lim,
               void (*info)(const Result&, void*) = nullptr, void* ctx = nullptr);
    void stop() { stop_ = true; }
    // Test hook: evaluate each board as an expansion with the search's own kernels: q and every legal move's prior.
    struct EvalOut { float q; std::vector<gc::Move> moves; std::vector<float> p; };
    std::vector<EvalOut> debug_eval(const std::vector<gc::Board>& boards);
    std::string gpu_name() const;
private:
    struct Impl;
    Impl* impl_;
    volatile bool stop_ = false;
};

}  // namespace gs
