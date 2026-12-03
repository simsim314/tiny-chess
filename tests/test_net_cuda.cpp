// The CUDA network equals the C++ reference (and so PyTorch) on the fixture, `evaluate` gives the same V as
// `expand`, and both actions are timed on full batches.
// Usage: test_net_cuda [checkpoint] [fixture] [batch boards]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../src/net_cuda.hpp"
#include "fixture.hpp"

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) {
    const fixture::Fixture f = fixture::load(argc > 2 ? argv[2] : fixture::PATH);
    const hybrid::NetWeights weights = hybrid::NetWeights::load(argc > 1 ? argv[1] : fixture::CHECKPOINT);
    const int batch = argc > 3 ? std::atoi(argv[3]) : 8192;
    const int repeats = (batch + static_cast<int>(f.boards) - 1) / static_cast<int>(f.boards);
    const int max_boards = repeats * static_cast<int>(f.boards);
    const int max_moves = repeats * static_cast<int>(f.moves);
    hybrid::CudaNet net(weights, max_boards, max_moves);

    // Correctness on the fixture.
    hybrid::NetOutput cpu;
    hybrid::expand_cpu(weights, f.parents.data(), static_cast<int>(f.boards), f.diffs.data(),
                       static_cast<int>(f.moves), cpu);
    std::vector<float> v(f.boards), q(f.moves), v_only(f.boards);
    std::vector<int32_t> chosen(size_t{f.boards} * 3);
    net.expand(f.parents.data(), static_cast<int>(f.boards), f.diffs.data(), static_cast<int>(f.moves), v.data(),
               q.data(), chosen.data());
    net.evaluate(f.parents.data(), static_cast<int>(f.boards), v_only.data());
    int expert_mismatches = 0;
    float v_error = 0, q_error = 0, v_fixture = 0, q_fixture = 0, evaluate_error = 0;
    std::vector<bool> same(f.boards, true);
    for (uint32_t b = 0; b < f.boards; ++b) {
        for (int k = 0; k < 3; ++k) same[b] = same[b] && chosen[b * 3 + k] == cpu.chosen[b][k];
        expert_mismatches += !same[b];
        evaluate_error = std::max(evaluate_error, std::fabs(v_only[b] - v[b]));
        if (!same[b]) continue;
        v_error = std::max(v_error, std::fabs(v[b] - cpu.v[b]));
        v_fixture = std::max(v_fixture, std::fabs(v[b] - f.v[b]));
    }
    for (uint32_t m = 0; m < f.moves; ++m) {
        if (!same[f.groups[m]]) continue;
        q_error = std::max(q_error, std::fabs(q[m] - cpu.q[m]));
        q_fixture = std::max(q_fixture, std::fabs(q[m] - f.q[m]));
    }
    const bool ok = v_error < 1e-4f && q_error < 1e-4f && evaluate_error < 1e-6f &&
                    expert_mismatches <= static_cast<int>(f.boards) / 200;
    std::printf("CUDA vs CPU: max |dV| %.2e, max |dQ| %.2e (vs PyTorch %.2e, %.2e), evaluate vs expand V %.2e, "
                "expert choice differs on %d boards: %s\n",
                v_error, q_error, v_fixture, q_fixture, evaluate_error, expert_mismatches, ok ? "ok" : "FAIL");

    // Throughput: the fixture tiled to a full batch.
    std::vector<uint8_t> parents;
    std::vector<hybrid::MoveDiff> diffs;
    for (int r = 0; r < repeats; ++r) {
        parents.insert(parents.end(), f.parents.begin(), f.parents.end());
        for (hybrid::MoveDiff d : f.diffs) {
            d.parent += r * static_cast<int32_t>(f.boards);
            diffs.push_back(d);
        }
    }
    std::vector<float> bv(max_boards), bq(max_moves);
    for (int warm = 0; warm < 2; ++warm) {
        net.evaluate(parents.data(), max_boards, bv.data());
        net.expand(parents.data(), max_boards, diffs.data(), max_moves, bv.data(), bq.data());
    }
    const int rounds = 20;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i) net.evaluate(parents.data(), max_boards, bv.data());
    const double evaluate_seconds = seconds_since(start) / rounds;
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i) net.expand(parents.data(), max_boards, diffs.data(), max_moves, bv.data(), bq.data());
    const double expand_seconds = seconds_since(start) / rounds;
    std::printf("batch %d boards (%d moves): evaluate %.2f ms = %.0f boards/s; expand %.2f ms = %.0f boards/s, "
                "%.0f moves/s\n",
                max_boards, max_moves, evaluate_seconds * 1e3, max_boards / evaluate_seconds, expand_seconds * 1e3,
                max_boards / expand_seconds, max_moves / expand_seconds);
    return ok ? 0 : 1;
}
