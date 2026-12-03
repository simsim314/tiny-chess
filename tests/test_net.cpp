// The C++ reference network reproduces the PyTorch model: V, Q and the gate's experts on the fixture written by
// tests/make_net_fixture.py (512 dataset boards and all their moves).
// Usage: test_net [checkpoint] [fixture]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "fixture.hpp"

int main(int argc, char** argv) {
    const fixture::Fixture f = fixture::load(argc > 2 ? argv[2] : fixture::PATH);
    const hybrid::NetWeights weights = hybrid::NetWeights::load(argc > 1 ? argv[1] : fixture::CHECKPOINT);

    hybrid::NetOutput out;
    const auto start = std::chrono::steady_clock::now();
    hybrid::expand_cpu(weights, f.parents.data(), static_cast<int>(f.boards), f.diffs.data(),
                       static_cast<int>(f.moves), out);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    int expert_mismatches = 0;
    float v_error = 0, q_error = 0;
    std::vector<bool> same(f.boards, true);
    for (uint32_t b = 0; b < f.boards; ++b) {
        for (int k = 0; k < 3; ++k) same[b] = same[b] && out.chosen[b][k] == f.chosen[b * 3 + k];
        expert_mismatches += !same[b];
        if (same[b]) v_error = std::max(v_error, std::fabs(out.v[b] - f.v[b]));
    }
    for (uint32_t m = 0; m < f.moves; ++m) {
        if (same[f.groups[m]]) q_error = std::max(q_error, std::fabs(out.q[m] - f.q[m]));
    }
    // Float32 sums in another order differ by ~1e-6; a near-tie in the gate could pick another expert, which
    // is reported separately (those boards are left out of the error).
    const bool ok = v_error < 1e-4f && q_error < 1e-4f && expert_mismatches <= static_cast<int>(f.boards) / 200;
    std::printf("CPU vs PyTorch: %u boards, %u moves (up to %d changed squares): max |dV| %.2e, max |dQ| %.2e, "
                "expert choice differs on %d boards; %.1f ms: %s\n",
                f.boards, f.moves, f.widest, v_error, q_error, expert_mismatches, seconds * 1e3, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
