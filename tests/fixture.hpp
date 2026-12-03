// The PyTorch reference written by tests/make_net_fixture.py, and the move diffs the network reads.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../src/net.hpp"

namespace fixture {

inline const char* CHECKPOINT = "weights/tiny-chess-1305.pt";
inline const char* PATH = "tests/fixtures/net_reference.bin";

struct Fixture {
    uint32_t boards = 0, moves = 0;
    std::vector<uint8_t> parents, children;
    std::vector<int32_t> groups, chosen;
    std::vector<float> v, q;
    std::vector<hybrid::MoveDiff> diffs;
    int widest = 0;  // most squares changed by one move
};

template <typename T>
void read(std::ifstream& in, std::vector<T>& out, size_t count) {
    out.resize(count);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)));
}

inline Fixture load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4];
    uint32_t version = 0;
    Fixture f;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&f.boards), 4);
    in.read(reinterpret_cast<char*>(&f.moves), 4);
    if (!in || std::memcmp(magic, "HSNF", 4) != 0 || version != 1) {
        std::fprintf(stderr, "bad fixture %s (run tests/make_net_fixture.py)\n", path.c_str());
        std::exit(2);
    }
    read(in, f.parents, size_t{f.boards} * 65);
    read(in, f.children, size_t{f.moves} * 65);
    read(in, f.groups, f.moves);
    read(in, f.v, f.boards);
    read(in, f.q, f.moves);
    read(in, f.chosen, size_t{f.boards} * 3);
    if (!in) {
        std::fprintf(stderr, "truncated fixture %s\n", path.c_str());
        std::exit(2);
    }
    f.diffs.resize(f.moves);
    for (uint32_t m = 0; m < f.moves; ++m) {
        const int32_t parent = f.groups[m];
        if (!hybrid::move_diff(&f.parents[size_t(parent) * 65], &f.children[size_t(m) * 65], parent, f.diffs[m])) {
            std::fprintf(stderr, "move %u changes more than %d squares\n", m, hybrid::arch::MAX_CHANGES);
            std::exit(1);
        }
        if (f.diffs[m].count > f.widest) f.widest = f.diffs[m].count;
    }
    return f;
}

}  // namespace fixture
