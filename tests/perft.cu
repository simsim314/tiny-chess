// Perft: counts the leaves of the legal-move tree to a fixed depth and compares with the published numbers (the
// standard test positions from the Chess Programming Wiki). The same chess code runs on the CPU and on the GPU (one
// thread per position two plies down); every node also checks that the incrementally updated Zobrist key equals a
// key computed from scratch.
//   perft
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "../engine/chess.cuh"
#include "../engine/fen.h"

using namespace gc;

struct Count { unsigned long long nodes, bad_keys; };

__host__ __device__ void perft(const Board& b, int depth, Count& c) {
    Move moves[MAX_MOVES];
    const int n = gen_legal(b, moves);
    if (depth == 1) { c.nodes += n; return; }
    for (int i = 0; i < n; ++i) {
        Board child = b;
        make_move(child, moves[i]);
        if (child.key != compute_key(child)) c.bad_keys++;
        perft(child, depth - 1, c);
    }
}

__global__ void perft_kernel(const Board* boards, int n, int depth, Count* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Count c{0, 0};
    if (depth == 0) c.nodes = 1;
    else perft(boards[i], depth, c);
    out[i] = c;
}

// GPU perft: the positions two plies down on the host, one GPU thread each for the remaining depth.
Count perft_gpu(const Board& root, int depth) {
    std::vector<Board> boards;
    Move m1[MAX_MOVES], m2[MAX_MOVES];
    const int n1 = gen_legal(root, m1);
    for (int i = 0; i < n1; ++i) {
        Board a = root;
        make_move(a, m1[i]);
        const int n2 = gen_legal(a, m2);
        for (int j = 0; j < n2; ++j) { Board c = a; make_move(c, m2[j]); boards.push_back(c); }
    }
    cudaDeviceSetLimit(cudaLimitStackSize, 32 * 1024);         // recursion with move lists on the thread's stack
    Board* d_boards; Count* d_out;
    cudaMalloc(&d_boards, boards.size() * sizeof(Board));
    cudaMalloc(&d_out, boards.size() * sizeof(Count));
    cudaMemcpy(d_boards, boards.data(), boards.size() * sizeof(Board), cudaMemcpyHostToDevice);
    perft_kernel<<<(int)(boards.size() + 127) / 128, 128>>>(d_boards, (int)boards.size(), depth - 2, d_out);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(cudaGetLastError())); exit(1); }
    std::vector<Count> out(boards.size());
    cudaMemcpy(out.data(), d_out, out.size() * sizeof(Count), cudaMemcpyDeviceToHost);
    cudaFree(d_boards); cudaFree(d_out);
    Count total{0, 0};
    for (auto& c : out) { total.nodes += c.nodes; total.bad_keys += c.bad_keys; }
    return total;
}

int main() {
    struct Case { const char* fen; int depth; unsigned long long nodes; };
    const Case cases[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ull},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ull},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ull},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ull},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ull},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594ull},
    };
    bool ok = true;
    for (const Case& t : cases) {
        const Board b = parse_fen(t.fen);
        Count cpu{0, 0};
        perft(b, t.depth, cpu);
        const auto t0 = std::chrono::steady_clock::now();
        const Count gpu = perft_gpu(b, t.depth);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool pass = cpu.nodes == t.nodes && gpu.nodes == t.nodes && !cpu.bad_keys && !gpu.bad_keys;
        ok &= pass;
        printf("%-4s depth %d: expected %llu, cpu %llu, gpu %llu (%.2f s), bad keys %llu  %s\n", pass ? "ok" : "BAD",
               t.depth, t.nodes, cpu.nodes, gpu.nodes, s, cpu.bad_keys + gpu.bad_keys, t.fen);
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
