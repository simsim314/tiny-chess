// The search's data in GPU memory: the tree (nodes and edges), one wave's work lists (tasks and leaves), the
// accumulator slots and the weights. Everything the kernels share is here; search.cu includes the kernel files in
// the order tree -> select -> eval_block -> eval_phases.
//
// A node goes through these states (lazy PUCT):
//   S_NEW        created by the select, waiting for its value (a "value leaf")
//   S_VALUED     has the network's value; its first expand_visits visits just reuse that value ("free revisits")
//   S_EXPANDING  claimed for expansion by exactly one descent of the current wave
//   S_EXPANDED   has edges (legal moves sorted by prior, children created lazily on first visit)
//   S_TERMINAL   mate, stalemate or draw: its value is exact
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "../features.cuh"
#include "../net.h"
#include "../search.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace gs {
namespace {

using namespace gc;
using net::L1; using net::HALF; using net::NB; using net::DESC; using net::ADIM; using net::K2; using net::NHEAD;

constexpr int NT = 256;               // threads per block of the block-per-leaf eval (eval_block.cuh)
constexpr int MAXD = 96;              // longest path from the root
constexpr int MAXI8 = 400, MAXPSQ = 32;   // eval_block: int8 / int16 rows per view at most
constexpr float IN_OFFSET = net::IN_OFFSET, IN_SCALING = net::IN_SCALING;

enum { S_NEW = 0, S_VALUED = 1, S_EXPANDING = 2, S_EXPANDED = 3, S_TERMINAL = 4 };
enum { L_NONE = 0, L_BACKUP = 1, L_NEW = 2, L_EXPAND = 3 };   // leaf types: what the eval does with it

// 32 bytes; the select loads the first 16 (n, pad, w, v) as one int4. n: visits; w: sum of the backed-up values for
// the node's own side to move (so -w / n is the move's value for the parent); v: the network's value of the node.
struct Node { int n, pad; float w, v; int edge0, nedges, state, slot; };   // slot: accumulator slot or -1

// A task: an expanded node reached by a wave with `count` descents to share among its edges (select.cuh).
//   parent      task index one level up (-1: the root); edge0 .. w: the node's, copied when the task was made
//   board       the node's position (made from the parent task's board and `move`)
//   bloom       key_bits() of the positions since the last irreversible move (game history included): most new
//               nodes then need no walk up the chain to rule out a repetition
// Tasks of level l are at l * lvl_stride + i.
struct Task { int node, count, parent, depth, edge0, nedges, n; float w; int move, pad; uint64_t bloom; Board board; };

// A leaf: a descent (or `copies` descents) that ended below a task: a new node (L_NEW), a valued node's free
// revisits or a terminal (L_BACKUP), or an expansion (L_EXPAND). board: the parent task's board after `move`.
struct Leaf { int type, node, parent, copies; float value; int move, pad[2]; Board board; };

// Per leaf, between the eval phases (eval_phases.cuh).
struct LeafX {
    int kind, slot_in, pnode, ns, ei;
    int n8[2], nd8[2], nd16[2];
    int np, diff_ok, stm, bucket, vio, nlegal, psq;
    float v, q;
};

// The weights in GPU memory (in __constant__ W), some repacked for the kernels' access patterns.
struct DevW {
    const int8_t* ti8; const int16_t* tpsq; const int16_t* bias; const int32_t* psqt;
    const int8_t* w0; const int32_t* b0; const int8_t* w1; const int32_t* b1; const int8_t* w2; const int32_t* b2;
    const int8_t* waT; const float* ba;
    const int* w0t;                   // [2 NB][L1 / 4][32]: fc0 weights, 4 inputs packed per word, outputs fastest
    const int* wat;                   // [L1 / 4][ADIM]: the move head's projection, same packing
    const float *ef, *et, *ec, *ep, *ev;   // move embeddings: from, to, captured, promotion, child violent
    const float *hw1, *hb1, *hw2, *hb2;
    const ThreatTable* tt;
};

struct Tree {
    Node* nodes;
    uint16_t* e_move; float* e_p; int* e_child;    // edges: move, prior, child node (-1 until first visited)
    int* counters;                    // [0] nodes, [1] edges, [2] lost descents, [3] evals, [4] expansions,
                                      // [5] terminals, [8] deepest level, [9] slots handed out,
                                      // [10] incremental / [11] full accumulators, [12, 13] check build,
                                      // [14] leaves for the block kernel
    int node_cap, edge_cap, task_cap, leaf_cap;
    Task* tasks;                      // the wave's tasks
    int* wc;                          // the wave's counters: [0] tasks, [1] leaves, [2] expansions, [3] head chunks,
                                      // [4] block-kernel leaves, [8 + stack] leaves per layer stack,
                                      // [32 + level] tasks of the level taken so far
    int* lvl_cnt;                     // [MAXD] tasks per level
    int lvl_stride;
    Leaf* leaves;
    // accumulator slots: a ring that expanded nodes write their accumulators to, so that their children can be
    // evaluated incrementally (parent's accumulator + the few rows that changed)
    int16_t* slot_acc;                // [slot][2 views][L1] (view 0 = white)
    int32_t* slot_psqt;               // [slot][2][8]
    int* slot_owner;                  // node owning the slot, -1 while being written
    int* slot_rows;                   // [slot][2][SLOT_ROWS] the node's rows (int8 list, then int16 list at +WR8)
    int* slot_nrows;                  // [slot][2] n8 | n16 << 16 (-1: rows not kept)
    int slot_cap;
    // eval phase buffers, per leaf
    LeafX* lx;
    int* g_rows;                      // [leaf][2][SLOT_ROWS]
    int* g_diff;                      // [leaf][2][DIFF_ROWS]
    int8_t* g_l0;                     // [leaf][L1]
    Move* g_moves;                    // [leaf][MAX_MOVES] legal moves sorted by code (expansions)
    MoveFeat* g_feat;                 // [leaf][MAX_MOVES]
    float* g_desc;                    // [leaf][DESC]
    float* g_logit;                   // [leaf][MAX_MOVES]
    int* exp_list;                    // [leaf] expansions (count wc[2])
    int* chunks;                      // [leaf * 32] move-head chunks (count wc[3])
    int* big_list;                    // [leaf] leaves for the block kernel (count wc[4])
    int* sb_list;                     // [2 NB][leaf] leaves by layer stack (counts wc[8 + stack])
    const uint64_t* hist; int nhist;  // game history keys before the root (oldest first)
    Params p;
};

__constant__ DevW W;

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
// Stockfish's win-rate model (as ref::expected_score)
__device__ __forceinline__ float escore(float v) {
    return 0.5f * (1.0f + sigm((v - IN_OFFSET) / IN_SCALING) - sigm((-v - IN_OFFSET) / IN_SCALING));
}

// ---- draws ------------------------------------------------------------------------------------------------------

// Two bits of a 64-bit "bloom filter" per position key.
__device__ __forceinline__ uint64_t key_bits(uint64_t k) { return (1ull << (k & 63)) | (1ull << ((k >> 6) & 63)); }

// Draw by the 50-move rule, insufficient material, or repetition (even distances along the task chain, then the
// game history) for a new node with board b whose parent is task `t`. A single repetition counts as a draw.
__device__ bool is_draw(const Tree& T, const Board& b, int t) {
    if (b.rule50 >= 100 || insufficient_material(b)) return true;
    if (b.rule50 < 4 || (t >= 0 && !(T.tasks[t].bloom & key_bits(b.key)))) return false;
    int dist = 1, hi = T.nhist;
    while (dist <= b.rule50) {
        uint64_t k;
        if (t >= 0) { k = T.tasks[t].board.key; t = T.tasks[t].parent; }
        else if (hi > 0) k = T.hist[--hi];
        else break;
        if ((dist & 1) == 0 && k == b.key) return true;
        ++dist;
    }
    return false;
}

}  // namespace
}  // namespace gs
