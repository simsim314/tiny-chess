// The evaluation, fast version: the wave's value and expansion leaves go through one small kernel per phase, with
// the intermediates in global memory (Tree::lx and the g_* buffers). A small kernel needs few registers and little
// shared memory, so many warps fit on each SM and hide each other's memory latency.
//   prep_kernel   warp per leaf: board, draw test, piece list, rows of both views (threat pairs spread over the
//                 lanes), violent flag, any legal move (mate / stalemate finish here); expansions get a slot and
//                 keep their rows there for their children
//   moves_kernel  warp per expansion: legal moves sorted by code, move-head work split into chunks of HC moves
//   feat_kernel   thread per move: move features (including the child-is-violent bit)
//   diff_kernel   warp per leaf: rows that differ from the parent's slot (a hash set of the parent's rows)
//   acc_kernel    block per leaf: accumulators = parent's slot +- the differing rows (or bias + every row), psqt,
//                 the pairwise transform -> l0 (u8); expansions store their accumulators in their slot
//   stack_kernel  warp per up to SG leaves of the same layer stack: fc0, fc1, fc2 -> value; value leaves are done;
//                 expansions: the move-head descriptor
//   head_kernel   warp per chunk of HC moves: the move head -> logits
//   final_kernel  warp per expansion: priors (softmax), edges sorted by prior; the node and its slot published
// eval_kernel (eval_block.cuh) takes the leaves whose row lists overflow these buffers (type | 0x100).
// moves_kernel and feat_kernel run on a side stream, next to diff / acc / stack.
#pragma once
#include <algorithm>
#include "eval_block.cuh"

namespace gs {
namespace {

constexpr int WR8 = 128, WR16 = 32, WD8 = 160, WD16 = 64;      // rows per view: int8 / int16 lists and their diffs
constexpr int SLOT_ROWS = WR8 + WR16;                          // rows kept per view in a slot (and in g_rows)
constexpr int DIFF_ROWS = WD8 + WD16;
constexpr int PW = 8, SW = 8, FW = 8;                          // warps per block: prep, stack, final
constexpr int HC = 8;                                          // moves per head chunk

// Warp-aggregated append with the count in a register (the same in every lane); n > cap once it overflowed.
__device__ __forceinline__ void wappend(bool want, int value, int* list, int& n, int cap) {
    const unsigned m = __ballot_sync(0xffffffffu, want);
    if (want) {
        const int pos = n + __popc(m & ((1u << (threadIdx.x & 31)) - 1));
        if (pos < cap) list[pos] = value;
    }
    n += __popc(m);
}

// 8 sums over the warp, reduce-scattered: afterwards lane holds the total of entry rs_index(lane).
__device__ __forceinline__ int rs_index(int lane) { return ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1); }
__device__ __forceinline__ int rs_lane(int i) { return (((i >> 2) & 1) << 4) | (((i >> 1) & 1) << 3) | ((i & 1) << 2); }
__device__ __forceinline__ int reduce_scatter8(const int* x) {
    const int lane = threadIdx.x & 31;
    int r4[4], r2[2];
    const bool u16 = lane & 16, u8 = lane & 8, u4 = lane & 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int send = u16 ? x[i] : x[i + 4], keep = u16 ? x[i + 4] : x[i];
        r4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int send = u8 ? r4[i] : r4[i + 2], keep = u8 ? r4[i + 2] : r4[i];
        r2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    int r = (u4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, u4 ? r2[0] : r2[1], 4);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    return r;
}

struct PrepS {
    Board b;
    int plist[32];
    int pstart[32];                   // threat pairs: first pair of each piece
    u64 ptg[32];                      // the piece's targets
    u64 peatt[32][2];                 // the piece's empty-board attacks from its oriented square, per view
};

__global__ void __launch_bounds__(32 * PW, 4) prep_kernel(Tree T) {
    __shared__ PrepS S[PW];
    __shared__ ThreatTable tt;
    for (int i = threadIdx.x; i < (int)(sizeof(ThreatTable) / 4); i += blockDim.x) ((int*)&tt)[i] = ((const int*)W.tt)[i];
    __syncthreads();
    const int wl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int li = blockIdx.x * PW + wl;
    if (li >= T.wc[1]) return;
    Leaf& L = T.leaves[li];
    LeafX& X = T.lx[li];
    const int type = L.type;
    if (type != L_NEW && type != L_EXPAND) { if (lane == 0) X.kind = 0; return; }
    PrepS& s = S[wl];
    static_assert(sizeof(Board) == 80, "board copy");
    // the leaf's board, the parent's slot (for the diff) and the draw test: one straight-line chain on lane 0
    bool draw = false;
    int slot_in = -1, pnode = -1;
    const int par = L.parent;
    if (par < 0) {
        if (lane < 20) ((int*)&s.b)[lane] = ((const int*)&L.board)[lane];
    } else if (lane == 0) {
        const Task& pt = T.tasks[par];
        pnode = pt.node;
        const uint64_t bloom = pt.bloom;
        Board b = pt.board;
        const int ps = T.nodes[pnode].slot;
        make_move(b, (Move)L.move);
        if (ps >= 0 && *(volatile int*)&T.slot_owner[ps] == pnode) slot_in = ps;
        s.b = b;
        if (type == L_EXPAND) L.board = b;                     // for feat_kernel
        else if (b.rule50 >= 100 || insufficient_material(b)) draw = true;
        else if (b.rule50 >= 4 && (bloom & key_bits(b.key))) draw = is_draw(T, b, par);
    }
    if (__shfl_sync(0xffffffffu, draw, 0)) {                   // 50 moves, insufficient material, repetition
        if (lane == 0) {
            Node& nd = T.nodes[L.node];
            nd.v = 0.f; L.value = 0.f; L.type = L_BACKUP;
            X.kind = 0;
            __threadfence();
            atomicExch(&nd.state, S_TERMINAL);
            atomicAdd(&T.counters[5], 1);
        }
        return;
    }
    slot_in = __shfl_sync(0xffffffffu, slot_in, 0);
    pnode = __shfl_sync(0xffffffffu, pnode, 0);
    __syncwarp();
    const Board& b = s.b;
    const u64 o = occ(b);
    for (int sq = lane; sq < 64; sq += 32)
        if (o & bit(sq)) {
            const int c = (b.color[BLACK] & bit(sq)) ? BLACK : WHITE;
            s.plist[popcnt(o & (bit(sq) - 1))] = sq | (c << 6) | (type_on(b, sq) << 7);
        }
    const int np = popcnt(o);
    __syncwarp();
    // this lane's piece and its attacks
    const bool have = lane < np;
    int sq = 0, c = 0, t = KING;
    u64 att = 0;
    if (have) {
        const int e = s.plist[lane];
        sq = e & 63; c = (e >> 6) & 1; t = e >> 7;
        att = attacks_of(t, c, sq, o);
    }
    // ---- rows of both views: threats, pawn pairs (int8 lists), HalfKAv2_hm (int16 lists, one per piece)
    int ksq[2], hv[2], kb[2], orient[2];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        ksq[v] = king_sq(b, v);
        hv[v] = ((ksq[v] & 7) < 4 ? 7 : 0) ^ (v == BLACK ? 56 : 0);
        const int oks = ksq[v] ^ hv[v];
        kb[v] = (7 - (oks >> 3)) * 4 + (7 - (oks & 7));
        orient[v] = orient_threat(v, ksq[v]);
    }
    int* R0 = T.g_rows + (size_t)li * 2 * SLOT_ROWS;
    int* R1 = R0 + SLOT_ROWS;
    const u64 noK = o & ~b.type[KING], pawns = b.type[PAWN];
    int n8_0 = 0, n8_1 = 0;
    {
        // threats: the (piece, target) pairs spread evenly over the lanes (rounds: pairs / 32, not the most
        // targets of one piece); threat_index() with the attacker's per-view constants
        {
            const u64 tg = have && t != KING ? (t == PAWN ? att & noK & ~pawns : att & noK) : 0;
            const int cnt = popcnt(tg);
            int incl = cnt;
#pragma unroll
            for (int o2 = 1; o2 < 32; o2 <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o2); if (lane >= o2) incl += y; }
            const int total = __shfl_sync(0xffffffffu, incl, 31);
            s.pstart[lane] = incl - cnt;
            s.ptg[lane] = tg;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int fo = sq ^ orient[v];
                s.peatt[lane][v] = t == PAWN ? pawn_att(fo, c ^ v) : pseudo_att(t, fo);
            }
            __syncwarp();
            for (int p0 = 0; p0 < total; p0 += 32) {
                const int p = p0 + lane;
                int i0 = -1, i1 = -1;
                if (p < total) {
                    int j = 0;                                 // the last piece starting at or before p
#pragma unroll
                    for (int step = 16; step; step >>= 1) if (s.pstart[j + step] <= p) j += step;   // j + step <= 31
                    u64 x = s.ptg[j];
                    for (int k = p - s.pstart[j]; k; --k) x &= x - 1;
                    const int to = lsb(x);
                    const int pe = s.plist[j], psq = pe & 63, pc = (pe >> 6) & 1, pt = pe >> 7;
                    const int dc = (b.color[WHITE] & bit(to)) ? WHITE : BLACK, dt = type_on(b, to);
                    const int slot = threat_map(pt, dt);
                    if (slot >= 0) {
                        const bool same = pt == dt && (pc != dc || pt != PAWN);
                        const int half = num_valid_targets(pt) / 2;
#pragma unroll
                        for (int v = 0; v < 2; ++v) {
                            const int fo = psq ^ orient[v], to_o = to ^ orient[v];
                            if (same && fo < to_o) continue;
                            const int attacker = (pc ^ v) * 5 + pt;
                            const int idx = tt.t[attacker][65] + tt.t[attacker][fo] + ((dc ^ v) * half + slot) * tt.t[attacker][64] +
                                            popcnt(s.peatt[j][v] & (bit(to_o) - 1));
                            if (v == 0) i0 = idx; else i1 = idx;
                        }
                    }
                }
                wappend(i0 >= 0, i0, R0, n8_0, WR8);
                wappend(i1 >= 0, i1, R1, n8_1, WR8);
            }
        }
        u64 pp = have && t == PAWN ? pawn_pair_mask(sq) & pawns & (bit(sq) - 1) : 0;
        while (__any_sync(0xffffffffu, pp != 0)) {
            int iv[2] = {-1, -1};
            if (pp) {
                const int to = pop_lsb(pp);
                const int pc = (b.color[WHITE] & bit(to)) ? WHITE : BLACK;
#pragma unroll
                for (int v = 0; v < 2; ++v) {
                    const int fo = sq ^ orient[v], to_o = to ^ orient[v];
                    if (fo < 8 || fo > 55 || to_o < 8 || to_o > 55) continue;
                    const int ida = 48 * (c ^ v) + fo - 8, idb = 48 * (pc ^ v) + to_o - 8;
                    const int hi = max(ida, idb), lo = min(ida, idb);
                    iv[v] = 59808 + hi * (hi - 1) / 2 + lo;
                }
            }
            wappend(iv[0] >= 0, iv[0], R0, n8_0, WR8);
            wappend(iv[1] >= 0, iv[1], R1, n8_1, WR8);
        }
    }
    if (n8_0 > WR8 || n8_1 > WR8) {                                                 // lists overflow: the block kernel takes it
        if (lane == 0) {
            X.kind = 0; L.type = type | 0x100; L.board = b;
            atomicAdd(&T.counters[14], 1); T.big_list[atomicAdd(&T.wc[4], 1)] = li;
        }
        return;
    }
    if (have) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int p_idx = t * 2 + (c != v);
            (v ? R1 : R0)[WR8 + lane] = ROWS_I8 + kb[v] * 704 + (p_idx < 10 ? p_idx : 10) * 64 + (sq ^ hv[v]);
        }
    }
    __syncwarp();                                              // the rows are visible to the whole warp
    const int us = b.stm, them = us ^ 1;
    const int bucket = (np - 1) / 4;
    // ---- violent (as features.cuh violent(), lanes = pieces): in check; an enemy non-king piece attacked by a
    // piece worth no more, or attacked and undefended; a promotion
    const bool incheck = __any_sync(0xffffffffu, have && c == them && (att & bit(us == WHITE ? ksq[0] : ksq[1])));
    bool vio = incheck;
    if (!vio) {
        const u64 def = have && c == them ? att : 0;
        unsigned dl = (unsigned)def, dh = (unsigned)(def >> 32);
#pragma unroll
        for (int k = 16; k; k >>= 1) { dl |= __shfl_xor_sync(0xffffffffu, dl, k); dh |= __shfl_xor_sync(0xffffffffu, dh, k); }
        const u64 defended = (u64)dl | ((u64)dh << 32);
        bool good = false;
        if (have && c == us) {
            const u64 hit = att & b.color[them] & ~b.type[KING];
            const u64 worth = t == PAWN ? ~0ull : (t == KNIGHT || t == BISHOP) ? ~b.type[PAWN]
                            : t == ROOK ? (b.type[ROOK] | b.type[QUEEN]) : t == QUEEN ? b.type[QUEEN] : 0ull;
            good = (hit & worth) || (hit & ~defended);
        }
        vio = __any_sync(0xffffffffu, good);
        if (!vio) {
            const u64 r7 = us == WHITE ? (RANK_1 << 48) : (RANK_1 << 8);
            const u64 p7 = pieces(b, us, PAWN) & r7;
            if (p7) {
                const u64 push = us == WHITE ? (p7 << 8) : (p7 >> 8);
                vio = (push & ~o) || (pawn_att_bb(p7, us) & b.color[them]);
            }
        }
    }
    // ---- legal moves: any (mate / stalemate); expansions list them in moves_kernel
    const int nlegal = any_legal_warp(b, s.plist, np) ? 1 : 0;
    Node& nd = T.nodes[L.node];
    if (nlegal == 0) {                                         // mate or stalemate
        if (lane == 0) {
            const float q = incheck ? -1.f : 0.f;
            nd.v = q; L.value = q;
            X.kind = 0;
            __threadfence();
            atomicExch(&nd.state, S_TERMINAL);
            atomicAdd(&T.counters[5], 1);
        }
        return;
    }
    // ---- expansions: a slot (rows, psqt now; accumulators in acc_kernel; published in final_kernel)
    int ns = -1, ei = -1;
    if (type == L_EXPAND) {
        if (lane == 0) {
            ns = (int)(atomicAdd((unsigned*)&T.counters[9], 1u) % (unsigned)T.slot_cap);
            atomicExch(&T.slot_owner[ns], -1);
            __threadfence();
            ei = atomicAdd(&T.wc[2], 1);
            T.exp_list[ei] = li;
        }
        ns = __shfl_sync(0xffffffffu, ns, 0);
        ei = __shfl_sync(0xffffffffu, ei, 0);
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int* R = v ? R1 : R0;
            const int n8 = v ? n8_1 : n8_0;
            int* dst = T.slot_rows + ((size_t)ns * 2 + v) * SLOT_ROWS;
            for (int k = lane; k < n8; k += 32) dst[k] = R[k];
            if (lane < np) dst[WR8 + lane] = R[WR8 + lane];
            if (lane == 0) T.slot_nrows[(size_t)ns * 2 + v] = n8 | (np << 16);
        }
    }
    if (lane == 0) {
        X.kind = type == L_NEW ? 1 : 2;
        X.slot_in = slot_in; X.pnode = pnode; X.ns = ns; X.ei = ei;
        X.n8[0] = n8_0; X.n8[1] = n8_1; X.np = np;
        X.diff_ok = 0; X.stm = us; X.bucket = bucket; X.vio = vio; X.nlegal = nlegal;
        const int sbk = (vio ? NB : 0) + bucket;
        T.sb_list[(size_t)sbk * T.leaf_cap + atomicAdd(&T.wc[8 + sbk], 1)] = li;
    }
}

// Expansions: the legal moves sorted by code (g_moves) and the move-head chunks; lane = piece of the side to move.
constexpr int MW = 8;
struct MoveS {
    Board b;
    int plist[32];
    int npseudo;
    Move moves[MAX_MOVES];
    uint8_t legal[MAX_MOVES];
};
__global__ void __launch_bounds__(32 * MW) moves_kernel(Tree T) {
    __shared__ MoveS S[MW];
    const int wl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ei = blockIdx.x * MW + wl;
    if (ei >= T.wc[2]) return;
    const int li = T.exp_list[ei];
    MoveS& s = S[wl];
    if (lane < 20) ((int*)&s.b)[lane] = ((const int*)&T.leaves[li].board)[lane];
    if (lane == 0) s.npseudo = 0;
    __syncwarp();
    const Board& b = s.b;
    const u64 o = occ(b);
    for (int sq = lane; sq < 64; sq += 32)
        if (o & bit(sq)) {
            const int c = (b.color[BLACK] & bit(sq)) ? BLACK : WHITE;
            s.plist[popcnt(o & (bit(sq) - 1))] = sq | (c << 6) | (type_on(b, sq) << 7);
        }
    const int np = popcnt(o);
    __syncwarp();
    const int us = b.stm, them = us ^ 1;
    const bool have = lane < np;
    int sq = 0, c = 0, t = KING;
    u64 att = 0;
    if (have) {
        const int e = s.plist[lane];
        sq = e & 63; c = (e >> 6) & 1; t = e >> 7;
        att = attacks_of(t, c, sq, o);
    }
    {
        // pseudo-legal moves as gen_pseudo, lane = piece
        if (have && c == us) {
            const u64 own = b.color[us], enemy = b.color[them];
            const u64 promo_rank = us == WHITE ? RANK_8 : RANK_1;
            const int from = sq;
            if (t == PAWN) {
                const int fwd = us == WHITE ? 8 : -8, one = from + fwd;
                if (!(o & bit(one))) {
                    if (bit(one) & promo_rank) {
                        const int k = atomicAdd(&s.npseudo, 4);
                        for (int f = F_PQ; f >= F_PN; --f) s.moves[k + F_PQ - f] = mk(from, one, f);
                    } else s.moves[atomicAdd(&s.npseudo, 1)] = mk(from, one, F_NORMAL);
                    const int r = from >> 3;
                    if ((us == WHITE ? r == 1 : r == 6) && !(o & bit(one + fwd)))
                        s.moves[atomicAdd(&s.npseudo, 1)] = mk(from, one + fwd, F_NORMAL);
                }
                for (u64 y = att & enemy; y;) {
                    const int to = pop_lsb(y);
                    if (bit(to) & promo_rank) {
                        const int k = atomicAdd(&s.npseudo, 4);
                        for (int f = F_PQ; f >= F_PN; --f) s.moves[k + F_PQ - f] = mk(from, to, f);
                    } else s.moves[atomicAdd(&s.npseudo, 1)] = mk(from, to, F_NORMAL);
                }
                if (b.ep != NO_SQ && (att & bit(b.ep))) s.moves[atomicAdd(&s.npseudo, 1)] = mk(from, b.ep, F_EP);
            } else {
                u64 y = att & ~own;
                const int k = atomicAdd(&s.npseudo, popcnt(y));
                for (int i = 0; y; ++i) s.moves[k + i] = mk(from, pop_lsb(y), F_NORMAL);
                if (t == KING) {
                    const int ks = us == WHITE ? 4 : 60;
                    if (from == ks && (b.castle & (us == WHITE ? (WK | WQ) : (BK | BQ))) && !attacked(b, ks, them)) {
                        if ((b.castle & (us == WHITE ? WK : BK)) && !(o & (bit(ks + 1) | bit(ks + 2))) && !attacked(b, ks + 1, them))
                            s.moves[atomicAdd(&s.npseudo, 1)] = mk(ks, ks + 2, F_CASTLE);
                        if ((b.castle & (us == WHITE ? WQ : BQ)) && !(o & (bit(ks - 1) | bit(ks - 2) | bit(ks - 3))) &&
                            !attacked(b, ks - 1, them))
                            s.moves[atomicAdd(&s.npseudo, 1)] = mk(ks, ks - 2, F_CASTLE);
                    }
                }
            }
        }
        __syncwarp();
        const int npseudo = s.npseudo;
        int cnt = 0;
        for (int k = lane; k < npseudo; k += 32) { const bool lg = legal_after(b, s.moves[k]); s.legal[k] = lg; cnt += lg; }
#pragma unroll
        for (int k = 16; k; k >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, k);
        const int nlegal = cnt;
        __syncwarp();
        // sorted by code into g_moves
        Move* gm = T.g_moves + (size_t)li * MAX_MOVES;
        for (int k = lane; k < npseudo; k += 32)
            if (s.legal[k]) {
                const Move m = s.moves[k];
                int r = 0;
                for (int j = 0; j < npseudo; ++j) r += s.legal[j] && s.moves[j] < m;
                gm[r] = m;
            }
    if (lane == 0) {
        T.lx[li].nlegal = nlegal;
        const int nch = (nlegal + HC - 1) / HC;
        const int c0 = atomicAdd(&T.wc[3], nch);
        for (int k = 0; k < nch; ++k) T.chunks[c0 + k] = li * 32 + k;
    }
    }
}

// Rows differing from the parent's slot (incremental accumulators): per view, the parent's rows go into a hash set;
// child rows found there are marked, the others added; unmarked parent rows are removed (bit 31). A parent slot
// recycled since prep_kernel looked at it gives a wrong diff here, which acc_kernel's owner check discards.
constexpr int DW = 8;
__global__ void __launch_bounds__(32 * DW) diff_kernel(Tree T) {
    __shared__ int tables[DW][256];
    const int wl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int li = blockIdx.x * DW + wl;
    if (li >= T.wc[1]) return;
    LeafX& X = T.lx[li];
    if (!X.kind || X.slot_in < 0) return;
    const int slot_in = X.slot_in, n8_0 = X.n8[0], n8_1 = X.n8[1], np = X.np;
    const int* R0 = T.g_rows + (size_t)li * 2 * SLOT_ROWS;
    const int* R1 = R0 + SLOT_ROWS;
    bool diff_ok = slot_in >= 0;
    int nd8[2] = {0, 0}, nd16[2] = {0, 0};
    if (diff_ok) {
        int* table = tables[wl];
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            if (!diff_ok) break;
            const int pn = T.slot_nrows[(size_t)slot_in * 2 + v];
            if (pn < 0) { diff_ok = false; break; }
            const int pn8 = pn & 0xffff, pn16 = pn >> 16;
            const int* prow = T.slot_rows + ((size_t)slot_in * 2 + v) * SLOT_ROWS;
            const int* R = v ? R1 : R0;
            const int n8 = v ? n8_1 : n8_0;
            int* D8 = T.g_diff + ((size_t)li * 2 + v) * DIFF_ROWS;
            int* D16 = D8 + WD8;
            for (int k = lane; k < 256; k += 32) table[k] = -1;
            __syncwarp();
            for (int k = lane; k < pn8 + pn16; k += 32) {
                const int r = k < pn8 ? prow[k] : prow[WR8 + k - pn8];
                unsigned h = ((unsigned)r * 2654435761u) >> 24;
                while (atomicCAS(&table[h & 255], -1, r) != -1) ++h;
            }
            __syncwarp();
            const int n = n8 + np;
            for (int base = 0; base < n; base += 32) {
                const int k = base + lane;
                int r = -1;
                bool add = false;
                if (k < n) {
                    r = k < n8 ? R[k] : R[WR8 + k - n8];
                    unsigned h = ((unsigned)r * 2654435761u) >> 24;
                    while (true) {
                        const int e = table[h & 255];
                        if (e == -1) { add = true; break; }
                        if ((e & 0x7fffffff) == r) { atomicOr(&table[h & 255], (int)0x80000000); break; }
                        ++h;
                    }
                }
                wappend(add && r < ROWS_I8, r, D8, nd8[v], WD8);
                wappend(add && r >= ROWS_I8, r, D16, nd16[v], WD16);
            }
            __syncwarp();
            // the parent's rows that no child row matched are removed
            for (int base = 0; base < pn8 + pn16; base += 32) {
                const int k = base + lane;
                int r = -1;
                bool rem = false;
                if (k < pn8 + pn16) {
                    r = k < pn8 ? prow[k] : prow[WR8 + k - pn8];
                    unsigned h = ((unsigned)r * 2654435761u) >> 24;
                    int e;
                    while (((e = table[h & 255]) & 0x7fffffff) != r) ++h;
                    rem = e >= 0;
                }
                wappend(rem && r < ROWS_I8, r | (int)0x80000000, D8, nd8[v], WD8);
                wappend(rem && r >= ROWS_I8, r | (int)0x80000000, D16, nd16[v], WD16);
            }
            diff_ok = nd8[v] <= WD8 && nd16[v] <= WD16;
            __syncwarp();
        }
    }
    if (lane == 0) {
        X.diff_ok = diff_ok;
        X.nd8[0] = nd8[0]; X.nd8[1] = nd8[1]; X.nd16[0] = nd16[0]; X.nd16[1] = nd16[1];
    }
}

// Accumulators: one block per leaf, threads [128 v, 128 v + 128) for view v, thread t owning columns 4t..4t+3 of
// both halves (the pairs of the transform).
__global__ void __launch_bounds__(256) acc_kernel(Tree T) {
    const int li = blockIdx.x;
    if (li >= T.wc[1]) return;
    __shared__ int list[2][DIFF_ROWS];
    __shared__ int hdr[8];                                     // kind, inc, stm, ns, slot_in, np
    __shared__ int cnt[2][2];
    const int tid = threadIdx.x;
    if (tid == 0) {
        const LeafX& X = T.lx[li];
        const int kind = X.kind;
        hdr[0] = kind;
        if (kind) {
            const bool inc = X.diff_ok && X.slot_in >= 0 && *(volatile int*)&T.slot_owner[X.slot_in] == X.pnode;
            hdr[1] = inc; hdr[2] = X.stm; hdr[3] = X.ns; hdr[4] = X.slot_in; hdr[5] = X.np;
            for (int v = 0; v < 2; ++v) {
                cnt[v][0] = inc ? X.nd8[v] : X.n8[v];
                cnt[v][1] = inc ? X.nd16[v] : X.np;
            }
        }
    }
    __syncthreads();
    if (!hdr[0]) return;
    const bool inc = hdr[1];
    for (int v = 0; v < 2; ++v) {
        const int c8 = cnt[v][0], c16 = cnt[v][1];
        const int* src = inc ? T.g_diff + ((size_t)li * 2 + v) * DIFF_ROWS : T.g_rows + ((size_t)li * 2 + v) * SLOT_ROWS;
        const int off16 = inc ? WD8 : WR8;
        for (int k = tid; k < c8 + c16; k += 256) list[v][k] = k < c8 ? src[k] : src[off16 + k - c8];
    }
    __syncthreads();
    const int v = tid >> 7, t = tid & 127;
    const int c8 = cnt[v][0], c16 = cnt[v][1];
    const int16_t* base = inc ? T.slot_acc + ((size_t)hdr[4] * 2 + v) * L1 : W.bias;
    int lo[4], hi[4];
    {
        const short4 x = *(const short4*)(base + 4 * t), y = *(const short4*)(base + HALF + 4 * t);
        lo[0] = x.x; lo[1] = x.y; lo[2] = x.z; lo[3] = x.w;
        hi[0] = y.x; hi[1] = y.y; hi[2] = y.z; hi[3] = y.w;
    }
    const int* l = list[v];
#pragma unroll 4
    for (int k = 0; k < c8; ++k) {
        const int code = l[k];
        const int sg = (code >> 31) | 1;
        const int8_t* row = W.ti8 + (size_t)(code & 0x7fffffff) * L1 + 4 * t;
        const char4 x = __ldg((const char4*)row), y = __ldg((const char4*)(row + HALF));
        lo[0] += sg * x.x; lo[1] += sg * x.y; lo[2] += sg * x.z; lo[3] += sg * x.w;
        hi[0] += sg * y.x; hi[1] += sg * y.y; hi[2] += sg * y.z; hi[3] += sg * y.w;
    }
#pragma unroll 4
    for (int k = c8; k < c8 + c16; ++k) {
        const int code = l[k];
        const int sg = (code >> 31) | 1;
        const int16_t* row = W.tpsq + (size_t)((code & 0x7fffffff) - ROWS_I8) * L1 + 4 * t;
        const short4 x = __ldg((const short4*)row), y = __ldg((const short4*)(row + HALF));
        lo[0] += sg * x.x; lo[1] += sg * x.y; lo[2] += sg * x.z; lo[3] += sg * x.w;
        hi[0] += sg * y.x; hi[1] += sg * y.y; hi[2] += sg * y.z; hi[3] += sg * y.w;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) { lo[e] = (short)lo[e]; hi[e] = (short)hi[e]; }   // int16 wrap as Stockfish
    if (hdr[3] >= 0) {
        int16_t* dst = T.slot_acc + ((size_t)hdr[3] * 2 + v) * L1 + 4 * t;
        *(short4*)dst = make_short4((short)lo[0], (short)lo[1], (short)lo[2], (short)lo[3]);
        *(short4*)(dst + HALF) = make_short4((short)hi[0], (short)hi[1], (short)hi[2], (short)hi[3]);
    }
    int word = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int a0 = min(max(lo[e], 0), 255), a1 = min(max(hi[e], 0), 255);
        word |= (int)((unsigned)(a0 * a1) / 512) << (8 * e);
    }
    *(int*)(T.g_l0 + (size_t)li * L1 + (v == hdr[2] ? 0 : HALF) + 4 * t) = word;
    if (tid == 0) atomicAdd(&T.counters[inc ? 10 : 11], 1);
    // psqt, all 8 buckets per view (the first warp of each view; from the parent's slot when incremental)
    __shared__ int psq8[2][8];
    if (t < 32) {
        int sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int j = t; j < c8 + c16; j += 32) {
            const int code = l[j];
            const int sg = (code >> 31) | 1;
            const int4* row = (const int4*)(W.psqt + (size_t)(code & 0x7fffffff) * 8);
            const int4 x0 = __ldg(row), x1 = __ldg(row + 1);
            sum[0] += sg * x0.x; sum[1] += sg * x0.y; sum[2] += sg * x0.z; sum[3] += sg * x0.w;
            sum[4] += sg * x1.x; sum[5] += sg * x1.y; sum[6] += sg * x1.z; sum[7] += sg * x1.w;
        }
        const int r = reduce_scatter8(sum);
        if ((t & 3) == 0) psq8[v][rs_index(t)] = r + (inc ? T.slot_psqt[(size_t)hdr[4] * 16 + v * 8 + rs_index(t)] : 0);
    }
    __syncthreads();
    if (tid == 0) {
        const int bucket = (hdr[5] - 1) / 4, stm = hdr[2];
        T.lx[li].psq = (psq8[stm][bucket] - psq8[stm ^ 1][bucket]) / 2;
    }
    if (hdr[3] >= 0 && tid < 16) T.slot_psqt[(size_t)hdr[3] * 16 + tid] = psq8[tid >> 3][tid & 7];
#ifdef SFGPU_CHECK
    if (inc) {                                                 // rebuild from every row and compare
        const int* R = T.g_rows + ((size_t)li * 2 + v) * SLOT_ROWS;
        const int n8 = T.lx[li].n8[v], n16 = T.lx[li].np;
        int a[4], h[4];
        const short4 x = *(const short4*)(W.bias + 4 * t), y = *(const short4*)(W.bias + HALF + 4 * t);
        a[0] = x.x; a[1] = x.y; a[2] = x.z; a[3] = x.w; h[0] = y.x; h[1] = y.y; h[2] = y.z; h[3] = y.w;
        for (int k = 0; k < n8 + n16; ++k) {
            const int code = k < n8 ? R[k] : R[WR8 + k - n8];
            for (int e = 0; e < 4; ++e) {
                if (code < ROWS_I8) { a[e] += W.ti8[(size_t)code * L1 + 4 * t + e]; h[e] += W.ti8[(size_t)code * L1 + HALF + 4 * t + e]; }
                else { a[e] += W.tpsq[(size_t)(code - ROWS_I8) * L1 + 4 * t + e]; h[e] += W.tpsq[(size_t)(code - ROWS_I8) * L1 + HALF + 4 * t + e]; }
            }
        }
        int bad = 0;
        for (int e = 0; e < 4; ++e) bad |= (short)a[e] != lo[e] || (short)h[e] != hi[e];
        if (t < 8) {                                           // psqt bucket t of view v from every row
            int sp = 0;
            for (int k = 0; k < n8 + n16; ++k) sp += W.psqt[(size_t)(k < n8 ? R[k] : R[WR8 + k - n8]) * 8 + t];
            bad |= sp != psq8[v][t];
        }
        bad = __syncthreads_or(bad);
        if (tid == 0) atomicAdd(&T.counters[bad ? 12 : 13], 1);
    }
#endif
}

// fc0 (lane = output), fc1, fc2 and the value; expansions: the move-head descriptor. A warp takes up to SG leaves of
// the same layer stack (prep_kernel's per-stack lists, counts in wc[8 + stack]): each weight word is loaded once.
constexpr int SG = 4;
__global__ void __launch_bounds__(32 * SW) stack_kernel(Tree T) {
    __shared__ __align__(16) int xs[SW][SG][L1 / 4];
    __shared__ __align__(16) int8_t cat[SW][SG][128];
    __shared__ int f0[SW][SG][32];
    const int wl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * SW + wl;
    int sb = -1, g0 = 0;
    {
        int acc = 0;
        for (int k = 0; k < 2 * NB; ++k) {
            const int ng = (T.wc[8 + k] + SG - 1) / SG;
            if (gw < acc + ng) { sb = k; g0 = (gw - acc) * SG; break; }
            acc += ng;
        }
    }
    if (sb < 0) return;
    const int n = min(SG, T.wc[8 + sb] - g0);
    const int* list = T.sb_list + (size_t)sb * T.leaf_cap + g0;
    int lis[SG];
    unsigned expm = 0;
#pragma unroll
    for (int g = 0; g < SG; ++g) {
        lis[g] = g < n ? list[g] : -1;
        if (g < n) {
            const int4* src = (const int4*)(T.g_l0 + (size_t)lis[g] * L1);
            ((int4*)xs[wl][g])[lane] = src[lane];
            ((int4*)xs[wl][g])[32 + lane] = src[32 + lane];
            expm |= (T.lx[lis[g]].kind == 2 ? 1u : 0u) << g;
        } else {
            ((int4*)xs[wl][g])[lane] = make_int4(0, 0, 0, 0);
            ((int4*)xs[wl][g])[32 + lane] = make_int4(0, 0, 0, 0);
        }
    }
    __syncwarp();
    {
        const int* wt = W.w0t + (size_t)sb * (L1 / 4) * 32 + lane;
        int acc[SG];
#pragma unroll
        for (int g = 0; g < SG; ++g) acc[g] = 0;
#pragma unroll 8
        for (int q = 0; q < L1 / 4; ++q) {
            const int w = __ldg(wt + q * 32);
#pragma unroll
            for (int g = 0; g < SG; ++g) acc[g] = __dp4a(w, xs[wl][g][q], acc[g]);
        }
        const int b0 = W.b0[sb * 32 + lane];
#pragma unroll
        for (int g = 0; g < SG; ++g) {
            const int x = acc[g] + b0;
            f0[wl][g][lane] = x;
            cat[wl][g][lane] = (int8_t)min(127ll, ((long long)x * x) >> 21);
            cat[wl][g][32 + lane] = (int8_t)min(max(x >> 7, 0), 127);
        }
    }
    __syncwarp();
    {
        const int4* w1 = (const int4*)(W.w1 + ((size_t)sb * 32 + lane) * 64);
        int4 wq[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) wq[k] = __ldg(w1 + k);
        const int b1 = W.b1[sb * 32 + lane];
#pragma unroll
        for (int g = 0; g < SG; ++g) {
            int y = b1;
            const int4* cv = (const int4*)cat[wl][g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int4 xq = cv[k];
                y = __dp4a(wq[k].x, xq.x, y); y = __dp4a(wq[k].y, xq.y, y); y = __dp4a(wq[k].z, xq.z, y); y = __dp4a(wq[k].w, xq.w, y);
            }
            __syncwarp();
            cat[wl][g][64 + lane] = (int8_t)min(127ll, ((long long)y * y) >> 19);
            cat[wl][g][96 + lane] = (int8_t)min(max(y >> 6, 0), 127);
        }
    }
    __syncwarp();
    const int8_t* w2 = W.w2 + (size_t)sb * 128;
    int w2r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w2r[k] = w2[lane + 32 * k];
    float qv[SG], vv[SG];
#pragma unroll
    for (int g = 0; g < SG; ++g) {
        int z = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) z += w2r[k] * cat[wl][g][lane + 32 * k];
#pragma unroll
        for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        vv[g] = 0.f; qv[g] = 0.f;
        if (g < n) {
            const int fwd = z + W.b2[sb] + (f0[wl][g][30] - f0[wl][g][31]);
            const int positional = (int)(((long long)fwd * 600 * 16) / (128 * 64 * 2));
            const int value_i = T.lx[lis[g]].psq / 16 + positional / 16;
            vv[g] = (float)value_i;
            qv[g] = 2.f * escore(vv[g]) - 1.f;
            if (lane == 0) {
                LeafX& X = T.lx[lis[g]];
                Leaf& L = T.leaves[lis[g]];
                if (!(expm >> g & 1)) {
                    Node& nd = T.nodes[L.node];
                    nd.v = qv[g]; L.value = qv[g];
                    __threadfence();
                    atomicExch(&nd.state, S_VALUED);
                    atomicAdd(&T.counters[3], 1);
                } else { X.v = vv[g]; X.q = qv[g]; }
            }
        }
    }
    if (!expm) return;
    // expansions: descriptor (+ e_promo[0], the base of every move): stack activations, accumulator projection
    {
        const int* wt = W.wat + lane;
        int a0[SG], a1[SG];
#pragma unroll
        for (int g = 0; g < SG; ++g) { a0[g] = 0; a1[g] = 0; }
#pragma unroll 4
        for (int k = 0; k < L1 / 4; ++k) {
            const int w0 = __ldg(wt + k * ADIM), w1v = __ldg(wt + k * ADIM + 32);
#pragma unroll
            for (int g = 0; g < SG; ++g) {
                const int x = xs[wl][g][k];
                a0[g] = __dp4a(w0, x, a0[g]); a1[g] = __dp4a(w1v, x, a1[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < SG; ++g) {
            if (!(expm >> g & 1)) continue;
            float* desc = T.g_desc + (size_t)lis[g] * DESC;
            desc[128 + lane] = fminf(fmaxf(a0[g] * (1.0f / 8192.0f) + W.ba[lane], 0.0f), 1.0f) + __ldg(W.ep + 128 + lane);
            desc[160 + lane] = fminf(fmaxf(a1[g] * (1.0f / 8192.0f) + W.ba[32 + lane], 0.0f), 1.0f) + __ldg(W.ep + 160 + lane);
            for (int i = lane; i < 128; i += 32) desc[i] = cat[wl][g][i] * (1.0f / 128.0f) + __ldg(W.ep + i);
        }
    }
}

// Move features, one thread per move (of the head's chunks).
__global__ void __launch_bounds__(256) feat_kernel(Tree T) {
    const int n = T.wc[3] * HC;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int code = T.chunks[i / HC], li = code >> 5, m = (code & 31) * HC + i % HC;
        if (m >= T.lx[li].nlegal) continue;
        const Board b = T.leaves[li].board;
        T.g_feat[(size_t)li * MAX_MOVES + m] = move_feat(b, T.g_moves[(size_t)li * MAX_MOVES + m]);
    }
}

// Move head: warps over chunks of HC moves (chunk = leaf * 32 + k: moves [HC k, HC k + HC) of the leaf); lane:
// dimensions lane + 32 e.
__global__ void __launch_bounds__(256) head_kernel(Tree T) {
    const int lane = threadIdx.x & 31, nw = (gridDim.x * blockDim.x) >> 5;
    const int nchunks = T.wc[3];
    for (int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; w < nchunks; w += nw) {
        const int code = T.chunks[w], li = code >> 5, m0 = (code & 31) * HC;
        const LeafX& X = T.lx[li];
        const int nm = min(X.nlegal - m0, HC);
        const int h = X.bucket + 8 * X.vio;
        const float v = X.v;
        float w1r[DESC / 32][K2];
#pragma unroll
        for (int e = 0; e < DESC / 32; ++e)
#pragma unroll
            for (int kk = 0; kk < K2; ++kk) w1r[e][kk] = __ldg(W.hw1 + ((size_t)h * DESC + e * 32 + lane) * K2 + kk);
        float ds[DESC / 32];
        const float* desc = T.g_desc + (size_t)li * DESC + lane;
#pragma unroll
        for (int e = 0; e < DESC / 32; ++e) ds[e] = desc[32 * e];
        const MoveFeat* feats = T.g_feat + (size_t)li * MAX_MOVES + m0;
        float* logit = T.g_logit + (size_t)li * MAX_MOVES + m0;
        for (int j0 = 0; j0 < nm; j0 += 2) {
            float z[2][K2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int kk = 0; kk < K2; ++kk) z[j][kk] = 0.f;
                if (j0 + j >= nm) continue;
                const MoveFeat mv = feats[j0 + j];
                const float* ef = W.ef + (mv.piece * 64 + mv.frm) * DESC + lane;
                const float* et = W.et + (mv.piece * 64 + mv.to) * DESC + lane;
                const float* ev = W.ev + mv.cvio * DESC + lane;
                float x[DESC / 32];
#pragma unroll
                for (int e = 0; e < DESC / 32; ++e) x[e] = ds[e] + __ldg(ev + 32 * e) + __ldg(ef + 32 * e) + __ldg(et + 32 * e);
                if (mv.cap) {
                    const float* ec = W.ec + (mv.cap * 64 + mv.to) * DESC + lane;
#pragma unroll
                    for (int e = 0; e < DESC / 32; ++e) x[e] += __ldg(ec + 32 * e);
                }
                if (mv.promo) {
                    const float* ep = W.ep + mv.promo * DESC + lane;
#pragma unroll
                    for (int e = 0; e < DESC / 32; ++e) x[e] += __ldg(ep + 32 * e) - __ldg(W.ep + lane + 32 * e);
                }
#pragma unroll
                for (int e = 0; e < DESC / 32; ++e) {
                    const float xc = fminf(fmaxf(x[e], 0.0f), 1.0f);
#pragma unroll
                    for (int kk = 0; kk < K2; ++kk) z[j][kk] += xc * w1r[e][kk];
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int kk = 0; kk < K2; ++kk)
#pragma unroll
                    for (int o = 16; o; o >>= 1) z[j][kk] += __shfl_xor_sync(0xffffffffu, z[j][kk], o);
            if (lane < 2 && j0 + lane < nm) {
                float d = W.hb2[h];
#pragma unroll
                for (int kk = 0; kk < K2; ++kk)
                    d += fminf(fmaxf((lane ? z[1][kk] : z[0][kk]) + W.hb1[h * K2 + kk], 0.0f), 1.0f) * W.hw2[h * K2 + kk];
                const float sc = fminf(fmaxf(escore(v + d * 600.0f), 1e-6f), 1.0f - 1e-6f);
                logit[j0 + lane] = __logf(sc / (1.0f - sc)) / T.p.policy_temp;
            }
        }
    }
}

// Priors, sorted edges, the node and its slot published.
__global__ void __launch_bounds__(32 * FW) final_kernel(Tree T) {
    const int wl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ei = blockIdx.x * FW + wl;
    if (ei >= T.wc[2]) return;
    const int li = T.exp_list[ei];
    const LeafX& X = T.lx[li];
    Leaf& L = T.leaves[li];
    Node& nd = T.nodes[L.node];
    const int nm = X.nlegal;
    const float q = X.q;
    const float* pr = T.g_logit + (size_t)li * MAX_MOVES;
    const Move* gm = T.g_moves + (size_t)li * MAX_MOVES;
    float mx = -1e30f;
    for (int k = lane; k < nm; k += 32) mx = fmaxf(mx, pr[k]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0;
    for (int k = lane; k < nm; k += 32) sum += __expf(pr[k] - mx);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    int e0 = 0;
    if (lane == 0) e0 = atomicAdd(&T.counters[1], nm);
    e0 = __shfl_sync(0xffffffffu, e0, 0);
    if (e0 + nm > T.edge_cap) {                                 // edge pool full: leave it valued
        if (lane == 0) {
            atomicExch(&T.slot_owner[X.ns], -2);
            nd.v = q; L.value = q; __threadfence(); atomicExch(&nd.state, S_VALUED);
        }
        return;
    }
    for (int k = lane; k < nm; k += 32) {
        const float pk = pr[k];
        int rank = 0;
        for (int j = 0; j < nm; ++j) { const float pj = pr[j]; rank += pj > pk || (pj == pk && j < k); }
        T.e_move[e0 + rank] = gm[k];
        T.e_p[e0 + rank] = __expf(pk - mx) / sum;
        T.e_child[e0 + rank] = -1;
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) {
        nd.slot = X.ns;
        atomicExch(&T.slot_owner[X.ns], L.node);
        nd.v = q; nd.edge0 = e0; nd.nedges = nm;
        L.value = q;
        __threadfence();
        atomicExch(&nd.state, S_EXPANDED);
        atomicAdd(&T.counters[4], 1);
    }
}

// One wave's evaluation: the phases above, in order, on stream s (moves and features on a side stream).
void launch_eval(const Tree& T, cudaStream_t s, int D) {
    static cudaStream_t side = nullptr;
    static cudaEvent_t ev_prep, ev_feat;
    if (!side) {
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, lo));
        CK(cudaEventCreateWithFlags(&ev_prep, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_feat, cudaEventDisableTiming));
    }
    prep_kernel<<<(D + PW - 1) / PW, 32 * PW, 0, s>>>(T);
    CK(cudaEventRecord(ev_prep, s));
    CK(cudaStreamWaitEvent(side, ev_prep, 0));
    moves_kernel<<<(D + MW - 1) / MW, 32 * MW, 0, side>>>(T);
    feat_kernel<<<std::min(160, std::max(1, D)), 256, 0, side>>>(T);
    CK(cudaEventRecord(ev_feat, side));
    diff_kernel<<<(D + DW - 1) / DW, 32 * DW, 0, s>>>(T);
    acc_kernel<<<D, 256, 0, s>>>(T);
    stack_kernel<<<(D / SG + 2 * NB + SW - 1) / SW, 32 * SW, 0, s>>>(T);
    CK(cudaStreamWaitEvent(s, ev_feat, 0));
    head_kernel<<<std::min(160, std::max(1, D * 2)), 256, 0, s>>>(T);
    final_kernel<<<(D + FW - 1) / FW, 32 * FW, 0, s>>>(T);
    eval_kernel<<<std::min(D, 32), NT, 0, s>>>(T);              // leaves whose lists overflow
}

}  // namespace
}  // namespace gs
