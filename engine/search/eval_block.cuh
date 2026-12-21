// The evaluation, straightforward version: one thread block per leaf does everything eval_ref.h does, in shared
// memory: rows of both views, accumulators (incremental from the parent's slot when it has one), the layer stack,
// legal moves, and for expansions the move head and the sorted edges.
//
// This is the easiest kernel to read next to eval_ref.h. The engine runs the faster per-phase pipeline
// (eval_phases.cuh) and uses this kernel only for the rare leaves whose row lists overflow the pipeline's buffers.
// docs/05-fast-eval.md explains why one big kernel per leaf is slow on a GPU (registers, shared memory, few warps
// per SM) and how the phases fix it.
#pragma once
#include "tree.cuh"

namespace gs {
namespace {

// One warp: the rows of one view; lane j handles piece j of the list (square | color << 6 | type << 7).
__device__ void rows_warp(const Board& b, int view, const int* plist, int np, int* i8, int* ni8, int* ps, int* nps) {
    const int lane = threadIdx.x & 31;
    const u64 o = occ(b), noK = o & ~b.type[KING], pawns = b.type[PAWN];
    const int ksq = king_sq(b, view);
    const ThreatTable& tt = *W.tt;
    const int hflip = (ksq & 7) < 4 ? 7 : 0, vflip = view == BLACK ? 56 : 0;
    const int oks = ksq ^ vflip ^ hflip;
    const int bucket = (7 - (oks >> 3)) * 4 + (7 - (oks & 7));
    const int orient = orient_threat(view, ksq);
    for (int j = lane; j < np; j += 32) {
        const int sq = plist[j] & 63, c = (plist[j] >> 6) & 1, t = plist[j] >> 7;
        const int p_idx = t * 2 + (c != view);
        ps[atomicAdd(nps, 1)] = ROWS_I8 + bucket * 704 + (p_idx < 10 ? p_idx : 10) * 64 + (sq ^ vflip ^ hflip);
        if (t == KING) continue;
        u64 targets = t == PAWN ? pawn_att(sq, c) & noK & ~pawns : attacks_of(t, c, sq, o) & noK;
        while (targets) {
            const int to = pop_lsb(targets);
            const int dc = (b.color[WHITE] & bit(to)) ? WHITE : BLACK;
            const int idx = threat_index(tt, view, c, t, sq, to, dc, type_on(b, to), ksq);
            if (idx >= 0) i8[atomicAdd(ni8, 1)] = idx;
        }
        if (t == PAWN)
            for (u64 y = pawn_pair_mask(sq) & pawns & (bit(sq) - 1); y;) {
                const int to = pop_lsb(y);
                const int pc = (b.color[WHITE] & bit(to)) ? WHITE : BLACK;
                const int fo = sq ^ orient, to_o = to ^ orient;
                if (fo < 8 || fo > 55 || to_o < 8 || to_o > 55) continue;
                const int ida = 48 * (c ^ view) + fo - 8, idb = 48 * (pc ^ view) + to_o - 8;
                const int hi = max(ida, idb), lo = min(ida, idb);
                i8[atomicAdd(ni8, 1)] = 59808 + hi * (hi - 1) / 2 + lo;
            }
    }
}

// Accumulators of both views (base: [2][L1] from a slot, or the bias when null) plus / minus the listed rows
// (bit 31: subtract); threads own 4 columns each; both views' loads interleaved.
__device__ __forceinline__ void accumulate(const int16_t* base, const int* a8, const int* b8, int na8, int nb8,
                                           const int* a16, const int* b16, int na16, int nb16, int16_t (*acc)[L1]) {
    const int t = threadIdx.x;
    int s0[4], s1[4];
    {
        const short4 x = *(const short4*)((base ? base : W.bias) + 4 * t);
        const short4 y = *(const short4*)((base ? base + L1 : W.bias) + 4 * t);
        s0[0] = x.x; s0[1] = x.y; s0[2] = x.z; s0[3] = x.w;
        s1[0] = y.x; s1[1] = y.y; s1[2] = y.z; s1[3] = y.w;
    }
    constexpr int U = 4;
    for (int k = 0; k < max(na8, nb8); k += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (k + u < na8) {
                const int c = a8[k + u];
                const char4 x = __ldg((const char4*)(W.ti8 + (size_t)(c & 0x7fffffff) * L1 + 4 * t));
                if (c < 0) { s0[0] -= x.x; s0[1] -= x.y; s0[2] -= x.z; s0[3] -= x.w; }
                else { s0[0] += x.x; s0[1] += x.y; s0[2] += x.z; s0[3] += x.w; }
            }
            if (k + u < nb8) {
                const int c = b8[k + u];
                const char4 x = __ldg((const char4*)(W.ti8 + (size_t)(c & 0x7fffffff) * L1 + 4 * t));
                if (c < 0) { s1[0] -= x.x; s1[1] -= x.y; s1[2] -= x.z; s1[3] -= x.w; }
                else { s1[0] += x.x; s1[1] += x.y; s1[2] += x.z; s1[3] += x.w; }
            }
        }
    }
    for (int k = 0; k < max(na16, nb16); k += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (k + u < na16) {
                const int c = a16[k + u];
                const short4 x = __ldg((const short4*)(W.tpsq + (size_t)((c & 0x7fffffff) - ROWS_I8) * L1 + 4 * t));
                if (c < 0) { s0[0] -= x.x; s0[1] -= x.y; s0[2] -= x.z; s0[3] -= x.w; }
                else { s0[0] += x.x; s0[1] += x.y; s0[2] += x.z; s0[3] += x.w; }
            }
            if (k + u < nb16) {
                const int c = b16[k + u];
                const short4 x = __ldg((const short4*)(W.tpsq + (size_t)((c & 0x7fffffff) - ROWS_I8) * L1 + 4 * t));
                if (c < 0) { s1[0] -= x.x; s1[1] -= x.y; s1[2] -= x.z; s1[3] -= x.w; }
                else { s1[0] += x.x; s1[1] += x.y; s1[2] += x.z; s1[3] += x.w; }
            }
        }
    }
    *(short4*)(&acc[0][4 * t]) = make_short4((short)s0[0], (short)s0[1], (short)s0[2], (short)s0[3]);
    *(short4*)(&acc[1][4 * t]) = make_short4((short)s1[0], (short)s1[1], (short)s1[2], (short)s1[3]);
}

// One warp: is there a legal move? Lane j tries the moves of piece j of the side to move (as gen_pseudo; a
// promotion is legal exactly when the plain move to its square is, so promotions are tried as plain moves).
__device__ bool any_legal_warp(const Board& b, const int* plist, int np) {
    const int lane = threadIdx.x & 31;
    const int us = b.stm, them = us ^ 1;
    const u64 o = occ(b), own = b.color[us], enemy = b.color[them];
    bool found = false;
    if (lane < np && ((plist[lane] >> 6) & 1) == us) {
        const int from = plist[lane] & 63, t = plist[lane] >> 7;
        u64 targets;
        if (t == PAWN) {
            const int one = from + (us == WHITE ? 8 : -8);
            targets = pawn_att(from, us) & enemy;
            if (!(o & bit(one))) {
                targets |= bit(one);
                const int r = from >> 3, two = one + (us == WHITE ? 8 : -8);
                if ((us == WHITE ? r == 1 : r == 6) && !(o & bit(two))) targets |= bit(two);
            }
            if (b.ep != NO_SQ && (pawn_att(from, us) & bit(b.ep))) found = legal_after(b, mk(from, b.ep, F_EP));
        } else {
            targets = attacks_of(t, us, from, o) & ~own;
        }
        while (targets && !found) found = legal_after(b, mk(from, pop_lsb(targets), F_NORMAL));
        if (!found && t == KING) {
            const int ks = us == WHITE ? 4 : 60;
            if (from == ks && (b.castle & (us == WHITE ? (WK | WQ) : (BK | BQ))) && !attacked(b, ks, them)) {
                if ((b.castle & (us == WHITE ? WK : BK)) && !(o & (bit(ks + 1) | bit(ks + 2))) && !attacked(b, ks + 1, them))
                    found = legal_after(b, mk(ks, ks + 2, F_CASTLE));
                if (!found && (b.castle & (us == WHITE ? WQ : BQ)) && !(o & (bit(ks - 1) | bit(ks - 2) | bit(ks - 3))) &&
                    !attacked(b, ks - 1, them))
                    found = legal_after(b, mk(ks, ks - 2, F_CASTLE));
            }
        }
    }
    return __any_sync(0xffffffffu, found);
}

// One warp: pseudo-legal moves (as gen_pseudo), lane j handles piece j of the side to move (castling with the king).
__device__ void piece_moves_warp(const Board& b, const int* plist, int np, Move* out, int* n) {
    const int lane = threadIdx.x & 31;
    const int us = b.stm, them = us ^ 1;
    const u64 o = occ(b), own = b.color[us], enemy = b.color[them];
    const u64 promo_rank = us == WHITE ? RANK_8 : RANK_1;
    for (int j = lane; j < np; j += 32) {
        const int from = plist[j] & 63, c = (plist[j] >> 6) & 1, t = plist[j] >> 7;
        if (c != us) continue;
        Move ms[32];
        int k = 0;
        if (t == PAWN) {
            const int fwd = us == WHITE ? 8 : -8, one = from + fwd;
            if (!(o & bit(one))) {
                if (bit(one) & promo_rank) for (int f = F_PQ; f >= F_PN; --f) ms[k++] = mk(from, one, f);
                else ms[k++] = mk(from, one, F_NORMAL);
                const int r = from >> 3;
                if ((us == WHITE ? r == 1 : r == 6) && !(o & bit(one + fwd))) ms[k++] = mk(from, one + fwd, F_NORMAL);
            }
            const u64 a = pawn_att(from, us);
            for (u64 y = a & enemy; y;) {
                const int to = pop_lsb(y);
                if (bit(to) & promo_rank) for (int f = F_PQ; f >= F_PN; --f) ms[k++] = mk(from, to, f);
                else ms[k++] = mk(from, to, F_NORMAL);
            }
            if (b.ep != NO_SQ && (a & bit(b.ep))) ms[k++] = mk(from, b.ep, F_EP);
        } else {
            for (u64 y = attacks_of(t, us, from, o) & ~own; y;) ms[k++] = mk(from, pop_lsb(y), F_NORMAL);
            if (t == KING) {
                const int ks = us == WHITE ? 4 : 60;
                if (from == ks && (b.castle & (us == WHITE ? (WK | WQ) : (BK | BQ))) && !attacked(b, ks, them)) {
                    if ((b.castle & (us == WHITE ? WK : BK)) && !(o & (bit(ks + 1) | bit(ks + 2))) && !attacked(b, ks + 1, them))
                        ms[k++] = mk(ks, ks + 2, F_CASTLE);
                    if ((b.castle & (us == WHITE ? WQ : BQ)) && !(o & (bit(ks - 1) | bit(ks - 2) | bit(ks - 3))) &&
                        !attacked(b, ks - 1, them))
                        ms[k++] = mk(ks, ks - 2, F_CASTLE);
                }
            }
        }
        const int base = atomicAdd(n, k);
        for (int i = 0; i < k; ++i) out[base + i] = ms[i];
    }
}

__device__ __forceinline__ void eval_leaf(const Tree& T, int bli) {
    const Leaf& L = T.leaves[bli];
    if (!(L.type & 0x100)) return;                             // leaf_kernel handled it
    const int type = L.type & 0xff;
    if (type != L_NEW && type != L_EXPAND) return;
    __shared__ Board b;
    __shared__ int plist[32], np;
    __shared__ int i8[2][MAXI8], psr[2][MAXPSQ], ni8[2], nps[2];
    __shared__ __align__(16) int16_t acc[2][L1];
    __shared__ __align__(16) int8_t l0[L1];
    __shared__ int32_t psq[2], f0[32];
    __shared__ __align__(16) int8_t cat[128];
    __shared__ float desc[DESC];
    __shared__ Move pseudo[MAX_MOVES], moves[MAX_MOVES];
    __shared__ uint8_t legal[MAX_MOVES];
    __shared__ int npseudo, nmoves, value_i;
    __shared__ MoveFeat feats[MAX_MOVES];
    __shared__ float pr[MAX_MOVES];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    __shared__ int vio_s, slot_in, ndi8[2], ndps[2];
    __shared__ Board pb;                                       // the parent's board (incremental update)
    __shared__ int pplist[32], pnp, pni8[2], pnps[2];
    __shared__ int pi8[2][MAXI8], pps[2][MAXPSQ];
    __shared__ int di8[2][MAXI8], dps[2][2 * MAXPSQ];          // differing rows; bit 31 set: remove
    __shared__ int psq8[2][8];
    if (t == 0) {
        b = L.board;
        ni8[0] = ni8[1] = nps[0] = nps[1] = 0; npseudo = 0;
        pni8[0] = pni8[1] = pnps[0] = pnps[1] = 0; ndi8[0] = ndi8[1] = ndps[0] = ndps[1] = 0;
        slot_in = -1;
        if (L.parent >= 0) {
            const int pnode = T.tasks[L.parent].node, ps = T.nodes[pnode].slot;
            if (ps >= 0 && *(volatile int*)&T.slot_owner[ps] == pnode) { slot_in = ps; pb = T.tasks[L.parent].board; }
        }
    }
    __syncthreads();
    if (t < 64) {
        const u64 o = occ(b);
        if (o & bit(t)) {
            const int c = (b.color[BLACK] & bit(t)) ? BLACK : WHITE;
            plist[popcnt(o & (bit(t) - 1))] = t | (c << 6) | (type_on(b, t) << 7);
        }
        if (t == 0) np = popcnt(o);
    } else if (t < 128 && slot_in >= 0) {
        const int sq = t - 64;
        const u64 o = occ(pb);
        if (o & bit(sq)) {
            const int c = (pb.color[BLACK] & bit(sq)) ? BLACK : WHITE;
            pplist[popcnt(o & (bit(sq) - 1))] = sq | (c << 6) | (type_on(pb, sq) << 7);
        }
        if (sq == 0) pnp = popcnt(o);
    }
    __syncthreads();
    // child rows (warps 0, 1; view 0 = white), pseudo-legal moves (warp 2), violent flag (warp 3), parent rows (4, 5)
    if (warp < 2) rows_warp(b, warp, plist, np, i8[warp], &ni8[warp], psr[warp], &nps[warp]);
    else if (warp == 2) piece_moves_warp(b, plist, np, pseudo, &npseudo);
    else if (warp == 3 && lane == 0) vio_s = violent(b);
    else if (warp >= 4 && warp < 6 && slot_in >= 0)
        rows_warp(pb, warp - 4, pplist, pnp, pi8[warp - 4], &pni8[warp - 4], pps[warp - 4], &pnps[warp - 4]);
    __syncthreads();
    for (int k = t; k < npseudo; k += NT) legal[k] = legal_after(b, pseudo[k]);
    // rows that differ between parent and child (bit 31: in the parent only)
    if (slot_in >= 0) {
        const int c0 = ni8[0], c1 = c0 + pni8[0], c2 = c1 + ni8[1], c3 = c2 + pni8[1];
        const int c4 = c3 + nps[0], c5 = c4 + pnps[0], c6 = c5 + nps[1], c7 = c6 + pnps[1];
        for (int k = t; k < c7; k += NT) {
            const int* mine; const int* other; int idx, no, p; bool remove, psq_list;
            if (k < c0)      { p = 0; idx = k;      mine = i8[0];  other = pi8[0]; no = pni8[0]; remove = false; psq_list = false; }
            else if (k < c1) { p = 0; idx = k - c0; mine = pi8[0]; other = i8[0];  no = ni8[0];  remove = true;  psq_list = false; }
            else if (k < c2) { p = 1; idx = k - c1; mine = i8[1];  other = pi8[1]; no = pni8[1]; remove = false; psq_list = false; }
            else if (k < c3) { p = 1; idx = k - c2; mine = pi8[1]; other = i8[1];  no = ni8[1];  remove = true;  psq_list = false; }
            else if (k < c4) { p = 0; idx = k - c3; mine = psr[0]; other = pps[0]; no = pnps[0]; remove = false; psq_list = true; }
            else if (k < c5) { p = 0; idx = k - c4; mine = pps[0]; other = psr[0]; no = nps[0];  remove = true;  psq_list = true; }
            else if (k < c6) { p = 1; idx = k - c5; mine = psr[1]; other = pps[1]; no = pnps[1]; remove = false; psq_list = true; }
            else             { p = 1; idx = k - c6; mine = pps[1]; other = psr[1]; no = nps[1];  remove = true;  psq_list = true; }
            const int r = mine[idx];
            bool found = false;
            for (int j = 0; j < no && !found; ++j) found = other[j] == r;
            if (found) continue;
            const int code = remove ? (r | (int)0x80000000) : r;
            if (psq_list) { const int q = atomicAdd(&ndps[p], 1); if (q < 2 * MAXPSQ) dps[p][q] = code; }
            else { const int q = atomicAdd(&ndi8[p], 1); if (q < MAXI8) di8[p][q] = code; }
        }
    }
    __syncthreads();
    if (t == 0 && slot_in >= 0 && (ndi8[0] > MAXI8 || ndi8[1] > MAXI8 || ndps[0] > 2 * MAXPSQ || ndps[1] > 2 * MAXPSQ))
        slot_in = -1;                                          // too many differences: rebuild
    __syncthreads();
    // legal moves in move-code order (deterministic): rank among the legal ones
    for (int k = t; k < npseudo; k += NT)
        if (legal[k]) {
            int r = 0;
            for (int j = 0; j < npseudo; ++j) r += legal[j] && pseudo[j] < pseudo[k];
            moves[r] = pseudo[k];
        }
    if (t == 0) {
        int n = 0;
        for (int k = 0; k < npseudo; ++k) n += legal[k];
        nmoves = n;
    }
    // accumulators (view 0 = white, 1 = black): the parent's plus the differing rows, or bias plus all rows; both
    // views at once. The parent's slot is checked again afterwards (it may be recycled meanwhile: then rebuild).
    const int bucket = bucket_of(b);
    for (int attempt = 0; attempt < 3; ++attempt) {
        const bool inc = slot_in >= 0;
        if (inc) accumulate(T.slot_acc + (size_t)slot_in * 2 * L1, di8[0], di8[1], ndi8[0], ndi8[1], dps[0], dps[1],
                            ndps[0], ndps[1], acc);
        else accumulate(nullptr, i8[0], i8[1], ni8[0], ni8[1], psr[0], psr[1], nps[0], nps[1], acc);
        // psqt, all 8 buckets (warps 0, 1)
        if (warp < 2) {
            const int p = warp;
            const int* l8 = inc ? di8[p] : i8[p];
            const int* l16 = inc ? dps[p] : psr[p];
            const int c8 = inc ? ndi8[p] : ni8[p], c16 = inc ? ndps[p] : nps[p];
            int sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int j = lane; j < c8 + c16; j += 32) {
                const int code = j < c8 ? l8[j] : l16[j - c8];
                const int sgn = code < 0 ? -1 : 1;
                const int4* row = (const int4*)(W.psqt + (size_t)(code & 0x7fffffff) * 8);
                const int4 x0 = __ldg(row), x1 = __ldg(row + 1);
                sum[0] += sgn * x0.x; sum[1] += sgn * x0.y; sum[2] += sgn * x0.z; sum[3] += sgn * x0.w;
                sum[4] += sgn * x1.x; sum[5] += sgn * x1.y; sum[6] += sgn * x1.z; sum[7] += sgn * x1.w;
            }
#pragma unroll
            for (int q = 0; q < 8; ++q)
                for (int o = 16; o; o >>= 1) sum[q] += __shfl_xor_sync(0xffffffffu, sum[q], o);
            if (lane < 8) psq8[p][lane] = sum[lane] + (inc ? T.slot_psqt[((size_t)slot_in * 2 + p) * 8 + lane] : 0);
        }
        __syncthreads();
        __shared__ int retry;
        if (t == 0) {
            retry = 0;
            if (inc) {
                __threadfence();
                const int pnode = T.tasks[L.parent].node;
                if (*(volatile int*)&T.slot_owner[slot_in] != pnode) { retry = 1; slot_in = -1; }
            }
            if (!retry) atomicAdd(&T.counters[inc ? 10 : 11], 1);
        }
        __syncthreads();
        if (!retry) break;
    }
    if (t < 2) psq[t] = psq8[b.stm ^ t][bucket];               // [0] side to move, [1] the other
    __syncthreads();
    for (int idx = t; idx < L1; idx += NT) {
        const int p = (idx >> 9) ^ b.stm, j = idx & 511;           // side to move's view first
        const int s0 = min(max((int)acc[p][j], 0), 255), s1 = min(max((int)acc[p][j + HALF], 0), 255);
        l0[idx] = (int8_t)((unsigned)(s0 * s1) / 512);
    }
    __syncthreads();
    const bool vio = vio_s;
    const int sb = (vio ? NB : 0) + bucket;
    {
        const int i = t >> 3, part = t & 7;
        const int4* wv = (const int4*)(W.w0 + ((size_t)sb * 32 + i) * L1 + part * 128);
        const int4* xv = (const int4*)(l0 + part * 128);
        int s = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int4 a = __ldg(wv + q), x = xv[q];
            s = __dp4a(a.x, x.x, s); s = __dp4a(a.y, x.y, s); s = __dp4a(a.z, x.z, s); s = __dp4a(a.w, x.w, s);
        }
        s += __shfl_down_sync(0xffffffffu, s, 4, 8);
        s += __shfl_down_sync(0xffffffffu, s, 2, 8);
        s += __shfl_down_sync(0xffffffffu, s, 1, 8);
        if (part == 0) f0[i] = s + W.b0[sb * 32 + i];
    }
    __syncthreads();
    if (warp == 0) {
        const int x = f0[lane];
        cat[lane] = (int8_t)min(127ll, ((long long)x * x) >> 21);
        cat[32 + lane] = (int8_t)min(max(x >> 7, 0), 127);
        __syncwarp();
        int y = W.b1[sb * 32 + lane];
        const int4* w1 = (const int4*)(W.w1 + ((size_t)sb * 32 + lane) * 64);
        const int4* cv = (const int4*)cat;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int4 wq = __ldg(w1 + q), xq = cv[q];
            y = __dp4a(wq.x, xq.x, y); y = __dp4a(wq.y, xq.y, y); y = __dp4a(wq.z, xq.z, y); y = __dp4a(wq.w, xq.w, y);
        }
        __syncwarp();
        cat[64 + lane] = (int8_t)min(127ll, ((long long)y * y) >> 19);
        cat[96 + lane] = (int8_t)min(max(y >> 6, 0), 127);
        __syncwarp();
        const int8_t* w2 = W.w2 + (size_t)sb * 128;
        int z = 0;
        for (int j = lane; j < 128; j += 32) z += (int)w2[j] * cat[j];
        for (int o = 16; o; o >>= 1) z += __shfl_down_sync(0xffffffffu, z, o);
        if (lane == 0) {
            const int fwd = z + W.b2[sb] + (f0[30] - f0[31]);
            const int positional = (int)(((long long)fwd * 600 * 16) / (128 * 64 * 2));
            const int ps = (psq[0] - psq[1]) / 2;
            value_i = ps / 16 + positional / 16;
        }
    }
    __syncthreads();
    Node& nd = T.nodes[L.node];
    const float v = (float)value_i;
    if (nmoves == 0) {                                          // mate or stalemate
        if (t == 0) {
            const float q = in_check(b) ? -1.f : 0.f;
            nd.v = q; T.leaves[bli].value = q;
            __threadfence();
            atomicExch(&nd.state, S_TERMINAL);
            atomicAdd(&T.counters[5], 1);
        }
        return;
    }
    const float q = 2.f * escore(v) - 1.f;
    if (type == L_NEW) {
        if (t == 0) {
            nd.v = q; T.leaves[bli].value = q;
            __threadfence();
            atomicExch(&nd.state, S_VALUED);
            atomicAdd(&T.counters[3], 1);
        }
        return;
    }
    // ---- expansion: move features, descriptor, move head, priors, edges ----
    // store this node's accumulators for its children (ring of slots: invalidate, write, publish)
    {
        __shared__ int ns;
        if (t == 0) {
            ns = (int)(atomicAdd((unsigned*)&T.counters[9], 1u) % (unsigned)T.slot_cap);
            atomicExch(&T.slot_owner[ns], -1);
            __threadfence();
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p)
            *(short4*)(T.slot_acc + ((size_t)ns * 2 + p) * L1 + 4 * t) = *(const short4*)(&acc[p][4 * t]);
        if (t < 16) T.slot_psqt[(size_t)ns * 16 + t] = psq8[t >> 3][t & 7];
        if (t < 2) T.slot_nrows[(size_t)ns * 2 + t] = -1;      // rows not kept: children rebuild
        __threadfence();
        __syncthreads();
        if (t == 0) { nd.slot = ns; atomicExch(&T.slot_owner[ns], L.node); }
    }
    const int nm = nmoves;
    for (int k = t; k < nm; k += NT) feats[k] = move_feat(b, moves[k]);
    {
        const int o = t >> 2, part = t & 3;
        const int4* wv = (const int4*)(W.waT + (size_t)o * L1 + part * 256);
        const int4* xv = (const int4*)(l0 + part * 256);
        int s = 0;
#pragma unroll 4
        for (int qq = 0; qq < 16; ++qq) {
            const int4 a = __ldg(wv + qq), x = xv[qq];
            s = __dp4a(a.x, x.x, s); s = __dp4a(a.y, x.y, s); s = __dp4a(a.z, x.z, s); s = __dp4a(a.w, x.w, s);
        }
        s += __shfl_down_sync(0xffffffffu, s, 2, 4);
        s += __shfl_down_sync(0xffffffffu, s, 1, 4);
        if (part == 0) desc[128 + o] = fminf(fmaxf(s * (1.0f / 8192.0f) + W.ba[o], 0.0f), 1.0f);
        if (t < 128) desc[t] = cat[t] * (1.0f / 128.0f);
    }
    __syncthreads();
    const int h = bucket + 8 * (int)vio;
    for (int m = warp; m < nm; m += NT / 32) {
        const MoveFeat mv = feats[m];
        const float* ef = W.ef + (mv.piece * 64 + mv.frm) * DESC;
        const float* et = W.et + (mv.piece * 64 + mv.to) * DESC;
        const float* ec = W.ec + (mv.cap * 64 + mv.to) * DESC;
        const float* ep = W.ep + mv.promo * DESC;
        const float* ev = W.ev + mv.cvio * DESC;
        float z[K2] = {0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int e = 0; e < DESC / 32; ++e) {
            const int i = e * 32 + lane;
            float x = desc[i] + __ldg(ef + i) + __ldg(et + i) + __ldg(ep + i) + __ldg(ev + i);
            if (mv.cap) x += __ldg(ec + i);
            x = fminf(fmaxf(x, 0.0f), 1.0f);
            const float* w1 = W.hw1 + ((size_t)h * DESC + i) * K2;
#pragma unroll
            for (int kk = 0; kk < K2; ++kk) z[kk] += x * __ldg(w1 + kk);
        }
#pragma unroll
        for (int kk = 0; kk < K2; ++kk)
            for (int o = 16; o; o >>= 1) z[kk] += __shfl_down_sync(0xffffffffu, z[kk], o);
        if (lane == 0) {
            float d = W.hb2[h];
#pragma unroll
            for (int kk = 0; kk < K2; ++kk) d += fminf(fmaxf(z[kk] + W.hb1[h * K2 + kk], 0.0f), 1.0f) * W.hw2[h * K2 + kk];
            const float s = fminf(fmaxf(escore(v + d * 600.0f), 1e-6f), 1.0f - 1e-6f);
            pr[m] = __logf(s / (1.0f - s)) / T.p.policy_temp;
        }
    }
    __syncthreads();
    __shared__ float pmax, psum;
    __shared__ int e0;
    if (t == 0) {
        float mx = -1e30f;
        for (int k = 0; k < nm; ++k) mx = fmaxf(mx, pr[k]);
        float sum = 0;
        for (int k = 0; k < nm; ++k) sum += __expf(pr[k] - mx);
        pmax = mx; psum = sum;
        e0 = atomicAdd(&T.counters[1], nm);
    }
    __syncthreads();
    if (e0 + nm > T.edge_cap) {                                 // edge pool full: leave it valued
        if (t == 0) { nd.v = q; T.leaves[bli].value = q; __threadfence(); atomicExch(&nd.state, S_VALUED); }
        return;
    }
    for (int k = t; k < nm; k += NT) {
        const float pk = __expf(pr[k] - pmax) / psum;
        int rank = 0;
        for (int j = 0; j < nm; ++j) rank += pr[j] > pr[k] || (pr[j] == pr[k] && j < k);
        T.e_move[e0 + rank] = moves[k];
        T.e_p[e0 + rank] = pk;
        T.e_child[e0 + rank] = -1;
    }
    if (t == 0) {
        nd.v = q; nd.edge0 = e0; nd.nedges = nm;
        T.leaves[bli].value = q;
        __threadfence();
        atomicExch(&nd.state, S_EXPANDED);
        atomicAdd(&T.counters[4], 1);
    }
}

// Leaves whose row lists overflow the phase kernels' buffers (rare): one block each.
__global__ void __launch_bounds__(NT, 4) eval_kernel(Tree T) {
    for (int i = blockIdx.x; i < T.wc[4]; i += gridDim.x) { eval_leaf(T, T.big_list[i]); __syncthreads(); }
}

}  // namespace
}  // namespace gs
