// PlentyChess j1 net (table + 16 heads + per-move side net), CPU inference with AVX2.
// File format: export_net.py ("PSN1"), the same as psearch.cpp. Integer parts (accumulators, pairwise product, the
// first head layer) are exact copies of psearch's arithmetic; the small float layers differ only in summation order.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "lib/binpack.h"

using namespace chess;

constexpr int L1 = 1792, HALF = 896, NF = 12 * 768, NH = 16, ENC = 112, G = 16, GI = 18;
constexpr float SCALE1 = 1024.0f / (362.0f * 362.0f);
constexpr float IN_OFFSET = 285.2706341467852f, IN_SCALING = 295.6539508488627f;

static const int LAYOUT[64] = {0, 1, 2, 3, 3, 2, 1, 0, 4, 5, 6, 7, 7, 6, 5, 4, 8, 8, 9, 9, 9, 9, 8, 8,
                               10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
                               11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11};
static const int VAL[6] = {1, 3, 3, 5, 9, 100};

template <class T> static T* aalloc(size_t n) {
    size_t bytes = (n * sizeof(T) + 63) / 64 * 64;
    T* p = (T*)std::aligned_alloc(64, bytes);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}

struct Net {
    int16_t* tw = nullptr;                 // [NF][L1]
    int16_t* tb = nullptr;                 // [L1]
    int16_t* w1p = nullptr;                // [NH][HALF pairs][16 outputs][2]: int16 pairs for madd
    int8_t* w1q = nullptr;                 // [NH][L1/4 chunks][16 outputs][4]: int8 quads for maddubs
    bool quads = false;                    // maddubs cannot saturate with these weights (255 (|wa| + |wb|) < 2^15)
    float hb1[NH][16], hw2[NH][32][32], hb2[NH][32], hw3[NH][64], hb3[NH];
    float* gt = nullptr;                   // [NH][2 views][NF][16]: side-net layer 1 folded with the move table F
    float sp[NH][G][4][2];                 // side-net layer 1, position inputs (already / 64)
    float sb1[NH][32], su1[NH][32], sw2[NH][2][G][4], sb2[NH][8], sw3[NH][8], sb3[NH];
};

inline Net NET;

inline bool load_net(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    bool ok = true;
    auto rd = [&](void* p, size_t bytes) { if (ok && fread(p, 1, bytes, f) != bytes) ok = false; };
    char magic[4];
    rd(magic, 4);
    if (!ok || memcmp(magic, "PSN1", 4)) { fprintf(stderr, "bad net file %s\n", path); fclose(f); return false; }
    Net& n = NET;
    n.tw = aalloc<int16_t>((size_t)NF * L1); rd(n.tw, (size_t)NF * L1 * 2);
    n.tb = aalloc<int16_t>(L1); rd(n.tb, L1 * 2);
    int8_t* hw1 = (int8_t*)malloc((size_t)NH * L1 * 16); rd(hw1, (size_t)NH * L1 * 16);
    rd(n.hb1, sizeof n.hb1); rd(n.hw2, sizeof n.hw2); rd(n.hb2, sizeof n.hb2); rd(n.hw3, sizeof n.hw3); rd(n.hb3, sizeof n.hb3);
    float* F = (float*)malloc((size_t)2 * NF * ENC * 4); rd(F, (size_t)2 * NF * ENC * 4);
    static int8_t sw1[NH][G][GI][2];
    rd(sw1, sizeof sw1); rd(n.sb1, sizeof n.sb1); rd(n.su1, sizeof n.su1); rd(n.sw2, sizeof n.sw2);
    rd(n.sb2, sizeof n.sb2); rd(n.sw3, sizeof n.sw3); rd(n.sb3, sizeof n.sb3);
    if (ok && fgetc(f) != EOF) { fprintf(stderr, "trailing bytes in %s\n", path); ok = false; }
    fclose(f);
    if (!ok) { fprintf(stderr, "short net file %s\n", path); return false; }
    n.w1p = aalloc<int16_t>((size_t)NH * HALF * 32);
    for (int h = 0; h < NH; ++h)
        for (int j = 0; j < HALF; ++j)
            for (int o = 0; o < 16; ++o)
                for (int t = 0; t < 2; ++t)
                    n.w1p[((size_t)h * HALF + j) * 32 + o * 2 + t] = hw1[((size_t)h * L1 + 2 * j + t) * 16 + o];
    n.w1q = aalloc<int8_t>((size_t)NH * L1 * 16);
    int worst = 0;
    for (int h = 0; h < NH; ++h)
        for (int c = 0; c < L1 / 4; ++c)
            for (int o = 0; o < 16; ++o)
                for (int t = 0; t < 4; ++t) {
                    const int8_t w = hw1[((size_t)h * L1 + 4 * c + t) * 16 + o];
                    n.w1q[(((size_t)h * (L1 / 4) + c) * 16 + o) * 4 + t] = w;
                    if (t % 2 == 1) worst = std::max(worst, 255 * (std::abs((int)w) + std::abs((int)hw1[((size_t)h * L1 + 4 * c + t - 1) * 16 + o])));
                }
    n.quads = worst <= 32767 && !getenv("PLENTY_NO_QUADS");
    // group g (0..15) reads move inputs mf[14g .. 14g+13]; groups 0-7 lie in view 0 (mover), 8-15 in view 1
    n.gt = aalloc<float>((size_t)NH * 2 * NF * 16);
    for (int h = 0; h < NH; ++h)
        for (int v = 0; v < 2; ++v)
            for (int fe = 0; fe < NF; ++fe) {
                const float* row = F + ((size_t)v * NF + fe) * ENC;
                float* out = n.gt + (((size_t)h * 2 + v) * NF + fe) * 16;
                for (int jj = 0; jj < 16; ++jj) {
                    const int g = 8 * v + jj / 2, o = jj % 2;
                    float z = 0;
                    for (int i = 0; i < 14; ++i) z += row[14 * g + i - ENC * v] * (sw1[h][g][4 + i][o] / 64.0f);
                    out[jj] = z;
                }
            }
    for (int h = 0; h < NH; ++h)
        for (int g = 0; g < G; ++g)
            for (int i = 0; i < 4; ++i)
                for (int o = 0; o < 2; ++o) n.sp[h][g][i][o] = sw1[h][g][i][o] / 64.0f;
    free(hw1);
    free(F);
    return true;
}

inline float expected_score(float v) {
    auto sg = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    return 0.5f * (1.0f + sg((v - IN_OFFSET) / IN_SCALING) - sg((-v - IN_OFFSET) / IN_SCALING));
}

inline float logit(float p) {
    p = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(p / (1.0f - p));
}

// ---- features ---------------------------------------------------------------------------------------------------

struct Enc { int c, bucket; bool mirror; };      // c: 0 white's view, 1 black's
inline bool same(const Enc& a, const Enc& b) { return a.bucket == b.bucket && a.mirror == b.mirror; }

inline Enc enc_of(const Position& pos, int c) {
    const int ksq = ordinal(pos.kingSquare(c == 0 ? Color::White : Color::Black));
    return {c, LAYOUT[ksq ^ (56 * c)], (ksq & 7) >= 4};
}

inline int feature(const Enc& e, Piece pc, int sq) {
    if (e.mirror) sq ^= 7;
    const int rel = sq ^ (56 * e.c);
    const int pt = ordinal(pc.type());
    const bool own = (pc.color() == Color::White) == (e.c == 0);
    return e.bucket * 768 + (own ? 64 * pt : 64 * (pt + 6)) + rel;
}

inline int feats(const Position& pos, const Enc& e, int* out) {
    int n = 0;
    for (Square sq : pos.piecesBB()) out[n++] = feature(e, pos.pieceAt(sq), ordinal(sq));
    return n;
}

inline const Piece* all_pieces() {
    static const Piece P[12] = {
        Piece(PieceType::Pawn, Color::White), Piece(PieceType::Knight, Color::White), Piece(PieceType::Bishop, Color::White),
        Piece(PieceType::Rook, Color::White), Piece(PieceType::Queen, Color::White), Piece(PieceType::King, Color::White),
        Piece(PieceType::Pawn, Color::Black), Piece(PieceType::Knight, Color::Black), Piece(PieceType::Bishop, Color::Black),
        Piece(PieceType::Rook, Color::Black), Piece(PieceType::Queen, Color::Black), Piece(PieceType::King, Color::Black)};
    return P;
}

// rows added and removed going from position a to position b, in encoding e (any distance; returns false if > max)
inline bool delta(const Position& a, const Position& b, const Enc& e, int* add, int& na, int* rem, int& nr, int max) {
    na = nr = 0;
    const Piece* P = all_pieces();
    for (int k = 0; k < 12; ++k) {
        const Bitboard ba = a.piecesBB(P[k]), bb = b.piecesBB(P[k]);
        if (ba == bb) continue;
        for (Square sq : (bb & ~ba)) { if (na >= max) return false; add[na++] = feature(e, P[k], ordinal(sq)); }
        for (Square sq : (ba & ~bb)) { if (nr >= max) return false; rem[nr++] = feature(e, P[k], ordinal(sq)); }
    }
    return true;
}

inline std::uint8_t avail_flags_ref(const Position& pos) {
    const Color stm = pos.sideToMove();
    std::uint8_t f = 0;
    for (Square sq : pos.piecesBB(!stm)) {
        const Piece victim = pos.pieceAt(sq);
        if (victim.type() == PieceType::King) continue;
        const Bitboard att = pos.attackers(sq, stm);
        if (!att.any()) continue;
        const bool defended = pos.isSquareAttacked(sq, !stm);
        for (Square a : att) {
            if (!defended || VAL[ordinal(victim.type())] >= VAL[ordinal(pos.pieceAt(a).type())]) { f |= 8; break; }
        }
        if (f & 8) break;
    }
    const Piece pawn(PieceType::Pawn, stm);
    const int r7 = stm == Color::White ? 6 : 1, dir = stm == Color::White ? 8 : -8;
    for (Square sq : pos.piecesBB(pawn)) {
        const int s = ordinal(sq);
        if (s / 8 != r7) continue;
        const int to = s + dir;
        if (pos.pieceAt(Square(to)) == Piece::none()) { f |= 16; break; }
        for (int df : {-1, 1}) {
            const int file = (s & 7) + df;
            if (file < 0 || file > 7) continue;
            const Piece t = pos.pieceAt(Square(to + df));
            if (t != Piece::none() && t.color() != stm) { f |= 16; break; }
        }
        if (f & 16) break;
    }
    return f;
}

inline bool violent_ref(const Position& pos) { return pos.isCheck() || (avail_flags_ref(pos) & (8 | 16)); }

// the same flags from attack sets: a capture of a non-king piece that is undefended or worth at least its attacker,
// or a promotion (push or capture) available to the side to move; exact (attackers/isSquareAttacked are attack sets)
inline Bitboard attacks_of(const Position& pos, Color c, Bitboard* by_type) {
    const Bitboard occ = pos.piecesBB();
    Bitboard all = Bitboard::none();
    const Bitboard pa = bb::pawnAttacks(pos.piecesBB(Piece(PieceType::Pawn, c)), c);
    Bitboard na = Bitboard::none(), ba = Bitboard::none(), ra = Bitboard::none(), qa = Bitboard::none();
    for (Square sq : pos.piecesBB(Piece(PieceType::Knight, c))) na |= bb::pseudoAttacks<PieceType::Knight>(sq);
    for (Square sq : pos.piecesBB(Piece(PieceType::Bishop, c))) ba |= bb::attacks<PieceType::Bishop>(sq, occ);
    for (Square sq : pos.piecesBB(Piece(PieceType::Rook, c))) ra |= bb::attacks<PieceType::Rook>(sq, occ);
    for (Square sq : pos.piecesBB(Piece(PieceType::Queen, c))) qa |= bb::attacks<PieceType::Queen>(sq, occ);
    const Bitboard ka = bb::pseudoAttacks<PieceType::King>(pos.kingSquare(c));
    if (by_type) { by_type[0] = pa; by_type[1] = na; by_type[2] = ba; by_type[3] = ra; by_type[4] = qa; by_type[5] = ka; }
    all = pa | na | ba | ra | qa | ka;
    return all;
}

inline bool capture_flag(const Position& pos) {
    const Color stm = pos.sideToMove(), opp = !stm;
    const Bitboard victims = pos.piecesBB(opp) & ~pos.piecesBB(Piece(PieceType::King, opp));
    Bitboard A[6];
    const Bitboard mine = attacks_of(pos, stm, A);
    const Bitboard hit = victims & mine;
    if (!hit.any()) return false;
    const Bitboard vp = pos.piecesBB(Piece(PieceType::Pawn, opp)), vn = pos.piecesBB(Piece(PieceType::Knight, opp)),
                   vb = pos.piecesBB(Piece(PieceType::Bishop, opp)), vr = pos.piecesBB(Piece(PieceType::Rook, opp)),
                   vq = pos.piecesBB(Piece(PieceType::Queen, opp));
    const Bitboard le3 = A[0] | A[1] | A[2], le5 = le3 | A[3], le9 = le5 | A[4];
    if ((vp & A[0]).any() || ((vn | vb) & le3).any() || (vr & le5).any() || (vq & le9).any()) return true;
    return (hit & ~attacks_of(pos, opp, nullptr)).any();     // an attacked piece that nobody defends
}

inline bool promo_flag(const Position& pos) {
    const Color stm = pos.sideToMove();
    const Piece pawn(PieceType::Pawn, stm);
    const int r7 = stm == Color::White ? 6 : 1, dir = stm == Color::White ? 8 : -8;
    for (Square sq : pos.piecesBB(pawn)) {
        const int s = ordinal(sq);
        if (s / 8 != r7) continue;
        const int to = s + dir;
        if (pos.pieceAt(Square(to)) == Piece::none()) return true;
        for (int df : {-1, 1}) {
            const int file = (s & 7) + df;
            if (file < 0 || file > 7) continue;
            const Piece t = pos.pieceAt(Square(to + df));
            if (t != Piece::none() && t.color() != stm) return true;
        }
    }
    return false;
}

inline bool violent(const Position& pos) { return pos.isCheck() || promo_flag(pos) || capture_flag(pos); }
inline int head_of(const Position& pos) { return (pos.piecesBB().count() - 2) / 4 + 8 * (violent(pos) ? 1 : 0); }

// rows added and removed by move m at position pos (before the move), in encoding e: at most 2 added, 2 removed
inline void move_delta(const Position& pos, Move m, const Enc& e, int* add, int& na, int* rem, int& nr) {
    const int from = ordinal(m.from), to = ordinal(m.to);
    const Piece pc = pos.pieceAt(m.from);
    na = nr = 0;
    if (m.type == MoveType::Castle) {                    // king "captures" its own rook
        const int rank = from & ~7;
        const bool kside = to > from;
        rem[nr++] = feature(e, pc, from);
        rem[nr++] = feature(e, pos.pieceAt(m.to), to);
        add[na++] = feature(e, pc, rank + (kside ? 6 : 2));
        add[na++] = feature(e, pos.pieceAt(m.to), rank + (kside ? 5 : 3));
        return;
    }
    rem[nr++] = feature(e, pc, from);
    add[na++] = feature(e, m.type == MoveType::Promotion ? m.promotedPiece : pc, to);
    if (m.type == MoveType::EnPassant) {
        const int cap = (from & ~7) | (to & 7);
        rem[nr++] = feature(e, pos.pieceAt(Square(cap)), cap);
    } else {
        const Piece victim = pos.pieceAt(m.to);
        if (victim != Piece::none()) rem[nr++] = feature(e, victim, to);
    }
}

// ---- accumulators (AVX2) ------------------------------------------------------------------------------------------

struct alignas(64) Acc { int16_t v[2][L1]; Enc enc[2]; };   // view 0 = white, 1 = black

// out = in + sum(rows add) - sum(rows rem), 256 lanes at a time in registers (L1 = 7 x 256)
inline void acc_update(int16_t* out, const int16_t* in, const int* add, int na, const int* rem, int nr) {
    for (int base = 0; base < L1; base += 256) {
        __m256i r[16];
        for (int k = 0; k < 16; ++k) r[k] = _mm256_load_si256((const __m256i*)(in + base + 16 * k));
        for (int a = 0; a < na; ++a) {
            const int16_t* row = NET.tw + (size_t)add[a] * L1 + base;
            for (int k = 0; k < 16; ++k) r[k] = _mm256_add_epi16(r[k], _mm256_load_si256((const __m256i*)(row + 16 * k)));
        }
        for (int a = 0; a < nr; ++a) {
            const int16_t* row = NET.tw + (size_t)rem[a] * L1 + base;
            for (int k = 0; k < 16; ++k) r[k] = _mm256_sub_epi16(r[k], _mm256_load_si256((const __m256i*)(row + 16 * k)));
        }
        for (int k = 0; k < 16; ++k) _mm256_store_si256((__m256i*)(out + base + 16 * k), r[k]);
    }
}

inline void refresh_view(const Position& pos, Acc& a, int c) {
    a.enc[c] = enc_of(pos, c);
    int fs[32];
    const int n = feats(pos, a.enc[c], fs);
    acc_update(a.v[c], NET.tb, fs, n, nullptr, 0);
}

// acc of `pos` from the accumulator `from` of position `fpos` (an ancestor): row changes per view, or a rebuild
// when that view's king bucket or mirroring differs (or too many rows changed)
inline void acc_from(const Position& fpos, const Acc& from, const Position& pos, Acc& out) {
    for (int c = 0; c < 2; ++c) {
        const Enc e = enc_of(pos, c);
        int add[16], rem[16], na, nr;
        if (same(e, from.enc[c]) && delta(fpos, pos, e, add, na, rem, nr, 16) && na + nr <= 16) {
            acc_update(out.v[c], from.v[c], add, na, rem, nr);
            out.enc[c] = e;
        } else refresh_view(pos, out, c);
    }
}

inline void acc_full(const Position& pos, Acc& out) { refresh_view(pos, out, 0); refresh_view(pos, out, 1); }

// ---- eval ---------------------------------------------------------------------------------------------------------

// value (network units) of a position from its accumulator; a (optional, 64 floats) gets the head's a1, a2
inline float evaluate(const Acc& acc, int stm, int head, float* a = nullptr) {
    alignas(64) uint8_t h[L1];
    const __m256i zero = _mm256_setzero_si256(), cap = _mm256_set1_epi16(362);
    for (int p = 0; p < 2; ++p) {
        const int16_t* v = acc.v[p == 0 ? stm : 1 - stm];
        for (int i = 0; i < HALF; i += 32) {
            __m256i x0 = _mm256_load_si256((const __m256i*)(v + i)), x1 = _mm256_load_si256((const __m256i*)(v + i + 16));
            __m256i y0 = _mm256_load_si256((const __m256i*)(v + HALF + i)), y1 = _mm256_load_si256((const __m256i*)(v + HALF + i + 16));
            x0 = _mm256_slli_epi16(_mm256_min_epi16(_mm256_max_epi16(x0, zero), cap), 6);
            x1 = _mm256_slli_epi16(_mm256_min_epi16(_mm256_max_epi16(x1, zero), cap), 6);
            y0 = _mm256_min_epi16(y0, cap);
            y1 = _mm256_min_epi16(y1, cap);
            const __m256i z0 = _mm256_max_epi16(_mm256_mulhi_epi16(x0, y0), zero);   // (x*64*y) >> 16, <= 0 -> 0
            const __m256i z1 = _mm256_max_epi16(_mm256_mulhi_epi16(x1, y1), zero);
            const __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(z0, z1), 0xD8);  // saturates at 255
            _mm256_store_si256((__m256i*)(h + p * HALF + i), pk);
        }
    }
    // first head layer, exact int32 sums. Quads: sparse over nonzero groups of 4 inputs, maddubs (u8 x i8 -> pairs of
    // int16, exact since the weights cannot saturate it) then madd with ones (-> int32). Else int16 pairs with madd.
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
    if (NET.quads) {
        const int8_t* W = NET.w1q + (size_t)head * L1 * 16;
        const __m256i ones = _mm256_set1_epi16(1);
        for (int base = 0; base < L1; base += 32) {
            const __m256i x = _mm256_load_si256((const __m256i*)(h + base));
            uint32_t m = ~(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x, zero))) & 0xffu;
            while (m) {
                const int c = base / 4 + __builtin_ctz(m);
                m &= m - 1;
                int32_t q;
                memcpy(&q, h + 4 * c, 4);
                const __m256i hv = _mm256_set1_epi32(q);
                const int8_t* w = W + (size_t)c * 64;
                const __m256i p0 = _mm256_maddubs_epi16(hv, _mm256_load_si256((const __m256i*)w));
                const __m256i p1 = _mm256_maddubs_epi16(hv, _mm256_load_si256((const __m256i*)(w + 32)));
                if (c & 1) {
                    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(p0, ones));
                    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(p1, ones));
                } else {
                    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(p0, ones));
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p1, ones));
                }
            }
        }
    } else {
    const int16_t* W = NET.w1p + (size_t)head * HALF * 32;
    for (int base = 0; base < L1; base += 32) {
        const __m256i x = _mm256_load_si256((const __m256i*)(h + base));
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(x, zero)) & 0x55555555u;
        while (m) {
            const int b = __builtin_ctz(m);
            m &= m - 1;
            const int j = (base + b) / 2;               // pair index: inputs 2j, 2j+1
            const __m256i hv = _mm256_set1_epi32((int)h[2 * j] | ((int)h[2 * j + 1] << 16));
            const int16_t* w = W + (size_t)j * 32;
            if (j & 1) {
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(hv, _mm256_load_si256((const __m256i*)w)));
                s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(hv, _mm256_load_si256((const __m256i*)(w + 16))));
            } else {
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(hv, _mm256_load_si256((const __m256i*)w)));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(hv, _mm256_load_si256((const __m256i*)(w + 16))));
            }
        }
    }
    }
    alignas(32) int32_t s[16];
    _mm256_store_si256((__m256i*)s, _mm256_add_epi32(s0, s2));
    _mm256_store_si256((__m256i*)(s + 8), _mm256_add_epi32(s1, s3));
    float buf[64];
    float* A = a ? a : buf;
    float* a1 = A;
    for (int o = 0; o < 16; ++o) {
        const float z = s[o] / 64.0f * SCALE1 + NET.hb1[head][o];
        a1[o] = std::clamp(z, 0.0f, 1.0f);
        a1[16 + o] = std::min(z * z, 1.0f);
    }
    float* a2 = A + 32;
    float z2[32];
    for (int o = 0; o < 32; ++o) z2[o] = NET.hb2[head][o];
    for (int i = 0; i < 32; ++i)
        for (int o = 0; o < 32; ++o) z2[o] += a1[i] * NET.hw2[head][i][o];
    for (int o = 0; o < 32; ++o) { const float z = std::clamp(z2[o], 0.0f, 1.0f); a2[o] = z * z; }
    float v = NET.hb3[head];
    for (int i = 0; i < 32; ++i) v += a2[i] * NET.hw3[head][i] + a1[i] * NET.hw3[head][32 + i];
    return v * 287.0f;
}

// ---- side net -----------------------------------------------------------------------------------------------------

// per expansion: the position part of layer 1 (bias included), from the parent's a1, a2
inline void side_pos(const float* a, int head, float* zpos) {
    for (int g = 0; g < G; ++g)
        for (int o = 0; o < 2; ++o) {
            float z = 0;
            for (int i = 0; i < 4; ++i) z += a[4 * g + i] * NET.sp[head][g][i][o];
            zpos[2 * g + o] = z + NET.sb1[head][2 * g + o];
        }
}

// d for one move: rows added/removed per view (view 0 = the mover's, in the parent's encodings)
inline float side_d(const float* zpos, int head, bool bit, const int* add0, int na0, const int* rem0, int nr0,
                    const int* add1, int na1, const int* rem1, int nr1) {
    float h1[32];
    for (int j = 0; j < 32; ++j) h1[j] = zpos[j] + (bit ? NET.su1[head][j] : 0.0f);
    const float* gt0 = NET.gt + ((size_t)head * 2 + 0) * NF * 16;
    const float* gt1 = NET.gt + ((size_t)head * 2 + 1) * NF * 16;
    for (int k = 0; k < na0; ++k) { const float* r = gt0 + (size_t)add0[k] * 16; for (int j = 0; j < 16; ++j) h1[j] += r[j]; }
    for (int k = 0; k < nr0; ++k) { const float* r = gt0 + (size_t)rem0[k] * 16; for (int j = 0; j < 16; ++j) h1[j] -= r[j]; }
    for (int k = 0; k < na1; ++k) { const float* r = gt1 + (size_t)add1[k] * 16; for (int j = 0; j < 16; ++j) h1[16 + j] += r[j]; }
    for (int k = 0; k < nr1; ++k) { const float* r = gt1 + (size_t)rem1[k] * 16; for (int j = 0; j < 16; ++j) h1[16 + j] -= r[j]; }
    for (int j = 0; j < 32; ++j) h1[j] = std::clamp(h1[j], 0.0f, 1.0f);
    float d = NET.sb3[head];
    for (int k = 0; k < 2; ++k)
        for (int o = 0; o < 4; ++o) {
            float z = NET.sb2[head][k * 4 + o];
            for (int g = 0; g < G; ++g) z += h1[g * 2 + k] * NET.sw2[head][k][g][o];
            d += std::clamp(z, 0.0f, 1.0f) * NET.sw3[head][k * 4 + o];
        }
    return d * 287.0f;
}
