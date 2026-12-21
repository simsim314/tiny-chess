// Chess on the GPU (also compiles for the host): bitboards, slider attacks by hyperbola quintessence with a 64-bit
// bit reverse, legal moves (pseudo-legal + king-safety filter), make move, Zobrist keys.
//
// Squares a1 = 0 .. h8 = 63. Move (16 bits): from | to << 6 | flag << 12; flag 0 normal, 1..4 promotion to
// N B R Q, 5 en passant, 6 castling (to = the king's destination, g1/c1/g8/c8).
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace gc {

typedef uint64_t u64;
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum { WHITE, BLACK };
enum { F_NORMAL = 0, F_PN = 1, F_PB = 2, F_PR = 3, F_PQ = 4, F_EP = 5, F_CASTLE = 6 };
enum { WK = 1, WQ = 2, BK = 4, BQ = 8 };
constexpr int NO_SQ = 64;
constexpr int MAX_MOVES = 256;

struct Board {
    u64 color[2];
    u64 type[6];
    u64 key;
    uint8_t stm, castle, ep, rule50;    // ep: the en-passant target square or NO_SQ (set after any double push)
};

typedef uint16_t Move;
HD int mfrom(Move m) { return m & 63; }
HD int mto(Move m) { return (m >> 6) & 63; }
HD int mflag(Move m) { return m >> 12; }
HD Move mk(int from, int to, int flag) { return (Move)(from | (to << 6) | (flag << 12)); }

HD u64 bit(int sq) { return 1ULL << sq; }
HD int lsb(u64 b) {
#ifdef __CUDA_ARCH__
    return __ffsll((long long)b) - 1;
#else
    return __builtin_ctzll(b);
#endif
}
HD int popcnt(u64 b) {
#ifdef __CUDA_ARCH__
    return __popcll(b);
#else
    return __builtin_popcountll(b);
#endif
}
HD u64 brev(u64 b) {
#ifdef __CUDA_ARCH__
    return __brevll(b);
#else
    b = ((b >> 1) & 0x5555555555555555ULL) | ((b & 0x5555555555555555ULL) << 1);
    b = ((b >> 2) & 0x3333333333333333ULL) | ((b & 0x3333333333333333ULL) << 2);
    b = ((b >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((b & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return __builtin_bswap64(b);
#endif
}
HD int pop_lsb(u64& b) { const int s = lsb(b); b &= b - 1; return s; }

constexpr u64 FILE_A = 0x0101010101010101ULL, FILE_H = FILE_A << 7;
constexpr u64 RANK_1 = 0xFFULL, RANK_8 = RANK_1 << 56;

HD u64 line_attacks(u64 occ, int sq, u64 mask) {    // mask excludes sq
    u64 fwd = occ & mask, rev = brev(fwd);
    fwd -= bit(sq);
    rev -= brev(bit(sq));
    return (fwd ^ brev(rev)) & mask;
}
HD u64 file_mask(int sq) { return (FILE_A << (sq & 7)) ^ bit(sq); }
HD u64 rank_mask(int sq) { return (RANK_1 << (sq & 56)) ^ bit(sq); }
HD u64 diag_mask(int sq) {
    const int d = (sq & 7) - (sq >> 3);
    const u64 m = 0x8040201008040201ULL;
    return (d >= 0 ? m >> (8 * d) : m << (-8 * d)) ^ bit(sq);
}
HD u64 anti_mask(int sq) {
    const int d = 7 - (sq & 7) - (sq >> 3);
    const u64 m = 0x0102040810204080ULL;
    return (d >= 0 ? m >> (8 * d) : m << (-8 * d)) ^ bit(sq);
}
HD u64 bishop_att(int sq, u64 occ) { return line_attacks(occ, sq, diag_mask(sq)) | line_attacks(occ, sq, anti_mask(sq)); }
HD u64 rook_att(int sq, u64 occ) { return line_attacks(occ, sq, file_mask(sq)) | line_attacks(occ, sq, rank_mask(sq)); }
HD u64 knight_att(int sq) {
    const u64 b = bit(sq);
    const u64 l1 = (b >> 1) & ~FILE_H, l2 = (b >> 2) & ~(FILE_H | (FILE_H >> 1));
    const u64 r1 = (b << 1) & ~FILE_A, r2 = (b << 2) & ~(FILE_A | (FILE_A << 1));
    const u64 h1 = l1 | r1, h2 = l2 | r2;
    return (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
}
HD u64 king_att(int sq) {
    u64 b = bit(sq);
    b |= ((b << 1) & ~FILE_A) | ((b >> 1) & ~FILE_H);
    return (b | (b << 8) | (b >> 8)) ^ bit(sq);
}
HD u64 pawn_att_bb(u64 pawns, int color) {           // squares attacked by these pawns
    return color == WHITE ? ((pawns << 7) & ~FILE_H) | ((pawns << 9) & ~FILE_A)
                          : ((pawns >> 9) & ~FILE_H) | ((pawns >> 7) & ~FILE_A);
}
HD u64 pawn_att(int sq, int color) { return pawn_att_bb(bit(sq), color); }

HD u64 occ(const Board& b) { return b.color[0] | b.color[1]; }
// Board arrays by a runtime color / type through unrolled selects (registers, not local memory, on the device)
HD u64 colr(const Board& b, int c) { return c ? b.color[1] : b.color[0]; }
HD u64 typr(const Board& b, int t) {
    u64 r = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int i = 0; i < 6; ++i) r |= i == t ? b.type[i] : 0ull;
    return r;
}
HD void xor_color(Board& b, int c, u64 m) { b.color[0] ^= c ? 0ull : m; b.color[1] ^= c ? m : 0ull; }
HD void xor_type(Board& b, int t, u64 m) {
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int i = 0; i < 6; ++i) b.type[i] ^= i == t ? m : 0ull;
}
HD u64 pieces(const Board& b, int color, int t) { return colr(b, color) & typr(b, t); }
HD int piece_on(const Board& b, int sq) {           // type or -1
    const u64 m = bit(sq);
    for (int t = 0; t < 6; ++t)
        if (b.type[t] & m) return t;
    return -1;
}
// Type of the piece on an occupied square (0 if the square is empty): no out-of-range values for indexing.
HD int type_on(const Board& b, int sq) {
    const u64 m = bit(sq);
    return ((b.type[KNIGHT] & m) ? 1 : 0) + ((b.type[BISHOP] & m) ? 2 : 0) + ((b.type[ROOK] & m) ? 3 : 0) +
           ((b.type[QUEEN] & m) ? 4 : 0) + ((b.type[KING] & m) ? 5 : 0);
}
HD int king_sq(const Board& b, int color) { return lsb(pieces(b, color, KING)); }

HD u64 attackers(const Board& b, int sq, int by, u64 o) {
    return (pawn_att(sq, by ^ 1) & pieces(b, by, PAWN)) | (knight_att(sq) & pieces(b, by, KNIGHT)) |
           (king_att(sq) & pieces(b, by, KING)) |
           (bishop_att(sq, o) & colr(b, by) & (b.type[BISHOP] | b.type[QUEEN])) |
           (rook_att(sq, o) & colr(b, by) & (b.type[ROOK] | b.type[QUEEN]));
}
HD bool attacked(const Board& b, int sq, int by) { return attackers(b, sq, by, occ(b)) != 0; }
HD bool in_check(const Board& b) { return attacked(b, king_sq(b, b.stm), b.stm ^ 1); }

HD u64 attacks_of(int t, int color, int sq, u64 o) {
    switch (t) {
        case PAWN: return pawn_att(sq, color);
        case KNIGHT: return knight_att(sq);
        case BISHOP: return bishop_att(sq, o);
        case ROOK: return rook_att(sq, o);
        case QUEEN: return bishop_att(sq, o) | rook_att(sq, o);
        default: return king_att(sq);
    }
}

// ---- Zobrist ----------------------------------------------------------------------------------------------------
// keys from splitmix64, same on host and device (no tables)
HD u64 splitmix(u64 x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
HD u64 z_piece(int color, int t, int sq) { return splitmix((u64)((color * 6 + t) * 64 + sq) + 1); }
HD u64 z_castle(int c) { return splitmix(1000 + c); }
HD u64 z_ep(int file) { return splitmix(2000 + file); }
HD u64 z_stm() { return splitmix(3000); }

// The ep square counts in the key only when an en-passant capture is pseudo-legal (so transpositions match).
HD bool ep_capturable(const Board& b) {
    return b.ep != NO_SQ && (pawn_att(b.ep, b.stm ^ 1) & pieces(b, b.stm, PAWN));
}
HD u64 compute_key(const Board& b) {
    u64 k = 0;
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < 6; ++t) {
            u64 x = pieces(b, c, t);
            while (x) k ^= z_piece(c, t, pop_lsb(x));
        }
    k ^= z_castle(b.castle);
    if (ep_capturable(b)) k ^= z_ep(b.ep & 7);
    if (b.stm) k ^= z_stm();
    return k;
}

// ---- make move ------------------------------------------------------------------------------------------------
HD uint8_t castle_keep(int sq) {     // rights kept when a move touches sq
    switch (sq) {
        case 0: return (uint8_t)~WQ;  case 7: return (uint8_t)~WK;  case 4: return (uint8_t)~(WK | WQ);
        case 56: return (uint8_t)~BQ; case 63: return (uint8_t)~BK; case 60: return (uint8_t)~(BK | BQ);
        default: return 0xFF;
    }
}

HD void make_move(Board& b, Move m) {
    const int from = mfrom(m), to = mto(m), flag = mflag(m), us = b.stm, them = us ^ 1;
    const int t = type_on(b, from);
    u64 k = b.key;
    if (ep_capturable(b)) k ^= z_ep(b.ep & 7);
    k ^= z_castle(b.castle);
    b.rule50++;
    if (flag == F_EP) {
        const int cap = to + (us == WHITE ? -8 : 8);
        xor_color(b, them, bit(cap)); b.type[PAWN] ^= bit(cap); k ^= z_piece(them, PAWN, cap);
    } else if (colr(b, them) & bit(to)) {
        const int ct = type_on(b, to);
        xor_color(b, them, bit(to)); xor_type(b, ct, bit(to)); k ^= z_piece(them, ct, to);
        b.rule50 = 0;
    }
    xor_color(b, us, bit(from) | bit(to));
    xor_type(b, t, bit(from));
    k ^= z_piece(us, t, from);
    if (flag >= F_PN && flag <= F_PQ) {
        const int pt = flag;                         // F_PN = 1 = KNIGHT ... F_PQ = 4 = QUEEN
        xor_type(b, pt, bit(to)); k ^= z_piece(us, pt, to);
    } else {
        xor_type(b, t, bit(to)); k ^= z_piece(us, t, to);
    }
    if (flag == F_CASTLE) {
        const int rf = to > from ? from + 3 : from - 4, rt = to > from ? from + 1 : from - 1;
        xor_color(b, us, bit(rf) | bit(rt)); b.type[ROOK] ^= bit(rf) | bit(rt);
        k ^= z_piece(us, ROOK, rf) ^ z_piece(us, ROOK, rt);
    }
    if (t == PAWN) b.rule50 = 0;
    b.castle &= castle_keep(from) & castle_keep(to);
    b.ep = (t == PAWN && (to ^ from) == 16) ? (uint8_t)((from + to) / 2) : (uint8_t)NO_SQ;
    b.stm = (uint8_t)them;
    k ^= z_castle(b.castle) ^ z_stm();
    if (ep_capturable(b)) k ^= z_ep(b.ep & 7);
    b.key = k;
}

// ---- legal moves ----------------------------------------------------------------------------------------------
// Is our king safe after the pseudo-legal move m? From masks, without making the move: the occupancy after it
// (en passant: the captured pawn gone; castling: the rook moved too) and their pieces less the captured one.
HD bool legal_after(const Board& b, Move m) {
    const int us = b.stm, them = us ^ 1;
    const int from = mfrom(m), to = mto(m), flag = mflag(m);
    const u64 kings = b.type[KING] & colr(b, us);
    const int ksq = (kings & bit(from)) ? to : lsb(kings);
    u64 o = (occ(b) ^ bit(from)) | bit(to);
    u64 en = colr(b, them) & ~bit(to);
    if (flag == F_EP) { const int cap = to + (us == WHITE ? -8 : 8); o ^= bit(cap); en &= ~bit(cap); }
    if (flag == F_CASTLE) {
        const int rf = to > from ? from + 3 : from - 4, rt = to > from ? from + 1 : from - 1;
        o ^= bit(rf) | bit(rt);
    }
    return !((pawn_att(ksq, us) & en & b.type[PAWN]) | (knight_att(ksq) & en & b.type[KNIGHT]) |
             (king_att(ksq) & en & b.type[KING]) | (bishop_att(ksq, o) & en & (b.type[BISHOP] | b.type[QUEEN])) |
             (rook_att(ksq, o) & en & (b.type[ROOK] | b.type[QUEEN])));
}

// Pseudo-legal moves (castling already checks its path and the squares the king passes); a move is legal when
// legal_after() holds. Returns the count.
HD int gen_pseudo(const Board& b, Move* out) {
    int n = 0;
    const int us = b.stm, them = us ^ 1;
    const u64 o = occ(b), own = colr(b, us), enemy = colr(b, them);
    const u64 pawns = pieces(b, us, PAWN);
    const int fwd = us == WHITE ? 8 : -8;
    const u64 promo_rank = us == WHITE ? RANK_8 : RANK_1, dbl_rank = us == WHITE ? (RANK_1 << 24) : (RANK_1 << 32);
    const u64 one = us == WHITE ? (pawns << 8) & ~o : (pawns >> 8) & ~o;
    const u64 two = us == WHITE ? (one << 8) & ~o & dbl_rank : (one >> 8) & ~o & dbl_rank;
    for (u64 x = one; x;) {
        const int to = pop_lsb(x);
        if (bit(to) & promo_rank) for (int f = F_PQ; f >= F_PN; --f) out[n++] = mk(to - fwd, to, f);
        else out[n++] = mk(to - fwd, to, F_NORMAL);
    }
    for (u64 x = two; x;) { const int to = pop_lsb(x); out[n++] = mk(to - 2 * fwd, to, F_NORMAL); }
    for (u64 x = pawns; x;) {
        const int from = pop_lsb(x);
        const u64 a = pawn_att(from, us);
        for (u64 y = a & enemy; y;) {
            const int to = pop_lsb(y);
            if (bit(to) & promo_rank) for (int f = F_PQ; f >= F_PN; --f) out[n++] = mk(from, to, f);
            else out[n++] = mk(from, to, F_NORMAL);
        }
        if (b.ep != NO_SQ && (a & bit(b.ep))) out[n++] = mk(from, b.ep, F_EP);
    }
    for (int t = KNIGHT; t <= KING; ++t)
        for (u64 x = pieces(b, us, t); x;) {
            const int from = pop_lsb(x);
            for (u64 y = attacks_of(t, us, from, o) & ~own; y;) out[n++] = mk(from, pop_lsb(y), F_NORMAL);
        }
    const int ks = us == WHITE ? 4 : 60;
    if ((b.castle & (us == WHITE ? (WK | WQ) : (BK | BQ))) && !attacked(b, ks, them)) {
        if ((b.castle & (us == WHITE ? WK : BK)) && !(o & (bit(ks + 1) | bit(ks + 2))) && !attacked(b, ks + 1, them))
            out[n++] = mk(ks, ks + 2, F_CASTLE);
        if ((b.castle & (us == WHITE ? WQ : BQ)) && !(o & (bit(ks - 1) | bit(ks - 2) | bit(ks - 3))) &&
            !attacked(b, ks - 1, them))
            out[n++] = mk(ks, ks - 2, F_CASTLE);
    }
    return n;
}

// Writes the legal moves; returns their count.
HD int gen_legal(const Board& b, Move* out) {
    Move ps[MAX_MOVES];
    const int np = gen_pseudo(b, ps);
    int n = 0;
    for (int i = 0; i < np; ++i)
        if (legal_after(b, ps[i])) out[n++] = ps[i];
    return n;
}

HD bool insufficient_material(const Board& b) {   // K v K, K+minor v K
    if (b.type[PAWN] | b.type[ROOK] | b.type[QUEEN]) return false;
    return popcnt(b.type[KNIGHT] | b.type[BISHOP]) <= 1;
}

}  // namespace gc
