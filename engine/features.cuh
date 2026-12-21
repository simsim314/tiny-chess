// The network's inputs, computed from a gc::Board (host or device):
//   - Stockfish 19's input features per view (the side whose king anchors the board): Full_Threats (an attacker on
//     a square hitting a target on a square), PP_3Wide (pairs of pawns on neighbouring files), HalfKAv2_hm (piece on
//     square, relative to the king bucket). Each active feature is one row of the feature transformer.
//   - the violent rule (which layer stack evaluates the position),
//   - the move-head inputs of one move.
// Same feature sets as nnue-pytorch's data loader (checked by tests/test_ref against the trainer's own forward pass);
// the order of rows may differ. Row numbering: threats [0, 59808), pawn pairs 59808 + i, HalfKAv2_hm ROWS_I8 + row.
#pragma once
#include "chess.cuh"

namespace gc {

constexpr int ROWS_I8 = 59808 + 4560;

// Threat offset table [attacker piece 0..9 = white P N B R Q, black P N B R Q][66]: [from] per-square offset,
// [64] squares total, [65] the piece's base. Built on the host (threat_table_init) and copied to the device.
struct ThreatTable { int t[10][66]; };

HD u64 pseudo_att(int t, int sq) {        // empty-board attacks (non-pawn)
    return attacks_of(t, WHITE, sq, 0);
}
HD int num_valid_targets(int t) { return (0x0A88A4 >> (4 * t)) & 0xF; }     // P 4, N 10, B 8, R 8, Q 10, K 0

inline ThreatTable threat_table_init() {
    ThreatTable tt{};
    int pieceoffset = 0;
    for (int piece = 0; piece < 10; ++piece) {
        const int color = piece / 5, t = piece % 5;
        tt.t[piece][65] = pieceoffset;
        int squareoffset = 0;
        for (int from = 0; from < 64; ++from) {
            tt.t[piece][from] = squareoffset;
            if (t == PAWN) {
                if (from >= 8 && from <= 55) squareoffset += popcnt(pawn_att(from, color));
            } else {
                squareoffset += popcnt(pseudo_att(t, from));
            }
        }
        tt.t[piece][64] = squareoffset;
        pieceoffset += num_valid_targets(t) * squareoffset;
    }
    return tt;   // total pieceoffset must be 59808
}

HD int threat_map(int a, int d) {
    // attacker P N B R Q K x attacked P N B R Q K:
    // P {-1 0 -1 1 -1 -1}, N {0 1 2 3 4 -1}, B {0 1 2 3 -1 -1}, R {0 1 2 3 -1 -1}, Q {0 1 2 3 4 -1}, K all -1;
    // packed as value + 1 in 3 bits, 18 bits per attacker
    constexpr u64 ROW[6] = {0x0 | (1ull << 3) | (0ull << 6) | (2ull << 9),                       // P: -1 0 -1 1 -1 -1
                            1 | (2 << 3) | (3 << 6) | (4 << 9) | (5 << 12),                        // N
                            1 | (2 << 3) | (3 << 6) | (4 << 9),                                    // B
                            1 | (2 << 3) | (3 << 6) | (4 << 9),                                    // R
                            1 | (2 << 3) | (3 << 6) | (4 << 9) | (5 << 12),                        // Q
                            0};
    const u64 lo = ROW[0] | (ROW[1] << 18) | (ROW[2] << 36);
    const u64 hi = ROW[3] | (ROW[4] << 18) | (ROW[5] << 36);
    const u64 bits = a < 3 ? lo >> (18 * a) : hi >> (18 * (a - 3));
    return (int)((bits >> (3 * d)) & 7) - 1;
}
HD int orient_threat(int view, int ksq) {       // FullThreats::OrientTBL
    const bool east = (ksq & 7) >= 4;
    return view == WHITE ? (east ? 7 : 0) : (east ? 63 : 56);
}

// attacker (color ac, type at) on `from` attacks (color dc, type dt) on `to`; -1 if not a feature
HD int threat_index(const ThreatTable& tt, int view, int ac, int at, int from, int to, int dc, int dt, int ksq) {
    const int o = orient_threat(view, ksq);
    from ^= o; to ^= o;
    if (view == BLACK) { ac ^= 1; dc ^= 1; }
    const int slot = threat_map(at, dt);
    if (slot < 0) return -1;
    const bool enemy = ac != dc;
    if (at == dt && (enemy || at != PAWN) && from < to) return -1;
    const u64 att = at == PAWN ? pawn_att(from, ac) : pseudo_att(at, from);
    const int attacker = ac * 5 + at;
    return tt.t[attacker][65] + (dc * (num_valid_targets(at) / 2) + slot) * tt.t[attacker][64] +
           tt.t[attacker][from] + popcnt(att & (bit(to) - 1));
}

HD u64 pawn_pair_mask(int sq) {
    const int f = sq & 7;
    u64 files = FILE_A << f;
    if (f > 0) files |= FILE_A << (f - 1);
    if (f < 7) files |= FILE_A << (f + 1);
    return files & ~RANK_1 & ~RANK_8 & ~bit(sq);
}

// Rows of one view: threats and pawn pairs first, then HalfKAv2_hm. Returns the count; *ni8 = threat + pair rows.
HD int view_rows(const ThreatTable& tt, const Board& b, int view, int32_t* rows, int* ni8) {
    int n = 0;
    const u64 o = occ(b), kings = b.type[KING], pawns = b.type[PAWN], noK = o & ~kings;
    const int ksq = king_sq(b, view);
    // threats: pawns (diagonal targets that are not pawns), then knights .. queens
    for (int c = 0; c < 2; ++c) {
        for (u64 x = pieces(b, c, PAWN); x;) {
            const int from = pop_lsb(x);
            for (u64 y = pawn_att(from, c) & noK & ~pawns; y;) {
                const int to = pop_lsb(y);
                const int dc = (b.color[WHITE] & bit(to)) ? WHITE : BLACK;
                const int idx = threat_index(tt, view, c, PAWN, from, to, dc, type_on(b, to), ksq);
                if (idx >= 0) rows[n++] = idx;
            }
        }
        for (int t = KNIGHT; t <= QUEEN; ++t)
            for (u64 x = pieces(b, c, t); x;) {
                const int from = pop_lsb(x);
                for (u64 y = attacks_of(t, c, from, o) & noK; y;) {
                    const int to = pop_lsb(y);
                    const int dc = (b.color[WHITE] & bit(to)) ? WHITE : BLACK;
                    const int idx = threat_index(tt, view, c, t, from, to, dc, type_on(b, to), ksq);
                    if (idx >= 0) rows[n++] = idx;
                }
            }
    }
    // pawn pairs
    const int orient = orient_threat(view, ksq);
    for (int c = 0; c < 2; ++c)
        for (u64 x = pieces(b, c, PAWN); x;) {
            const int from = pop_lsb(x);
            for (u64 y = pawn_pair_mask(from) & pawns & (bit(from) - 1); y;) {   // to < from
                const int to = pop_lsb(y);
                const int pc = (b.color[WHITE] & bit(to)) ? WHITE : BLACK;
                const int fo = from ^ orient, to_o = to ^ orient;
                if (fo < 8 || fo > 55 || to_o < 8 || to_o > 55) continue;
                const int ida = 48 * (c ^ view) + fo - 8, idb = 48 * (pc ^ view) + to_o - 8;
                const int hi = ida > idb ? ida : idb, lo = ida > idb ? idb : ida;
                rows[n++] = 59808 + hi * (hi - 1) / 2 + lo;
            }
        }
    *ni8 = n;
    // HalfKAv2_hm: orient_flip_2 (black: vertical flip; king on files a-d: horizontal flip), king bucket
    const int hflip = (ksq & 7) < 4 ? 7 : 0, vflip = view == BLACK ? 56 : 0;
    const int oks = ksq ^ vflip ^ hflip;                           // file e..h
    const int bucket = (7 - (oks >> 3)) * 4 + (7 - (oks & 7));     // KingBuckets
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < 6; ++t)
            for (u64 x = pieces(b, c, t); x;) {
                const int sq = pop_lsb(x);
                const int p_idx = t * 2 + (c != view);
                rows[n++] = ROWS_I8 + bucket * 704 + (p_idx < 10 ? p_idx : 10) * 64 + (sq ^ vflip ^ hflip);
            }
    return n;
}

HD int bucket_of(const Board& b) { return (popcnt(occ(b)) - 1) / 4; }

// The PlentyChess violent rule (sfnet::violent), with attack maps: in check; or an enemy non-king piece that we
// attack and that is undefended, or attacked by a piece worth no more (P 1, N B 3, R 5, Q 9; the king never
// counts as cheaper); or a promotion (free push or capture).
HD bool violent(const Board& b) {
    const int us = b.stm, them = us ^ 1;
    const u64 o = occ(b);
    if (attacked(b, king_sq(b, us), them)) return true;
    u64 aP = pawn_att_bb(pieces(b, us, PAWN), us), aN = 0, aB = 0, aR = 0, aQ = 0;
    for (u64 x = pieces(b, us, KNIGHT); x;) aN |= knight_att(pop_lsb(x));
    for (u64 x = pieces(b, us, BISHOP); x;) aB |= bishop_att(pop_lsb(x), o);
    for (u64 x = pieces(b, us, ROOK); x;) aR |= rook_att(pop_lsb(x), o);
    for (u64 x = pieces(b, us, QUEEN); x;) { const int q = pop_lsb(x); aQ |= bishop_att(q, o) | rook_att(q, o); }
    const u64 aK = king_att(king_sq(b, us));
    const u64 targets = colr(b, them) & ~b.type[KING];
    const u64 any = aP | aN | aB | aR | aQ | aK;
    if (targets & any) {
        u64 def = pawn_att_bb(pieces(b, them, PAWN), them) | king_att(king_sq(b, them));
        for (u64 x = pieces(b, them, KNIGHT); x;) def |= knight_att(pop_lsb(x));
        for (u64 x = colr(b, them) & (b.type[BISHOP] | b.type[QUEEN]); x;) def |= bishop_att(pop_lsb(x), o);
        for (u64 x = colr(b, them) & (b.type[ROOK] | b.type[QUEEN]); x;) def |= rook_att(pop_lsb(x), o);
        const bool good = (targets & any & ~def) || (b.type[PAWN] & targets & aP) ||
                          ((b.type[KNIGHT] | b.type[BISHOP]) & targets & (aP | aN | aB)) ||
                          (b.type[ROOK] & targets & (aP | aN | aB | aR)) ||
                          (b.type[QUEEN] & targets & (aP | aN | aB | aR | aQ));
        if (good) return true;
    }
    const u64 r7 = us == WHITE ? (RANK_1 << 48) : (RANK_1 << 8);
    const u64 p7 = pieces(b, us, PAWN) & r7;
    if (!p7) return false;
    const u64 push = us == WHITE ? (p7 << 8) : (p7 >> 8);
    if (push & ~o) return true;
    return (pawn_att_bb(p7, us) & colr(b, them)) != 0;
}

struct MoveFeat { uint8_t piece, frm, to, cap, promo, cvio; };

// Move-head inputs: squares relative to the side to move (ranks flipped when black moves); castling = the king's
// two-square move (gc moves already are); cap 1..5 = P..Q (en passant = P); promo 1..4 = N..Q; cvio = the child is
// violent.
HD MoveFeat move_feat(const Board& b, Move m) {
    MoveFeat f;
    const int flip = b.stm == BLACK ? 56 : 0, from = mfrom(m), to = mto(m), flag = mflag(m);
    f.piece = (uint8_t)type_on(b, from);
    f.frm = (uint8_t)(from ^ flip);
    f.to = (uint8_t)(to ^ flip);
    if (flag == F_EP) f.cap = 1;
    else if (b.color[b.stm ^ 1] & bit(to)) f.cap = (uint8_t)(type_on(b, to) + 1);
    else f.cap = 0;
    f.promo = (flag >= F_PN && flag <= F_PQ) ? (uint8_t)flag : 0;
    Board c = b;
    make_move(c, m);
    f.cvio = violent(c);
    return f;
}

}  // namespace gc
