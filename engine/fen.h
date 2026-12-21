// Text I/O on the host: FEN -> gc::Board, moves <-> UCI strings (e2e4, e7e8q).
#pragma once
#include <algorithm>
#include <cstdlib>
#include <string>
#include "chess.cuh"

namespace gc {
inline Board parse_fen(const std::string& fen) {
    Board b{};
    int sq = 56;
    size_t i = 0;
    for (; i < fen.size() && fen[i] != ' '; ++i) {
        const char c = fen[i];
        if (c == '/') { sq -= 16; continue; }
        if (c >= '1' && c <= '8') { sq += c - '0'; continue; }
        const char* P = "pnbrqk";
        const int color = (c >= 'a') ? BLACK : WHITE;
        const char l = (char)(c | 32);
        int t = 0;
        while (P[t] != l) ++t;
        b.color[color] |= bit(sq); b.type[t] |= bit(sq);
        ++sq;
    }
    ++i;
    b.stm = fen[i] == 'b' ? BLACK : WHITE;
    i += 2;
    b.castle = 0;
    for (; i < fen.size() && fen[i] != ' '; ++i) {
        const char* r = "KQkq";
        for (int k = 0; k < 4; ++k)
            if (fen[i] == r[k]) b.castle |= (uint8_t)(1 << k);           // WK WQ BK BQ = 1 2 4 8
    }
    ++i;
    b.ep = NO_SQ;
    if (i < fen.size() && fen[i] != '-') b.ep = (uint8_t)((fen[i] - 'a') + 8 * (fen[i + 1] - '1'));
    b.rule50 = 0;
    while (i < fen.size() && fen[i] != ' ') ++i;              // halfmove clock (optional)
    if (i + 1 < fen.size()) b.rule50 = (uint8_t)std::min(255, std::atoi(fen.c_str() + i + 1));
    b.key = compute_key(b);
    return b;
}

inline std::string square_name(int s) { return std::string(1, char('a' + (s & 7))) + char('1' + (s >> 3)); }
inline std::string to_uci(Move m) {
    std::string s = square_name(mfrom(m)) + square_name(mto(m));
    const int f = mflag(m);
    if (f >= F_PN && f <= F_PQ) s += "nbrq"[f - 1];
    return s;
}
// The legal move with this UCI text, or false.
inline bool parse_move(const Board& b, const std::string& uci, Move* out) {
    Move ms[MAX_MOVES];
    const int n = gen_legal(b, ms);
    for (int i = 0; i < n; ++i)
        if (to_uci(ms[i]) == uci) { *out = ms[i]; return true; }
    return false;
}
}  // namespace gc
