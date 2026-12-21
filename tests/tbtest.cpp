// Syzygy port check: (1) WDL negamax consistency on random <= 4-piece positions, (2) DTZ play-outs convert wins.
#include <cstdio>
#include <random>
#include <string>
#include "syzygy.h"
using namespace chess;

static std::mt19937_64 rng(1);

static bool random_pos(const std::string& white, const std::string& black, Position& out) {
    char board[64];
    for (char& c : board) c = 0;
    auto place = [&](char p) {
        for (int tries = 0; tries < 100; ++tries) {
            const int sq = rng() % 64;
            if (board[sq]) continue;
            if ((p == 'P' || p == 'p') && (sq < 8 || sq >= 56)) continue;
            board[sq] = p;
            return true;
        }
        return false;
    };
    for (char c : white) if (!place(c)) return false;
    for (char c : black) if (!place((char)tolower(c))) return false;
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int e = 0;
        for (int f = 0; f < 8; ++f) {
            const char c = board[r * 8 + f];
            if (!c) { ++e; continue; }
            if (e) { fen += char('0' + e); e = 0; }
            fen += c;
        }
        if (e) fen += char('0' + e);
        if (r) fen += '/';
    }
    fen += (rng() & 1) ? " w - - 0 1" : " b - - 0 1";
    out = Position::fromFen(fen.c_str());
    // legal: kings not adjacent and the side not to move is not in check
    const Square wk = out.kingSquare(Color::White), bk = out.kingSquare(Color::Black);
    if (std::abs(ordinal(wk) % 8 - ordinal(bk) % 8) <= 1 && std::abs(ordinal(wk) / 8 - ordinal(bk) / 8) <= 1) return false;
    const Color stm = out.sideToMove();
    if (out.isSquareAttacked(out.kingSquare(!stm), stm)) return false;
    return true;
}

int main(int argc, char** argv) {
    const int maxp = tb::init(argc > 1 ? argv[1] : "syzygy/3-4");
    printf("tables up to %d pieces\n", maxp);
    const char* mats[][2] = {{"KQ", "K"}, {"KR", "K"}, {"KP", "K"}, {"KBN", "K"}, {"KQ", "KR"}, {"KR", "KB"}, {"KR", "KP"},
                             {"KP", "KP"}, {"KQ", "KP"}, {"KN", "KP"}, {"KBP", "K"}, {"KPP", "K"}, {"KQ", "KQ"}, {"KR", "KN"}};
    long n = 0, bad = 0, sign_bad = 0;
    for (auto& m : mats) {
        for (int k = 0; k < 400;) {
            Position pos;
            if (!random_pos(m[0], m[1], pos)) continue;
            bool any = false;
            movegen::forEachLegalMove(pos, [&](Move) { any = true; });
            if (!any) continue;
            ++k;
            bool ok;
            const int w = tb::probe_wdl(pos, ok);
            if (!ok) { printf("probe failed %s\n", pos.fen().c_str()); ++bad; continue; }
            int best = -3;
            movegen::forEachLegalMove(pos, [&](Move mv) {
                Position c = pos;
                c.doMove(mv);
                bool cany = false;
                movegen::forEachLegalMove(c, [&](Move) { cany = true; });
                int v;
                if (!cany) v = c.isCheck() ? 2 : 0;
                else if (c.piecesBB().count() == 2) v = 0;
                else { bool cok; v = -tb::probe_wdl(c, cok); if (!cok) v = -9; }
                best = std::max(best, v);
            });
            ++n;
            if (best != w) { ++bad; if ((best > 0) != (w > 0) || (best < 0) != (w < 0)) { ++sign_bad; if (sign_bad <= 5) printf("mismatch %s: wdl %d, best child %d\n", pos.fen().c_str(), w, best); } }
        }
    }
    printf("consistency: %ld positions, %ld differ, %ld differ in sign\n", n, bad, sign_bad);
    // play-outs: DTZ moves for both sides from random won positions
    long games = 0, converted = 0, plies = 0;
    for (auto& m : mats) {
        for (int k = 0; k < 30;) {
            Position pos;
            if (!random_pos(m[0], m[1], pos)) continue;
            bool ok;
            const int w = tb::probe_wdl(pos, ok);
            if (!ok || w != 2) continue;
            ++k; ++games;
            const Color winner = pos.sideToMove();
            bool done = false;
            for (int ply = 0; ply < 300 && !done; ++ply) {
                bool any = false;
                movegen::forEachLegalMove(pos, [&](Move) { any = true; });
                if (!any) { if (pos.isCheck() && pos.sideToMove() != winner) { ++converted; plies += ply; } done = true; break; }
                if (pos.piecesBB().count() == 2 || pos.rule50Counter() >= 100) { done = true; break; }
                Move best; int wdl, dtz;
                if (!tb::root_move(pos, false, best, wdl, dtz)) {   // fewer pieces after a capture: still covered
                    printf("root probe failed %s\n", pos.fen().c_str()); done = true; break;
                }
                pos.doMove(best);
            }
        }
    }
    printf("play-outs: %ld won positions, %ld mated by the winning side (mean %.1f plies)\n", games, converted, converted ? (double)plies / converted : 0.0);
    return 0;
}
