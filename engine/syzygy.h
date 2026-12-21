// Syzygy tablebase probing for plenty (syzygy.cpp: the table code of lc0's syzygy.cc, GPL-3.0, originally from
// Ronald de Man's tbprobe; the probing logic is rewritten on the nnue-pytorch chess library).
#pragma once
#include <string>
#include "lib/binpack.h"

namespace tb {
// path: folder(s) with .rtbw/.rtbz files (':'-separated); returns the largest piece count covered (0: none)
int init(const std::string& path);
int max_pieces();
// WDL from the side to move: -2 loss, -1 loss but drawn by the 50-move rule, 0 draw, 1 cursed win, 2 win.
// Valid for a position whose 50-move counter is 0; ok = false when not covered (too many pieces, castling rights).
int probe_wdl(const chess::Position& pos, bool& ok);
// The best root move by DTZ (wins: fastest conversion keeping the 50-move rule; losses: longest resistance).
// repeated: a repetition occurred since the last zeroing move. Returns false when not covered.
bool root_move(const chess::Position& pos, bool repeated, chess::Move& best, int& wdl, int& dtz);
}
