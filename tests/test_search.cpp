// The search with a fake network that counts material (docs/search.md section 11): mates found and
// proven, no hanging queen, stalemate and repetition are draws, a low-prior sacrifice that mates takes over the
// root, effort bookkeeping is consistent, and a small storage budget is respected by collapsing subtrees.
// Usage: test_search
#include <cmath>
#include <cstdio>
#include <string>

#include "../src/search.hpp"

namespace {

using hybrid::Search;

// V = sigmoid(0.3 * material balance for the side to move): one pawn = 0.3 logit (~125 cp).
float material(const uint8_t* t, int side) {
    static const float value[7] = {0, 1, 3, 3, 5, 9, 0};
    float balance = 0;
    for (int s = 0; s < 64; ++s) {
        int token = t[s];
        if (token == 14) token = 4;       // white rook with castling rights
        else if (token == 15) token = 10; // black rook with castling rights
        if (token < 1 || token > 12) continue;
        const int color = token <= 6 ? 0 : 1;
        const float v = value[(token - 1) % 6 + 1];
        balance += color == side ? v : -v;
    }
    return balance;
}

class MaterialNet : public hybrid::Evaluator {
public:
    int64_t boards = 0, moves = 0;
    void evaluate(const uint8_t* b, int count, float* v) override {
        for (int i = 0; i < count; ++i) v[i] = hybrid::sigmoid(0.3f * material(b + 65 * i, b[65 * i + 64]));
        boards += count;
    }
    void expand(const uint8_t* parents, int count, const uint8_t* children, const hybrid::MoveDiff* diffs, int n,
                float* v, float* q) override {
        evaluate(parents, count, v);
        for (int m = 0; m < n; ++m) {
            const int mover = parents[65 * diffs[m].parent + 64];
            q[m] = hybrid::sigmoid(0.3f * material(children + 65 * m, mover));
        }
        moves += n;
    }
};

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

hybrid::Params small_params() {
    hybrid::Params p;
    p.batch = 256;
    p.threads = 2;
    p.storage_bytes = size_t{64} << 20;
    return p;
}

struct Outcome {
    std::string best;
    std::vector<hybrid::RootLine> lines;
    hybrid::SearchStats stats;
    float root_effort;
};

Outcome search(const chess::Board& board, int64_t nodes, hybrid::Params params = small_params()) {
    MaterialNet net;
    Search s(net, params);
    s.set_position(board);
    hybrid::Limits limits;
    limits.nodes = nodes;
    const chess::Move best = s.run(limits);
    Outcome o{best == chess::Move::NO_MOVE ? "none" : chess::uci::moveToUci(best), s.root_lines(), s.stats(),
              s.tree().node(s.tree().root).effort};
    return o;
}

const hybrid::RootLine* line_of(const Outcome& o, const std::string& move) {
    for (const auto& l : o.lines)
        if (chess::uci::moveToUci(l.move) == move) return &l;
    return nullptr;
}

std::string describe(const Outcome& o) {
    char buffer[200];
    const auto& l = o.lines.front();
    std::snprintf(buffer, sizeof buffer, "best %s mu %.2f%s, %lld probes %lld expansions %lld terminals, %lld collapses",
                  o.best.c_str(), l.mu, l.proven ? " proven" : "", static_cast<long long>(o.stats.probes),
                  static_cast<long long>(o.stats.expansions), static_cast<long long>(o.stats.terminals),
                  static_cast<long long>(o.stats.collapses));
    return buffer;
}

}  // namespace

int main() {
    {  // Mate in 1, both colours, found and proven.
        const Outcome w = search(chess::Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"), 2000);
        check(w.best == "d1d8" && w.lines.front().proven && hybrid::is_win(w.lines.front().mu) &&
                  hybrid::mate_plies(w.lines.front().mu) == 1,
              "white mate in 1 (Rd8#): " + describe(w));
        const Outcome b = search(chess::Board("3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"), 2000);
        check(b.best == "d8d1" && b.lines.front().proven && hybrid::mate_plies(b.lines.front().mu) == 1,
              "black mate in 1 (Rd1#): " + describe(b));
        check(std::fabs(w.root_effort - w.stats.effort) < 1e-2f * w.stats.effort,
              "root effort equals the effort spent");
        check(w.stats.evaluations() <= 2000, "evaluations stay within go nodes");
    }
    {  // `go nodes` is reproducible: the pipeline's order does not depend on timing.
        const chess::Board board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");
        const Outcome x = search(board, 30000), y = search(board, 30000);
        check(x.best == y.best && x.stats.probes == y.stats.probes && x.stats.expansions == y.stats.expansions &&
                  x.lines.front().mu == y.lines.front().mu && x.root_effort == y.root_effort,
              "two searches of 30k nodes are identical: " + describe(x));
    }
    {  // Mate in 2 behind a knight sacrifice the material prior dislikes: the redistribution moves the root's
       // effort to it, and the mate is proven.
        const chess::Board board("r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1");
        const Outcome early = search(board, 120);
        const Outcome late = search(board, 20000);
        const auto* e = line_of(early, "d5f6");
        const auto* l = line_of(late, "d5f6");
        const float early_pi = e ? e->pi : 0.f, late_pi = l ? l->pi : 0.f;
        char buffer[120];
        std::snprintf(buffer, sizeof buffer, "; Nf6+ prior rank %d, chance of being best %.3f at 120 nodes -> %.3f",
                      [&] {
                          int rank = 0;
                          for (const auto& x : early.lines) {
                              if (chess::uci::moveToUci(x.move) == "d5f6") break;
                              ++rank;
                          }
                          return rank + 1;
                      }(),
                      early_pi, late_pi);
        check(late.best == "d5f6" && late.lines.front().proven && hybrid::mate_plies(late.lines.front().mu) == 3,
              "Legal's mate in 2 (Nf6+ gxf6 Bxf7#): " + describe(late) + buffer);
        check(early.best != "d5f6" && late.best == "d5f6" && late_pi > early_pi,
              "the search switches to the sacrifice as its chance of being best rises");
    }
    {  // Stalemate is a draw: White, a queen up, must not stalemate the bare king.
        const chess::Board board("k7/8/1Q6/8/8/8/8/7K w - - 0 1");
        const Outcome o = search(board, 5000);
        chess::Board after = board;
        after.makeMove(chess::uci::uciToMove(board, o.best));
        chess::Movelist replies;
        chess::movegen::legalmoves(replies, after);
        check(!replies.empty() || after.inCheck(), "no stalemate in K+Q vs K: " + describe(o));
        int stalemates = 0, proven_draws = 0;
        for (const auto& l : o.lines) {
            chess::Board b = board;
            b.makeMove(l.move);
            chess::Movelist r;
            chess::movegen::legalmoves(r, b);
            if (r.empty() && !b.inCheck()) {
                ++stalemates;
                proven_draws += l.proven && l.mu == 0.f;
            }
        }
        check(stalemates > 0 && proven_draws == stalemates,
              "every stalemating root move is a proven draw (" + std::to_string(proven_draws) + "/" +
                  std::to_string(stalemates) + ")");
    }
    {  // Repetition is a draw: going back to a position already on the board.
        chess::Board board;
        for (const char* m : {"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"})
            board.makeMove(chess::uci::uciToMove(board, m));
        const Outcome o = search(board, 3000);
        const auto* back = line_of(o, "f3g1");
        check(back && back->proven && back->mu == 0.f, "Ng1, repeating the position, is a proven draw");
    }
    {  // The queen attacked by a pawn is saved.
        const chess::Board board("rnbqkbnr/ppp1pppp/8/3p4/4Q3/8/PPPP1PPP/RNB1KBNR w KQkq - 0 1");
        const Outcome o = search(board, 5000);
        chess::Board after = board;
        after.makeMove(chess::uci::uciToMove(board, o.best));
        chess::Movelist replies;
        chess::movegen::legalmoves(replies, after);
        bool hanging = false;
        for (const auto& r : replies)
            hanging = hanging || after.at(r.to()) == chess::Piece::WHITEQUEEN;
        check(!hanging, "the attacked queen is not left en prise: " + describe(o));
    }
    {  // A small storage budget: subtrees collapse, storage stays within it, effort stays consistent.
        hybrid::Params p = small_params();
        p.storage_bytes = size_t{1} << 20;
        const Outcome o = search(chess::Board(), 60000, p);
        char buffer[160];
        std::snprintf(buffer, sizeof buffer, "1 MB storage, 60k nodes: peak %.2f MB, %lld collapses, best %s",
                      o.stats.peak_storage / 1048576.0, static_cast<long long>(o.stats.collapses), o.best.c_str());
        check(o.stats.peak_storage <= p.storage_bytes && o.stats.collapses > 0 && o.best != "none" &&
                  std::fabs(o.root_effort - o.stats.effort) < 1e-2f * o.stats.effort,
              buffer);
    }
    {  // A beam: no node expands more than `beam` children.
        hybrid::Params p = small_params();
        p.beam = 3;
        MaterialNet net;
        Search s(net, p);
        s.set_position(chess::Board());
        hybrid::Limits limits;
        limits.nodes = 5000;
        s.run(limits);
        int widest = 0;
        const auto& t = s.tree();
        for (size_t i = 0; i < t.node_slots(); ++i) {
            const auto& n = t.node(static_cast<int32_t>(i));
            if (n.live && static_cast<int32_t>(i) != t.root) widest = std::max<int>(widest, n.expanded);
        }
        check(widest <= 3, "beam 3: widest node below the root expands " + std::to_string(widest) + " children");
    }
    std::printf("%s\n", failures ? "FAILED" : "all search tests passed");
    return failures ? 1 : 0;
}
