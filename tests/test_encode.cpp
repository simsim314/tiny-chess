// The engine encodes boards exactly as the network's training data did. The ground truth is the C encoder
// the training used (chess_tiny/expert_pairs.c), run on positions from random legal games plus hand-picked
// castling, en-passant and promotion cases.
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../src/encode.hpp"
#include "../src/net.hpp"

extern "C" {
int expert_move_parents(const char* fens, const int64_t* fen_offsets, int rows, uint8_t* boards);
int expert_move_children(const char* fens, const int64_t* fen_offsets, const char* uci, const int64_t* uci_offsets,
                         const int64_t* move_offsets, const float* scores, int rows, const double* draws,
                         uint8_t* boards, float* values, int32_t* groups, int capacity);
}

namespace {

const char* EXTRA[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/pppq1ppp/2npbn2/4p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 4 9",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/P6k/8/8/8/8/6Kp/8 w - - 0 1",
    "4k3/8/8/8/8/8/8/R3K2R b KQ - 0 1",
    "r3k2r/1P6/8/8/8/8/1p6/R3K2R w KQkq - 0 1",
};

std::vector<std::string> positions(int games, uint32_t seed) {
    std::vector<std::string> fens(std::begin(EXTRA), std::end(EXTRA));
    std::mt19937 rng(seed);
    for (int game = 0; game < games; ++game) {
        chess::Board board;
        for (int ply = 0; ply < 300; ++ply) {
            chess::Movelist moves;
            hybrid::playable_moves(board, moves);
            if (moves.empty() || board.isHalfMoveDraw() || board.isInsufficientMaterial()) break;
            fens.push_back(board.getFen());
            // Prefer captures and pawn moves a little, so games reach promotions and sparse endings.
            chess::Move pick = moves[rng() % moves.size()];
            for (int tries = 0; tries < 2; ++tries) {
                const chess::Move other = moves[rng() % moves.size()];
                if (board.isCapture(other) || board.at<chess::PieceType>(other.from()) == chess::PieceType::PAWN) {
                    pick = other;
                }
            }
            board.makeMove(pick);
        }
    }
    return fens;
}

}  // namespace

int main() {
    const std::vector<std::string> fens = positions(400, 20261202);
    std::string fen_text, uci_text;
    std::vector<int64_t> fen_offsets{0}, uci_offsets{0}, move_offsets{0};
    std::vector<uint8_t> ours_parents, ours_children;
    size_t promotions = 0, en_passant = 0, castles = 0, patch_failures = 0;
    for (const std::string& fen : fens) {
        chess::Board board(fen);
        fen_text += fen;
        fen_offsets.push_back(static_cast<int64_t>(fen_text.size()));
        uint8_t tokens[hybrid::POSITION_WIDTH];
        hybrid::encode(board, tokens);
        ours_parents.insert(ours_parents.end(), tokens, tokens + hybrid::POSITION_WIDTH);
        chess::Movelist moves;
        hybrid::playable_moves(board, moves);
        for (const auto& move : moves) {
            promotions += move.typeOf() == chess::Move::PROMOTION;
            en_passant += move.typeOf() == chess::Move::ENPASSANT;
            castles += move.typeOf() == chess::Move::CASTLING;
            hybrid::encode_child(board, move, tokens);
            {  // The search's patch (no makeMove) and its diff equal the full encoding and move_diff.
                uint8_t parent[hybrid::POSITION_WIDTH], patched[hybrid::POSITION_WIDTH], touched[16];
                int count = 0;
                hybrid::encode(board, parent);
                hybrid::child_tokens(parent, board, move, patched, touched, count);
                hybrid::MoveDiff full{}, fast{};
                const bool ok_full = hybrid::move_diff(parent, tokens, 0, full);
                const bool ok_fast = hybrid::move_diff_at(parent, patched, touched, count, 0, fast);
                bool same = std::memcmp(patched, tokens, hybrid::POSITION_WIDTH) == 0 && ok_full == ok_fast &&
                            full.count == fast.count;
                for (int k = 0; same && k < full.count; ++k)
                    same = full.square[k] == fast.square[k] && full.before[k] == fast.before[k] &&
                           full.after[k] == fast.after[k];
                if (!same && patch_failures++ < 5)
                    std::printf("patch mismatch: %s move %s\n", fen.c_str(), chess::uci::moveToUci(move).c_str());
            }
            ours_children.insert(ours_children.end(), tokens, tokens + hybrid::POSITION_WIDTH);
            uci_text += chess::uci::moveToUci(move);
            uci_offsets.push_back(static_cast<int64_t>(uci_text.size()));
        }
        move_offsets.push_back(static_cast<int64_t>(uci_offsets.size() - 1));
    }
    const int rows = static_cast<int>(fens.size());
    const size_t children = uci_offsets.size() - 1;
    std::vector<uint8_t> parents(static_cast<size_t>(rows) * hybrid::POSITION_WIDTH);
    std::vector<uint8_t> reference(children * hybrid::POSITION_WIDTH);
    std::vector<float> scores(children, 0.5f), values(children);
    std::vector<int32_t> groups(children);

    int failures = 0;
    if (expert_move_parents(fen_text.data(), fen_offsets.data(), rows, parents.data()) != rows) {
        std::printf("FAIL: reference encoder rejected a FEN\n");
        return 1;
    }
    // The reference rejects (negative result) any move its generator does not produce, so this also checks
    // that every move we score is one the training generator knew.
    const int written = expert_move_children(fen_text.data(), fen_offsets.data(), uci_text.data(), uci_offsets.data(),
                                             move_offsets.data(), scores.data(), rows, nullptr, reference.data(),
                                             values.data(), groups.data(), static_cast<int>(children));
    if (written != static_cast<int>(children)) {
        std::printf("FAIL: reference wrote %d children of %zu (row %d rejected)\n", written, children, -written - 1);
        return 1;
    }
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < hybrid::POSITION_WIDTH; ++i) {
            const size_t at = static_cast<size_t>(row) * hybrid::POSITION_WIDTH + i;
            if (parents[at] != ours_parents[at]) {
                if (failures++ < 5) std::printf("parent mismatch: %s byte %d: %d != %d\n", fens[row].c_str(), i,
                                                ours_parents[at], parents[at]);
                break;
            }
        }
    }
    for (size_t child = 0; child < children; ++child) {
        for (int i = 0; i < hybrid::POSITION_WIDTH; ++i) {
            const size_t at = child * hybrid::POSITION_WIDTH + i;
            if (reference[at] != ours_children[at]) {
                if (failures++ < 10) std::printf("child mismatch: %s move %.*s byte %d: %d != %d\n",
                                                 fens[groups[child]].c_str(),
                                                 static_cast<int>(uci_offsets[child + 1] - uci_offsets[child]),
                                                 uci_text.data() + uci_offsets[child], i, ours_children[at],
                                                 reference[at]);
                break;
            }
        }
    }
    std::printf("%d positions, %zu children (%zu promotions, %zu en passant, %zu castling): %s\n", rows, children,
                promotions, en_passant, castles, failures ? "FAIL" : "ok");
    std::printf("patched children and their diffs equal the full encoding: %s (%zu mismatches)\n",
                patch_failures ? "FAIL" : "ok", patch_failures);
    failures += static_cast<int>(patch_failures);
    return failures ? 1 : 0;
}
