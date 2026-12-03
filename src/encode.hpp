// Board -> the 65 tokens the network was trained on (chess_tiny/permissive_policy.c board_tokens and
// value_delta.c encode_position), and the move filter used in training (queen promotions only).
#pragma once

#include <cstdint>
#include <cstring>

#include "../third_party/chess.hpp"

namespace hybrid {

constexpr int POSITION_WIDTH = 65;
enum Token : uint8_t { EMPTY = 0, EP_TOKEN = 13, WHITE_CASTLING_ROOK = 14, BLACK_CASTLING_ROOK = 15 };

// Parents come from python-chess FENs: the en-passant square is marked only when the capture is legal,
// which is what chess.hpp keeps in enpassantSq(). Children were made by kc_apply, which marks it after
// every double pawn push.
enum class EpMode { Legal, AfterDoublePush };

inline bool is_double_push(const chess::Board& before, chess::Move move) {
    return before.at<chess::PieceType>(move.from()) == chess::PieceType::PAWN &&
           (move.to().index() ^ move.from().index()) == 16;
}

// tokens[64] = side to move (0 white, 1 black). `double_push_square` is the square a double push just
// passed over, or -1; it is used only in AfterDoublePush mode.
inline void encode(const chess::Board& board, uint8_t* tokens, EpMode mode = EpMode::Legal,
                   int double_push_square = -1) {
    for (int square = 0; square < 64; ++square) {
        const chess::Piece piece = board.at(chess::Square(square));
        tokens[square] = piece == chess::Piece::NONE ? uint8_t{EMPTY} : static_cast<uint8_t>(static_cast<int>(piece) + 1);
    }
    int ep = -1;
    if (mode == EpMode::Legal) {
        if (board.enpassantSq() != chess::Square::NO_SQ) ep = board.enpassantSq().index();
    } else {
        ep = double_push_square;
    }
    if (ep >= 0 && tokens[ep] == EMPTY) tokens[ep] = EP_TOKEN;
    const auto rights = board.castlingRights();
    using Side = chess::Board::CastlingRights::Side;
    if (rights.has(chess::Color::WHITE, Side::KING_SIDE)) tokens[7] = WHITE_CASTLING_ROOK;
    if (rights.has(chess::Color::WHITE, Side::QUEEN_SIDE)) tokens[0] = WHITE_CASTLING_ROOK;
    if (rights.has(chess::Color::BLACK, Side::KING_SIDE)) tokens[63] = BLACK_CASTLING_ROOK;
    if (rights.has(chess::Color::BLACK, Side::QUEEN_SIDE)) tokens[56] = BLACK_CASTLING_ROOK;
    tokens[64] = board.sideToMove() == chess::Color::BLACK ? 1 : 0;
}

// The moves the network scores: every legal move, promotions to a queen only (as playable_moves).
inline void playable_moves(const chess::Board& board, chess::Movelist& out) {
    chess::Movelist all;
    chess::movegen::legalmoves(all, board);
    out.clear();
    for (const auto& move : all) {
        if (move.typeOf() == chess::Move::PROMOTION && move.promotionType() != chess::PieceType::QUEEN) continue;
        out.add(move);
    }
}

// The child board's tokens after `move` (AfterDoublePush mode, as kc_apply), leaving `board` unchanged.
inline void encode_child(chess::Board& board, chess::Move move, uint8_t* tokens) {
    const int passed = is_double_push(board, move) ? (move.from().index() + move.to().index()) / 2 : -1;
    board.makeMove(move);
    encode(board, tokens, EpMode::AfterDoublePush, passed);
    board.unmakeMove(move);
}

// The child's tokens from the parent's (Legal mode), patched at the squares `move` touches: the same result as
// encode_child, without playing the move. `touched` gets those squares (at most 10; some may be unchanged).
inline void child_tokens(const uint8_t* parent, const chess::Board& board, chess::Move move, uint8_t* child,
                         uint8_t* touched, int& count) {
    std::memcpy(child, parent, POSITION_WIDTH);
    count = 0;
    auto touch = [&](int square, uint8_t token) {
        child[square] = token;
        touched[count++] = static_cast<uint8_t>(square);
    };
    const bool white = parent[64] == 0;
    const int from = move.from().index(), to = move.to().index();
    const chess::Square ep = board.enpassantSq();
    if (ep != chess::Square::NO_SQ && parent[ep.index()] == EP_TOKEN) touch(ep.index(), EMPTY);  // the old mark goes
    uint8_t piece = parent[from];
    if (piece == WHITE_CASTLING_ROOK) piece = 4;  // a rook that moves loses its right
    else if (piece == BLACK_CASTLING_ROOK) piece = 10;
    const uint8_t king = white ? 6 : 12, rook = white ? 4 : 10;
    const int back = white ? 0 : 56;
    auto lose_rights = [&] {  // the mover's king moved: both its rooks lose their rights
        for (const int corner : {back, back + 7})
            if (child[corner] == (white ? WHITE_CASTLING_ROOK : BLACK_CASTLING_ROOK)) touch(corner, rook);
    };
    switch (move.typeOf()) {
        case chess::Move::CASTLING: {  // chess.hpp: the king "captures" its rook
            const bool king_side = to > from;
            touch(from, EMPTY);
            touch(to, EMPTY);
            touch(back + (king_side ? 6 : 2), king);
            touch(back + (king_side ? 5 : 3), rook);
            lose_rights();
            break;
        }
        case chess::Move::ENPASSANT:
            touch(from, EMPTY);
            touch(to, piece);
            touch(white ? to - 8 : to + 8, EMPTY);
            break;
        case chess::Move::PROMOTION:
            touch(from, EMPTY);
            touch(to, static_cast<uint8_t>(static_cast<int>(chess::Piece(move.promotionType(), board.sideToMove())) + 1));
            break;
        default:
            touch(from, EMPTY);
            touch(to, piece);
            if (piece == king) lose_rights();
            else if ((piece == 1 || piece == 7) && (from ^ to) == 16) touch((from + to) / 2, EP_TOKEN);
            break;
    }
    child[64] = white ? 1 : 0;
}

}  // namespace hybrid
