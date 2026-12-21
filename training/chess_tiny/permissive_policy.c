#include "king_capture.c"

enum { EP_TOKEN = 13, WHITE_CASTLING_ROOK = 14, BLACK_CASTLING_ROOK = 15 };

static void board_tokens(const kc_board *board, uint8_t *tokens) {
    memcpy(tokens, board->square, 64);
    if (board->ep < 64 && !tokens[board->ep]) tokens[board->ep] = EP_TOKEN;
    if (board->castling & WHITE_K) tokens[7] = WHITE_CASTLING_ROOK;
    if (board->castling & WHITE_Q) tokens[0] = WHITE_CASTLING_ROOK;
    if (board->castling & BLACK_K) tokens[63] = BLACK_CASTLING_ROOK;
    if (board->castling & BLACK_Q) tokens[56] = BLACK_CASTLING_ROOK;
}

static void training_row(const kc_board *board, uint8_t *tokens, uint64_t *targets) {
    board_tokens(board, tokens);
    uint16_t moves[4096];
    int count = kc_moves(board, moves);
    memset(targets, 0, 64 * sizeof(*targets));
    for (int i = 0; i < count; ++i) {
        targets[moves[i] >> 6] |= UINT64_C(1) << (moves[i] & 63);
    }
}

int policy_fens(const int32_t *offsets, const char *fens, int rows, uint8_t *tokens,
                uint8_t *turn, uint64_t *targets) {
    for (int i = 0; i < rows; ++i) {
        kc_board board;
        if (!kc_parse(fens + offsets[i], offsets[i + 1] - offsets[i], &board)) return -i - 1;
        turn[i] = board.side;
        training_row(&board, tokens + 64 * i, targets + 64 * i);
    }
    return rows;
}

void policy_arrays(const uint8_t *pieces, const uint8_t *turn, const uint8_t *castling,
                   const uint8_t *ep_file, int rows, uint8_t *tokens, uint64_t *targets) {
    for (int i = 0; i < rows; ++i) {
        kc_board board = {0};
        memcpy(board.square, pieces + 64 * i, 64);
        board.side = turn[i];
        board.king[0] = board.king[1] = NO_SQUARE;
        for (int square = 0; square < 64; ++square) {
            int piece = board.square[square];
            if (type(piece) == KING) board.king[color(piece)] = square;
        }
        for (int right = 0; right < 4; ++right) {
            if (castling[4 * i + right]) board.castling |= 1 << right;
        }
        board.ep = ep_file[i] ? ep_file[i] - 1 + (board.side ? 16 : 40) : NO_SQUARE;
        training_row(&board, tokens + 64 * i, targets + 64 * i);
    }
}
