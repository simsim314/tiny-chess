#include "permissive_policy.c"

enum { POSITION_WIDTH = 65, TARGET_WIDTH = 3 };

static bool king_capture_available(const kc_board *board) {
    uint16_t moves[4096];
    int count = kc_moves(board, moves);
    int enemy_king = board->king[board->side ^ 1];
    for (int i = 0; i < count; ++i) {
        if ((moves[i] & 63) == enemy_king) return true;
    }
    return false;
}

static void encode_position(const kc_board *board, uint8_t *tokens) {
    board_tokens(board, tokens);
    tokens[64] = board->side;
}

/* Return the original row indices matching one cluster's range tests. */
int value_material_rows(const int32_t *offsets, const char *fens, int rows,
                        const int32_t *weights, const int32_t *lower, const int32_t *upper,
                        int criteria, int32_t *selected) {
    int count = 0;
    for (int row = 0; row < rows; ++row) {
        int sums[6] = {0, 0, 0, 0, 0, 0};  /* MAX_RULE_TESTS in value_play.py */
        for (const char *p = fens + offsets[row], *end = fens + offsets[row + 1]; p < end && *p != ' '; ++p) {
            unsigned char piece = (unsigned char)*p;
            for (int criterion = 0; criterion < criteria; ++criterion) {
                sums[criterion] += weights[criterion * 256 + piece];
            }
        }
        bool matches = true;
        for (int criterion = 0; criterion < criteria; ++criterion) {
            matches &= sums[criterion] >= lower[criterion] && sums[criterion] <= upper[criterion];
        }
        if (matches) selected[count++] = row;
    }
    return count;
}

/* Score one input board at a time. Unknown values stay negative. */
int value_score_positions(const int32_t *offsets, const char *fens, int rows,
                          uint8_t *tokens, float *scores) {
    for (int row = 0; row < rows; ++row) {
        kc_board board;
        if (!kc_parse(fens + offsets[row], (size_t)(offsets[row + 1] - offsets[row]), &board)) return -row - 1;
        encode_position(&board, tokens + row * POSITION_WIDTH);
        if (board.king[board.side] == NO_SQUARE) scores[row] = 0.0f;
        else if (board.king[board.side ^ 1] == NO_SQUARE || king_capture_available(&board)) scores[row] = 1.0f;
    }
    return 0;
}

/* The caller supplies moves from the king-capture generator. Row zero is the root. */
void value_delta_successors(const kc_board *root, const uint16_t *moves, int count, uint8_t *tokens) {
    encode_position(root, tokens);
    for (int i = 0; i < count; ++i) {
        kc_board child = *root;
        kc_apply(&child, moves[i]);
        encode_position(&child, tokens + (i + 1) * POSITION_WIDTH);
    }
}

int value_delta_position(const char *fen, size_t length, const uint16_t *ids, const float *scores,
                         int scored, uint8_t *before, uint8_t *after, float *targets, int *unscored,
                         int minimum_pieces) {
    kc_board root;
    if (!kc_parse(fen, length, &root)) return -1;
    bool at_lower_bound = false;
    if (minimum_pieces > 0) {
        int occupied = 0;
        for (int i = 0; i < 64; ++i) occupied += root.square[i] != EMPTY;
        at_lower_bound = occupied == minimum_pieces;
    }
    uint16_t moves[4096];
    int count = kc_moves(&root, moves);
    bool can_capture = false;
    int enemy_king = root.king[root.side ^ 1];
    for (int i = 0; i < count; ++i) {
        can_capture |= (moves[i] & 63) == enemy_king;
    }

    float ordinary[4096];
    for (int i = 0; i < 4096; ++i) ordinary[i] = -1.0f;
    for (int i = 0; i < scored; ++i) ordinary[ids[i]] = scores[i];
    uint8_t tokens[POSITION_WIDTH];
    encode_position(&root, tokens);
    float best = 0.0f;
    int written = 0;
    *unscored = 0;
    for (int i = 0; i < count; ++i) {
        uint16_t move = moves[i];
        kc_board child = root;
        kc_apply(&child, move);
        float value = ordinary[move];
        if ((move & 63) == enemy_king) {
            value = 1.0f;
        } else if (can_capture || value < 0.0f) {
            if (king_capture_available(&child)) value = 0.0f;
            else if (can_capture) value = 0.01f;
        }
        if (value < 0.0f) {
            ++*unscored;
            continue;
        }
        if (value > best) best = value;
        if (at_lower_bound) {
            int from = move >> 6, to = move & 63;
            bool en_passant = type(root.square[from]) == PAWN && to == root.ep && (from & 7) != (to & 7);
            if (root.square[to] != EMPTY || en_passant) continue;
        }
        memcpy(before + written * POSITION_WIDTH, tokens, POSITION_WIDTH);
        encode_position(&child, after + written * POSITION_WIDTH);
        targets[written * TARGET_WIDTH] = value;
        ++written;
    }
    // A generated position needs a known best value, even if some individual moves can be scored.
    if (!scored && *unscored) return 0;
    for (int i = 0; i < written; ++i) {
        float *target = targets + i * TARGET_WIDTH;
        float mover_value = target[0];
        target[0] = mover_value - best;
        target[1] = best;
        target[2] = 1.0f - mover_value;  // The successor's side to move is the opponent.
    }
    return written;
}
