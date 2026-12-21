/* Standard piece movement with optional king capture and no check restrictions, except castling, which follows the
 * regular rules: the king may not castle out of, through, or into an attacked square. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_SQUARE = 64 };
enum { WHITE_K = 1, WHITE_Q = 2, BLACK_K = 4, BLACK_Q = 8 };

#ifdef KC_CUDA
#define KC_LOCAL static __device__ __forceinline__
#define KC_PARSE static __device__
#define KC_TABLE static __device__ __constant__
#else
#define KC_LOCAL static inline
#define KC_PARSE
#define KC_TABLE static const
#endif

KC_TABLE char PIECE_FEN[] = " PNBRQKpnbrqk";

typedef struct {
    uint8_t square[64];
    uint8_t side, castling, ep, king[2];
    uint32_t halfmove, fullmove;
} kc_board;

KC_LOCAL int type(int piece) { return piece > KING ? piece - KING : piece; }
KC_LOCAL int color(int piece) { return piece > KING; }
KC_LOCAL bool on_board(int file, int rank) {
    return (unsigned)file < 8 && (unsigned)rank < 8;
}

KC_LOCAL bool read_counter(const char **cursor, const char *end, uint32_t *value) {
    const char *p = *cursor;
    if (p == end || *p < '0' || *p > '9') {
        return false;
    }
    uint32_t number = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        unsigned digit = (unsigned)(*p++ - '0');
        if (number > (UINT32_MAX - digit) / 10) {
            return false;
        }
        number = 10 * number + digit;
    }
    *cursor = p;
    *value = number;
    return true;
}

KC_PARSE int kc_parse(const char *fen, size_t length, kc_board *board) {
    const char *p = fen;
    const char *end = fen + length;
    memset(board, 0, sizeof(*board));
    board->king[0] = board->king[1] = board->ep = NO_SQUARE;
    for (int rank = 7; rank >= 0; --rank) {
        int file = 0;
        while (p < end && file < 8) {
            char c = *p++;
            if (c >= '1' && c <= '8') {
                file += c - '0';
            } else {
                int piece = 1;
                while (piece <= 2 * KING && PIECE_FEN[piece] != c) {
                    ++piece;
                }
                if (piece > 2 * KING) {
                    return 0;
                }
                int square = rank * 8 + file++;
                board->square[square] = (uint8_t)piece;
                if (type(piece) == KING) {
                    if (board->king[color(piece)] != NO_SQUARE) {
                        return 0;
                    }
                    board->king[color(piece)] = (uint8_t)square;
                }
            }
        }
        if (file != 8 || p == end || *p++ != (rank ? '/' : ' ')) {
            return 0;
        }
    }
    if (end - p < 2 || (*p != 'w' && *p != 'b') || p[1] != ' ') {
        return 0;
    }
    board->side = *p == 'b';
    p += 2;
    const char *rights = p;
    if (p < end && *p == '-') {
        ++p;
    } else {
        while (p < end && *p != ' ') {
            switch (*p++) {
            case 'K': board->castling |= WHITE_K; break;
            case 'Q': board->castling |= WHITE_Q; break;
            case 'k': board->castling |= BLACK_K; break;
            case 'q': board->castling |= BLACK_Q; break;
            default: return 0;
            }
        }
    }
    if (p == rights || p == end || *p++ != ' ' || p == end) {
        return 0;
    }
    if (*p == '-') {
        ++p;
    } else {
        if (end - p < 2 || p[0] < 'a' || p[0] > 'h' ||
            p[1] != (board->side ? '3' : '6')) {
            return 0;
        }
        board->ep = (uint8_t)((p[1] - '1') * 8 + p[0] - 'a');
        p += 2;
    }
    if (p == end || *p++ != ' ' || !read_counter(&p, end, &board->halfmove) ||
        p == end || *p++ != ' ' || !read_counter(&p, end, &board->fullmove) || p != end) {
        return 0;
    }
    if (!board->fullmove) {
        board->fullmove = 1;
    }

    if (board->square[4] != KING) {
        board->castling &= ~(WHITE_K | WHITE_Q);
    }
    if (board->square[60] != KING + KING) {
        board->castling &= ~(BLACK_K | BLACK_Q);
    }
    if (board->square[7] != ROOK) {
        board->castling &= ~WHITE_K;
    }
    if (board->square[0] != ROOK) {
        board->castling &= ~WHITE_Q;
    }
    if (board->square[63] != ROOK + KING) {
        board->castling &= ~BLACK_K;
    }
    if (board->square[56] != ROOK + KING) {
        board->castling &= ~BLACK_Q;
    }
    return 1;
}

KC_LOCAL int add_move(uint16_t *out, int count, int from, int to, int capacity, int stride) {
    if (count < capacity) {
        out[count * stride] = (uint16_t)(64 * from + to);
    }
    return count + 1;
}

KC_TABLE int STEP[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
KC_TABLE int JUMP[8][2] = {{1,2},{1,-2},{-1,2},{-1,-2},{2,1},{2,-1},{-2,1},{-2,-1}};

/* Whether a piece of ``by`` attacks ``target``. Used only for the castling rules. */
KC_LOCAL bool attacked(const uint8_t *square, int target, int by) {
    int file = target & 7, rank = target >> 3, offset = by ? KING : 0;
    int pawn_rank = rank + (by ? 1 : -1);  /* A white pawn attacks upward, so it stands below. */
    for (int dx = -1; dx <= 1; dx += 2) {
        if (on_board(file + dx, pawn_rank) && square[8 * pawn_rank + file + dx] == PAWN + offset) {
            return true;
        }
    }
    for (int d = 0; d < 8; ++d) {
        int f = file + JUMP[d][0], r = rank + JUMP[d][1];
        if (on_board(f, r) && square[8 * r + f] == KNIGHT + offset) {
            return true;
        }
    }
    for (int d = 0; d < 8; ++d) {
        int dx = STEP[d][0], dy = STEP[d][1], slider = d < 4 ? ROOK : BISHOP;
        for (int f = file + dx, r = rank + dy, distance = 1; on_board(f, r); f += dx, r += dy, ++distance) {
            int occupant = square[8 * r + f];
            if (!occupant) {
                continue;
            }
            if (color(occupant) == by && (type(occupant) == slider || type(occupant) == QUEEN ||
                                          (distance == 1 && type(occupant) == KING))) {
                return true;
            }
            break;
        }
    }
    return false;
}

KC_LOCAL int generate_moves(const kc_board *board, uint16_t *out, int capacity, int stride) {
    if (board->king[0] == NO_SQUARE || board->king[1] == NO_SQUARE) {
        return 0;
    }
    const uint8_t *square = board->square;
    int count = 0;
    int side = board->side;
    int pawn_step = side ? -1 : 1;
    int enemy_pawn = side ? PAWN : PAWN + KING;
    for (int from = 0; from < 64; ++from) {
        int piece = square[from];
        if (!piece || color(piece) != side) {
            continue;
        }
        int file = from & 7, rank = from >> 3;
        int kind = type(piece);
        if (kind == PAWN) {
            int next_rank = rank + pawn_step;
            if ((unsigned)next_rank >= 8) {
                continue;
            }
            int to = next_rank * 8 + file;
            if (!square[to]) {
                count = add_move(out, count, from, to, capacity, stride);
                if (rank == (side ? 6 : 1) && !square[to + 8 * pawn_step]) {
                    count = add_move(out, count, from, to + 8 * pawn_step, capacity, stride);
                }
            }
            for (int dx = -1; dx <= 1; dx += 2) {
                if ((unsigned)(file + dx) >= 8) {
                    continue;
                }
                int target = to + dx;
                int occupant = square[target];
                if ((occupant && color(occupant) != side) ||
                    (!occupant && target == board->ep && square[from + dx] == enemy_pawn)) {
                    count = add_move(out, count, from, target, capacity, stride);
                }
            }
            continue;
        }

        bool single_step = kind == KING || kind == KNIGHT;
        const int (*direction)[2] = kind == KNIGHT ? JUMP : STEP;
        int first = kind == BISHOP ? 4 : 0;
        int last = kind == ROOK ? 4 : 8;
        for (int d = first; d < last; ++d) {
            int dx = direction[d][0], dy = direction[d][1];
            for (int f = file + dx, r = rank + dy; on_board(f, r); f += dx, r += dy) {
                int to = 8 * r + f;
                int occupant = square[to];
                if (!occupant || color(occupant) != side) {
                    count = add_move(out, count, from, to, capacity, stride);
                }
                if (single_step || occupant) {
                    break;
                }
            }
        }

        int home = side ? 60 : 4;
        /* Check is otherwise ignored, but castling follows the regular rules: the king's start, the square it
         * crosses and its destination must all be unattacked (b1/b8 need only be empty). With the king still on
         * its start square the answers match the board after castling, since any slider it would unblock
         * already attacks the start square. */
        if (kind == KING && from == home && (board->castling >> (2 * side) & 3) &&
            !attacked(square, home, !side)) {
            int rook = side ? ROOK + KING : ROOK;
            int rights = board->castling >> (2 * side);
            if ((rights & WHITE_K) && square[home + 3] == rook && !square[home + 1] && !square[home + 2] &&
                !attacked(square, home + 1, !side) && !attacked(square, home + 2, !side)) {
                count = add_move(out, count, from, home + 2, capacity, stride);
            }
            if ((rights & WHITE_Q) && square[home - 4] == rook &&
                !square[home - 1] && !square[home - 2] && !square[home - 3] &&
                !attacked(square, home - 1, !side) && !attacked(square, home - 2, !side)) {
                count = add_move(out, count, from, home - 2, capacity, stride);
            }
        }
    }
    return count;
}

#ifndef KC_CUDA
int kc_moves(const kc_board *board, uint16_t *out) {
    return generate_moves(board, out, 4096, 1);
}

/* Apply a generated move. The destination alone encodes queen promotion. */
void kc_apply(kc_board *board, uint16_t move) {
    static const uint8_t CORNER_RIGHTS[64] = {
        [0] = WHITE_Q, [7] = WHITE_K, [56] = BLACK_Q, [63] = BLACK_K
    };
    int from = move >> 6, to = move & 63;
    int piece = board->square[from], victim = board->square[to];
    int side = board->side;
    int kind = type(piece);
    int step = side ? -8 : 8;
    uint8_t ep = NO_SQUARE;
    board->castling &= ~(CORNER_RIGHTS[from] | CORNER_RIGHTS[to]);
    if (type(victim) == KING) {
        int captured_side = color(victim);
        board->king[captured_side] = NO_SQUARE;
        board->castling &= ~(3 << (2 * captured_side));
    }
    board->square[from] = EMPTY;
    if (kind == KING) {
        board->king[side] = (uint8_t)to;
        board->castling &= ~(3 << (2 * side));
        if (to - from == 2 || to - from == -2) {
            int rook_from = to > from ? from + 3 : from - 4;
            int rook_to = to > from ? from + 1 : from - 1;
            board->square[rook_to] = board->square[rook_from];
            board->square[rook_from] = EMPTY;
        }
    } else if (kind == PAWN) {
        if (to == board->ep && !victim && (from & 7) != (to & 7)) {
            board->square[to - step] = EMPTY;
        }
        if (to - from == 2 * step) {
            ep = (uint8_t)(from + step);
        }
        if ((to >> 3) == (side ? 0 : 7)) {
            piece = QUEEN + side * KING;
        }
    }
    board->square[to] = (uint8_t)piece;
    board->ep = ep;
    if (kind == PAWN || victim) {
        board->halfmove = 0;
    } else if (board->halfmove < UINT32_MAX) {
        ++board->halfmove;
    }
    if (side && board->fullmove < UINT32_MAX) {
        ++board->fullmove;
    }
    board->side ^= 1;
}

/* The longest supported FEN fits in 128 bytes. */
void kc_format(const kc_board *board, char *fen) {
    char *p = fen;
    for (int rank = 7; rank >= 0; --rank) {
        unsigned blanks = 0;
        for (int file = 0; file < 8; ++file) {
            int piece = board->square[rank * 8 + file];
            if (!piece) {
                ++blanks;
            } else {
                if (blanks) {
                    *p++ = '0' + (char)blanks;
                    blanks = 0;
                }
                *p++ = PIECE_FEN[piece];
            }
        }
        if (blanks) {
            *p++ = '0' + (char)blanks;
        }
        if (rank) {
            *p++ = '/';
        }
    }
    *p++ = ' ';
    *p++ = board->side ? 'b' : 'w';
    *p++ = ' ';
    if (!board->castling) {
        *p++ = '-';
    } else {
        for (int i = 0; i < 4; ++i) {
            if (board->castling & (1 << i)) {
                *p++ = "KQkq"[i];
            }
        }
    }
    *p++ = ' ';
    if (board->ep == NO_SQUARE) {
        *p++ = '-';
    } else {
        *p++ = 'a' + (board->ep & 7);
        *p++ = '1' + (board->ep >> 3);
    }
    snprintf(p, (size_t)(fen + 128 - p), " %u %u", board->halfmove, board->fullmove);
}

/* Arrow's string offsets address the backing UTF-8 buffer. */
int64_t kc_batch(const int32_t *fen_offsets, const char *fens, size_t rows,
                 int32_t *move_offsets, uint16_t *moves, uint8_t *captures, size_t capacity) {
    kc_board board;
    uint16_t scratch[4096];
    size_t used = 0;
    move_offsets[0] = 0;
    for (size_t row = 0; row < rows; ++row) {
        int32_t first = fen_offsets[row], last = fen_offsets[row + 1];
        if (!kc_parse(fens + first, (size_t)(last - first), &board)) {
            return -(int64_t)(row + 1);
        }
        int count = kc_moves(&board, scratch);
        int king = board.king[board.side ^ 1];
        captures[row] = 0;
        for (int i = 0; i < count; ++i) {
            captures[row] |= (scratch[i] & 63) == king;
        }
        if (used + (size_t)count <= capacity) {
            memcpy(moves + used, scratch, (size_t)count * sizeof(*moves));
        }
        used += (size_t)count;
        move_offsets[row + 1] = (int32_t)used;
    }
    return (int64_t)used;
}
#endif
