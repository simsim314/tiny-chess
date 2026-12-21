/* Expand many positions at once for the beam engine: standard legal moves (queen promotions only),
 * each child's board and its model tokens, whether a position is mate or a draw, and per child a
 * position hash (for repetition), its fifty-move counter and whether the move mates.
 * Legal = the king-capture generator's moves (whose castling follows the regular rules) that do not
 * leave the mover's king attacked. */
#include "../value_delta.c"

enum { BEAM_OPEN = 0, BEAM_MATED = 1, BEAM_DRAWN = 2 };

/* Zobrist keys from a fixed generator, so a hash means the same in every process. */
static uint64_t Z_PIECE[16][64], Z_SIDE, Z_CASTLE[16], Z_EP[8];
static int z_ready;

static uint64_t splitmix(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void beam_zobrist(void) {
    if (z_ready) return;
    uint64_t state = 314;
    for (int piece = 0; piece < 16; ++piece)
        for (int square = 0; square < 64; ++square) Z_PIECE[piece][square] = splitmix(&state);
    Z_SIDE = splitmix(&state);
    for (int rights = 0; rights < 16; ++rights) Z_CASTLE[rights] = splitmix(&state);
    for (int file = 0; file < 8; ++file) Z_EP[file] = splitmix(&state);
    z_ready = 1;
}

/* The position for repetition: pieces, side to move, castling rights, and the en-passant file only when a
 * pawn of the side to move stands ready to take (as the repetition rule counts it). */
uint64_t beam_hash(const kc_board *board) {
    beam_zobrist();
    uint64_t hash = board->side ? Z_SIDE : 0;
    for (int square = 0; square < 64; ++square)
        if (board->square[square]) hash ^= Z_PIECE[board->square[square]][square];
    hash ^= Z_CASTLE[board->castling & 15];
    if (board->ep < 64) {
        int file = board->ep & 7, from_rank = board->side ? (board->ep >> 3) + 1 : (board->ep >> 3) - 1;
        int pawn = board->side ? PAWN + KING : PAWN;
        for (int dx = -1; dx <= 1; dx += 2)
            if (file + dx >= 0 && file + dx < 8 && board->square[8 * from_rank + file + dx] == pawn) {
                hash ^= Z_EP[file];
                break;
            }
    }
    return hash;
}

/* No pawn, rook or queen, and at most one minor piece, or bishops all on one square colour. */
static bool beam_insufficient(const kc_board *board) {
    int minors = 0, knights = 0, light = 0, dark = 0;
    for (int square = 0; square < 64; ++square) {
        int kind = type(board->square[square]);
        if (kind == PAWN || kind == ROOK || kind == QUEEN) return false;
        if (kind == KNIGHT) ++minors, ++knights;
        if (kind == BISHOP) {
            ++minors;
            if (((square >> 3) + (square & 7)) & 1) ++light; else ++dark;
        }
    }
    return minors <= 1 || (knights == 0 && (light == 0 || dark == 0));
}

static bool beam_in_check(const kc_board *board) {
    return board->king[board->side] < 64 && attacked(board->square, board->king[board->side], board->side ^ 1);
}

static bool beam_has_legal_move(const kc_board *board) {
    uint16_t generated[4096];
    int pseudo = kc_moves(board, generated), side = board->side;
    for (int m = 0; m < pseudo; ++m) {
        kc_board child = *board;
        kc_apply(&child, generated[m]);
        if (child.king[side] != NO_SQUARE && !attacked(child.square, child.king[side], side ^ 1)) return true;
    }
    return false;
}

/* For each parent: its legal children written in order to ``children``/``tokens``/``moves`` with each one's
 * ``hashes``, ``halfmoves`` and ``mates`` (1: the move checkmates), the count in ``counts`` and the parent's
 * state in ``status``. Returns the number of children, or -1 past ``capacity``. */
int beam_expand(const kc_board *parents, int count, kc_board *children, uint8_t *tokens, uint16_t *moves,
                uint64_t *hashes, int32_t *halfmoves, uint8_t *mates,
                int32_t *counts, uint8_t *status, int capacity) {
    int total = 0;
    uint16_t generated[4096];
    for (int i = 0; i < count; ++i) {
        const kc_board *parent = parents + i;
        int side = parent->side, found = 0;
        if (beam_insufficient(parent)) {
            counts[i] = 0;
            status[i] = BEAM_DRAWN;
            continue;
        }
        int pseudo = kc_moves(parent, generated);
        for (int m = 0; m < pseudo; ++m) {
            kc_board child = *parent;
            kc_apply(&child, generated[m]);
            if (child.king[side] == NO_SQUARE || attacked(child.square, child.king[side], side ^ 1)) continue;
            if (total == capacity) return -1;
            children[total] = child;
            encode_position(&child, tokens + (size_t)total * POSITION_WIDTH);
            moves[total] = generated[m];
            hashes[total] = beam_hash(&child);
            halfmoves[total] = (int32_t)(child.halfmove > INT32_MAX ? INT32_MAX : child.halfmove);
            /* Only a checking move can mate, so only those pay for the reply search. */
            mates[total] = beam_in_check(&child) && !beam_has_legal_move(&child);
            ++total;
            ++found;
        }
        counts[i] = found;
        status[i] = found ? BEAM_OPEN : beam_in_check(parent) ? BEAM_MATED : BEAM_DRAWN;
    }
    return total;
}
