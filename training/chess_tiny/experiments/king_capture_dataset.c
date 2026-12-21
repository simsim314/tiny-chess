/* Compact move-list records for the king-capture dataset. */
#include "../king_capture.c"

typedef struct {
    uint8_t *bytes;
    size_t capacity, used;
    uint32_t pending;
    unsigned bits;
} bit_writer;

static inline void put_bits(bit_writer *out, unsigned value, unsigned bits) {
    out->pending |= value << out->bits;
    out->bits += bits;
    while (out->bits >= 8) {
        if (out->used < out->capacity) {
            out->bytes[out->used] = (uint8_t)out->pending;
        }
        ++out->used;
        out->pending >>= 8;
        out->bits -= 8;
    }
}

static inline void put_list(bit_writer *out, const uint16_t *moves, unsigned count) {
    if (count >= 63) {
        put_bits(out, 63, 6);
        put_bits(out, count - 63, 12);
    } else {
        put_bits(out, count, 6);
    }
    for (unsigned i = 0; i < count; ++i) {
        put_bits(out, moves[i], 12);
    }
}

static size_t finish(bit_writer *out) {
    if (out->bits) {
        put_bits(out, 0, 8 - out->bits);
    }
    return out->used;
}

/* Statistics: moves, counts using the escape, longest list. */
int64_t kc_pack_fens(const int32_t *offsets, const char *fens, int rows,
                     uint8_t *bytes, size_t capacity, uint64_t *stats) {
    bit_writer out = { .bytes = bytes, .capacity = capacity };
    stats[0] = stats[1] = stats[2] = 0;
    for (int row = 0; row < rows; ++row) {
        kc_board board;
        uint16_t moves[4096];
        int start = offsets[row];
        if (!kc_parse(fens + start, offsets[row + 1] - start, &board)) {
            return -((int64_t)row + 1);
        }
        unsigned count = (unsigned)kc_moves(&board, moves);
        put_list(&out, moves, count);
        stats[0] += count;
        stats[1] += count >= 63;
        if (count > stats[2]) {
            stats[2] = count;
        }
    }
    return (int64_t)finish(&out);
}

typedef struct {
    const uint8_t *bytes;
    size_t size, used;
    uint32_t pending;
    unsigned bits;
} bit_reader;

static inline unsigned get_bits(bit_reader *in, unsigned bits) {
    while (in->bits < bits) {
        if (in->used == in->size) {
            return UINT32_MAX;
        }
        in->pending |= (uint32_t)in->bytes[in->used++] << in->bits;
        in->bits += 8;
    }
    unsigned value = in->pending & ((1U << bits) - 1);
    in->pending >>= bits;
    in->bits -= bits;
    return value;
}

int kc_unpack_moves(const uint8_t *bytes, size_t size, int rows,
                    int32_t *offsets, uint16_t *moves, size_t capacity) {
    bit_reader in = { .bytes = bytes, .size = size };
    size_t used = 0;
    offsets[0] = 0;
    for (int row = 0; row < rows; ++row) {
        unsigned count = get_bits(&in, 6);
        if (count == 63) {
            unsigned extra = get_bits(&in, 12);
            if (extra > 4096 - 63) {
                return 0;
            }
            count += extra;
        }
        if (count > capacity - used) {
            return 0;
        }
        for (unsigned i = 0; i < count; ++i) {
            unsigned move = get_bits(&in, 12);
            if (move > 4095) {
                return 0;
            }
            moves[used++] = (uint16_t)move;
        }
        offsets[row + 1] = (int32_t)used;
    }
    return in.used == size && in.pending == 0;
}

static unsigned sample(uint64_t *state, unsigned n) {
    uint64_t value = (*state += UINT64_C(0x9e3779b97f4a7c15));
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (unsigned)((value ^ (value >> 31)) % n);
}

static inline bool kings_adjacent(int first, int second) {
    int file = (first & 7) - (second & 7), rank = (first >> 3) - (second >> 3);
    return first < 64 && second < 64 && file >= -1 && file <= 1 && rank >= -1 && rank <= 1;
}

static int sample_move(const kc_board *board, const uint16_t *moves, int count,
                       int captures, bool seek_contact, unsigned miss_per_mille, uint64_t *seed) {
    int enemy_king = board->king[board->side ^ 1];
    if (captures) {
        bool take = captures == count || sample(seed, 1000) >= miss_per_mille;
        unsigned index = sample(seed, take ? captures : count - captures);
        for (int i = 0; i < count; ++i) {
            if (((moves[i] & 63) == enemy_king) == take && index-- == 0) {
                return moves[i];
            }
        }
    } else if (seek_contact) {
        int source = board->king[board->side], contacts[10], size = 0;
        for (int i = 0; i < count; ++i) {
            if ((moves[i] >> 6) == source && kings_adjacent(moves[i] & 63, enemy_king)) {
                contacts[size++] = moves[i];
            }
        }
        if (size) {
            return contacts[sample(seed, (unsigned)size)];
        }
    }
    return moves[sample(seed, (unsigned)count)];
}

/* Preserve positions with a capture available, after a miss, or after capture. */
int64_t kc_pack_rollouts(const int32_t *offsets, const char *fens, const int32_t *roots,
                         int root_count, uint64_t seed, unsigned miss_per_mille, char *output_fens,
                         uint8_t *bytes, size_t capacity, uint64_t *stats) {
    bit_writer out = { .bytes = bytes, .capacity = capacity };
    /* Rows, move IDs, capture available, missed, kings adjacent, captured, after a miss. */
    memset(stats, 0, 7 * sizeof(*stats));
    for (int i = 0; i < root_count; ++i) {
        kc_board board;
        uint16_t moves[4096];
        int row = roots[i], start = offsets[row];
        if (!kc_parse(fens + start, offsets[row + 1] - start, &board)) {
            return -((int64_t)row + 1);
        }
        unsigned depth = 1 + sample(&seed, 3);
        bool seek_contact = sample(&seed, 3) == 0, after_miss = false;
        for (unsigned ply = 0; ply <= depth; ++ply) {
            int count = kc_moves(&board, moves), captures = 0;
            int king = board.king[board.side], enemy_king = board.king[board.side ^ 1];
            bool captured = king == NO_SQUARE || enemy_king == NO_SQUARE;
            for (int j = 0; j < count; ++j) {
                captures += (moves[j] & 63) == enemy_king;
            }
            int chosen = (count && ply < depth) ? sample_move(&board, moves, count, captures,
                                                            seek_contact, miss_per_mille, &seed) : -1;
            bool missed = captures && chosen >= 0 && (chosen & 63) != enemy_king;
            if (ply && (captures || captured || after_miss)) {
                kc_format(&board, output_fens + 128 * stats[0]++);
                if (bytes) {
                    put_list(&out, moves, (unsigned)count);
                }
                stats[1] += count;
                stats[2] += captures != 0;
                stats[3] += missed;
                stats[4] += kings_adjacent(king, enemy_king);
                stats[5] += captured;
                stats[6] += after_miss;
            }
            if (chosen < 0) {
                break;
            }
            kc_apply(&board, (uint16_t)chosen);
            after_miss = missed;
        }
    }
    return (int64_t)finish(&out);
}
