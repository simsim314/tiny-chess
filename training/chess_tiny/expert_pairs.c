#include "value_delta.c"

/* Successor boards of whole Arrow batches for best-vs-other move training.
 *
 * Row r has the FEN fens[fen_offsets[r] .. fen_offsets[r + 1]) and the scored
 * UCI moves move_offsets[r] .. move_offsets[r + 1], each the string
 * uci[uci_offsets[m] .. uci_offsets[m + 1]) with mover win probability
 * scores[m]. Underpromotions are skipped: the king-capture generator only
 * promotes to a queen.
 *
 * With draws, each row with two or more moves writes two children: its best
 * move (the first highest score) and one other move, chosen uniformly from the
 * rest by draws[r] in [0, 1). Without draws, each row writes every move.
 * values[i] is the mover's win probability of child i and groups[i] its row.
 * Returns the number of children, or -(r + 1) for an invalid row r.
 */
static int uci_move(const char *text, int64_t length) {
    if (length < 4 || length > 5) return -1;
    int from_file = text[0] - 'a', from_rank = text[1] - '1', to_file = text[2] - 'a', to_rank = text[3] - '1';
    if ((unsigned)from_file > 7 || (unsigned)from_rank > 7 || (unsigned)to_file > 7 || (unsigned)to_rank > 7) return -1;
    if (length == 5 && text[4] != 'q') return -2;
    return 64 * (8 * from_rank + from_file) + 8 * to_rank + to_file;
}

int expert_move_children(const char *fens, const int64_t *fen_offsets, const char *uci, const int64_t *uci_offsets,
                         const int64_t *move_offsets, const float *scores, int rows, const double *draws,
                         uint8_t *boards, float *values, int32_t *groups, int capacity) {
    int written = 0;
    for (int row = 0; row < rows; ++row) {
        kc_board root;
        if (!kc_parse(fens + fen_offsets[row], (size_t)(fen_offsets[row + 1] - fen_offsets[row]), &root)) {
            return -(row + 1);
        }
        uint16_t generated[4096];
        int count = kc_moves(&root, generated);
        bool legal[4096] = {false};
        for (int i = 0; i < count; ++i) legal[generated[i]] = true;
        uint16_t ids[512];
        float probability[512];
        int moves = 0;
        for (int64_t m = move_offsets[row]; m < move_offsets[row + 1]; ++m) {
            int id = uci_move(uci + uci_offsets[m], uci_offsets[m + 1] - uci_offsets[m]);
            if (id == -2) continue;
            if (id < 0 || !legal[id] || !(scores[m] >= 0.0f && scores[m] <= 1.0f) || moves == 512) {
                return -(row + 1);
            }
            ids[moves] = (uint16_t)id;
            probability[moves++] = scores[m];
        }
        int chosen[2], picks = 0;
        int *order = NULL;
        if (draws) {
            if (moves < 2) continue;
            int best = 0;
            for (int i = 1; i < moves; ++i) if (probability[i] > probability[best]) best = i;
            int other = (int)(draws[row] * (moves - 1));
            if (other >= moves - 1) other = moves - 2;
            if (other >= best) ++other;
            chosen[0] = best;
            chosen[1] = other;
            picks = 2;
            order = chosen;
        } else {
            picks = moves;
        }
        if (written + picks > capacity) return -(row + 1);
        for (int i = 0; i < picks; ++i) {
            int index = order ? order[i] : i;
            kc_board child = root;
            kc_apply(&child, ids[index]);
            encode_position(&child, boards + (size_t)written * POSITION_WIDTH);
            values[written] = probability[index];
            groups[written++] = row;
        }
    }
    return written;
}

/* The root board of each row, encoded as the children are (64 square tokens and the side to move). */
int expert_move_parents(const char *fens, const int64_t *fen_offsets, int rows, uint8_t *boards) {
    for (int row = 0; row < rows; ++row) {
        kc_board root;
        if (!kc_parse(fens + fen_offsets[row], (size_t)(fen_offsets[row + 1] - fen_offsets[row]), &root)) {
            return -(row + 1);
        }
        encode_position(&root, boards + (size_t)row * POSITION_WIDTH);
    }
    return rows;
}
