#include "minimax.hpp"

#include <algorithm>
#include <cstring>

#include "belief.hpp"
#include "encode.hpp"

namespace hybrid {

void Minimax::search(std::vector<chess::Board>& boards, int depth, std::vector<float>& values, int64_t& expansions) {
    const size_t n = boards.size();
    values.assign(n, 0.f);
    std::vector<chess::Movelist> moves(n);
    std::vector<uint8_t> terminal(n, 0);
    std::vector<uint8_t> tokens(n * POSITION_WIDTH);
    std::vector<std::vector<MoveDiff>> diffs(n);
    const bool children = net_.reads_children();
    std::vector<std::vector<uint8_t>> child_boards(children ? n : 0);
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 64)
    for (size_t i = 0; i < n; ++i) {
        chess::Board& b = boards[i];
        playable_moves(b, moves[i]);
        if (moves[i].empty()) {
            terminal[i] = 1;
            values[i] = b.inCheck() ? -MATE : 0.f;
            continue;
        }
        if (b.isHalfMoveDraw() || b.isInsufficientMaterial() || b.isRepetition(1)) {
            terminal[i] = 1;
            values[i] = 0.f;
            continue;
        }
        uint8_t* t = &tokens[i * POSITION_WIDTH];
        encode(b, t, EpMode::Legal);
        diffs[i].resize(static_cast<size_t>(moves[i].size()));
        if (children) child_boards[i].resize(static_cast<size_t>(moves[i].size()) * POSITION_WIDTH);
        uint8_t child[POSITION_WIDTH], touched[16];
        for (int m = 0; m < moves[i].size(); ++m) {
            int count = 0;
            child_tokens(t, b, moves[i][m], child, touched, count);
            move_diff_at(t, child, touched, count, 0, diffs[i][static_cast<size_t>(m)]);
            if (children) std::memcpy(&child_boards[i][static_cast<size_t>(m) * POSITION_WIDTH], child, POSITION_WIDTH);
        }
    }
    // The last ply: one batch of expansions; each board's value is its best move's q.
    if (depth == 1) {
        std::vector<uint8_t> parents, kids;
        std::vector<MoveDiff> all;
        std::vector<size_t> index;
        std::vector<int> offset{0};
        for (size_t i = 0; i < n; ++i) {
            if (terminal[i]) continue;
            parents.insert(parents.end(), &tokens[i * POSITION_WIDTH], &tokens[i * POSITION_WIDTH] + POSITION_WIDTH);
            for (MoveDiff d : diffs[i]) {
                d.parent = static_cast<int32_t>(index.size());
                all.push_back(d);
            }
            if (children) kids.insert(kids.end(), child_boards[i].begin(), child_boards[i].end());
            index.push_back(i);
            offset.push_back(static_cast<int>(all.size()));
        }
        if (index.empty()) return;
        std::vector<float> v(index.size()), q(all.size());
        net_.expand(parents.data(), static_cast<int>(index.size()), kids.data(), all.data(),
                    static_cast<int>(all.size()), v.data(), q.data());
        expansions += static_cast<int64_t>(index.size());
        for (size_t k = 0; k < index.size(); ++k) {
            float best = -2 * MATE;
            for (int m = offset[k]; m < offset[k + 1]; ++m) best = std::max(best, logit(q[static_cast<size_t>(m)]));
            values[index[k]] = best;
        }
        return;
    }
    // Deeper: every child, one level further down; a board's value is its best child's, negated.
    std::vector<chess::Board> next;
    std::vector<size_t> owner;
    for (size_t i = 0; i < n; ++i) {
        if (terminal[i]) continue;
        for (int m = 0; m < moves[i].size(); ++m) {
            next.push_back(boards[i]);
            next.back().makeMove(moves[i][m]);
            owner.push_back(i);
        }
    }
    std::vector<float> child_values;
    search(next, depth - 1, child_values, expansions);
    std::vector<float> best(n, -2 * MATE);
    for (size_t c = 0; c < next.size(); ++c) best[owner[c]] = std::max(best[owner[c]], negate_value(child_values[c]));
    for (size_t i = 0; i < n; ++i)
        if (!terminal[i]) values[i] = best[i];
}

MinimaxResult Minimax::run(const chess::Board& root, int depth) {
    MinimaxResult result;
    chess::Movelist moves;
    playable_moves(root, moves);
    result.best = chess::Move(chess::Move::NO_MOVE);
    if (moves.empty()) return result;
    std::vector<float> value(static_cast<size_t>(moves.size()));
    if (depth <= 1) {  // the network's q of each root move
        uint8_t tokens[POSITION_WIDTH], child[POSITION_WIDTH], touched[16];
        encode(root, tokens, EpMode::Legal);
        std::vector<MoveDiff> diffs(static_cast<size_t>(moves.size()));
        std::vector<uint8_t> kids(static_cast<size_t>(moves.size()) * POSITION_WIDTH);
        for (int m = 0; m < moves.size(); ++m) {
            int count = 0;
            child_tokens(tokens, root, moves[m], child, touched, count);
            move_diff_at(tokens, child, touched, count, 0, diffs[static_cast<size_t>(m)]);
            std::memcpy(&kids[static_cast<size_t>(m) * POSITION_WIDTH], child, POSITION_WIDTH);
        }
        float v = 0;
        std::vector<float> q(diffs.size());
        net_.expand(tokens, 1, kids.data(), diffs.data(), static_cast<int>(diffs.size()), &v, q.data());
        result.expansions = 1;
        for (size_t m = 0; m < q.size(); ++m) value[m] = logit(q[m]);
    } else {
        for (int m = 0; m < moves.size(); ++m) {  // each root move alone, so every level is one GPU-sized batch
            std::vector<chess::Board> c{root};
            c[0].makeMove(moves[m]);
            std::vector<float> v;
            search(c, depth - 1, v, result.expansions);
            value[static_cast<size_t>(m)] = negate_value(v[0]);
        }
    }
    float best = -4 * MATE;
    for (int m = 0; m < moves.size(); ++m) {
        result.moves.emplace_back(moves[m], value[static_cast<size_t>(m)]);
        if (value[static_cast<size_t>(m)] > best) {
            best = value[static_cast<size_t>(m)];
            result.best = moves[m];
        }
    }
    result.value = best;
    return result;
}

}  // namespace hybrid
