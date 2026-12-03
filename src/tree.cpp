#include "tree.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace hybrid {

void Tree::clear() {
    nodes_.clear();
    edges_.clear();
    free_nodes_.clear();
    for (auto& list : free_blocks_) list.clear();
    cache_.clear();
    live_nodes_ = live_edge_slots_ = 0;
    root = -1;
}

uint32_t Tree::take_block(int edges) {
    const int cls = size_class(std::max(edges, 1));
    if (cls >= static_cast<int>(free_blocks_.size())) throw std::length_error("too many edges for one node");
    live_edge_slots_ += static_cast<size_t>(cls * 4);
    auto& list = free_blocks_[static_cast<size_t>(cls)];
    if (!list.empty()) {
        const uint32_t first = list.back();
        list.pop_back();
        return first;
    }
    const uint32_t first = static_cast<uint32_t>(edges_.size());
    edges_.resize(edges_.size() + static_cast<size_t>(cls * 4));
    return first;
}

void Tree::give_block(uint32_t first, int capacity) {
    free_blocks_[static_cast<size_t>(capacity / 4)].push_back(first);
    live_edge_slots_ -= static_cast<size_t>(capacity);
}

int32_t Tree::new_node(int edges, int32_t parent, uint16_t slot) {
    int32_t index;
    if (!free_nodes_.empty()) {
        index = free_nodes_.back();
        free_nodes_.pop_back();
    } else {
        index = static_cast<int32_t>(nodes_.size());
        nodes_.emplace_back();
    }
    Node& n = nodes_[static_cast<size_t>(index)];
    std::memset(&n, 0, sizeof(Node));
    n.parent = parent;
    n.parent_slot = slot;
    n.edge_count = static_cast<uint16_t>(edges);
    n.first_edge = take_block(edges);
    n.capacity = static_cast<uint16_t>(rounded(std::max(edges, 1)));
    n.depth = parent < 0 ? 0 : static_cast<uint16_t>(nodes_[static_cast<size_t>(parent)].depth + 1);
    n.live = 1;
    ++live_nodes_;
    return index;
}

void Tree::free_subtree(int32_t index) {
    std::vector<int32_t> stack{index};
    while (!stack.empty()) {
        const int32_t i = stack.back();
        stack.pop_back();
        Node& n = nodes_[static_cast<size_t>(i)];
        const Edge* e = &edges_[n.first_edge];
        for (int k = 0; k < n.edge_count; ++k)
            if (e[k].state == EXPANDED) stack.push_back(e[k].child);
        auto it = cache_.find(n.hash);
        if (it != cache_.end() && it->second == i) cache_.erase(it);
        give_block(n.first_edge, n.capacity);
        n.live = 0;
        free_nodes_.push_back(i);
        --live_nodes_;
    }
}

void Tree::resize_edges(int32_t index, int edges) {
    Node& before = nodes_[static_cast<size_t>(index)];
    const int keep = std::min<int>(before.edge_count, edges);
    const uint32_t old_first = before.first_edge;
    const int old_capacity = before.capacity;
    const uint32_t first = take_block(edges);  // may grow edges_, but nodes_ stays put
    Node& n = nodes_[static_cast<size_t>(index)];
    std::copy(edges_.begin() + old_first, edges_.begin() + old_first + keep, edges_.begin() + first);
    give_block(old_first, old_capacity);
    n.first_edge = first;
    n.edge_count = static_cast<uint16_t>(edges);
    n.capacity = static_cast<uint16_t>(rounded(std::max(edges, 1)));
}

void Tree::path(int32_t index, std::vector<uint16_t>& moves) const {
    moves.clear();
    for (int32_t i = index; nodes_[static_cast<size_t>(i)].parent >= 0; i = nodes_[static_cast<size_t>(i)].parent) {
        const Node& n = nodes_[static_cast<size_t>(i)];
        moves.push_back(edges_[nodes_[static_cast<size_t>(n.parent)].first_edge + n.parent_slot].move);
    }
    std::reverse(moves.begin(), moves.end());
}

void Tree::replay(const chess::Board& root_board, int32_t index, chess::Board& board) const {
    std::vector<uint16_t> moves;
    moves.reserve(64);
    path(index, moves);
    board = root_board;
    for (uint16_t m : moves) board.makeMove(chess::Move(m));
}

}  // namespace hybrid
