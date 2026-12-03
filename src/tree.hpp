// The search tree (docs/search.md sections 5b and 6): nodes and edge blocks in arenas with free lists,
// a storage budget in bytes, the expansion cache, and board replay. Boards are never stored.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "../third_party/chess.hpp"

namespace hybrid {

enum EdgeState : uint8_t {
    PRIOR,      // only q, from the parent's expansion
    PROBED,     // q and V(child): mu blends them
    EXPANDED,   // child is a node
    COLLAPSED,  // the subtree was freed; mu, sigma, trend and effort summarise it
    TAIL,       // the moves not stored; mu = best dropped q. Getting effort re-expands the parent
    PROVEN,     // exact value (mate, draw, or a proven subtree that was freed)
};
enum EdgeFlag : uint8_t { CAPTURE = 1, CHECK = 2, PROMOTION = 4, INFLIGHT = 8 };  // INFLIGHT: in a batch on the GPU

// 24 bytes. Values are logits in the parent's view.
struct Edge {
    uint16_t move;   // chess::Move raw value (0 for the tail)
    uint8_t flags;
    uint8_t state;
    float q;         // the prior, from the parent's expansion
    float mu, sigma; // current belief (for EXPANDED: kept equal to the child's, negated)
    float trend;     // for COLLAPSED: the subtree's trend, parent's view
    union {
        int32_t child;         // EXPANDED: node index
        float summary_effort;  // COLLAPSED: effort the freed subtree had received
    };
};

struct Node {
    uint64_t hash;
    int32_t parent;        // -1 for the root
    uint16_t parent_slot;  // index of the edge in the parent's block (slots never move)
    uint16_t edge_count;
    uint32_t first_edge;
    uint16_t capacity;     // edges in the block (a size class)
    uint16_t depth;        // plies from the root
    uint16_t expanded;     // children that are nodes (for the beam cap)
    uint8_t proven;
    uint8_t live;
    uint8_t dirty;         // waiting for the batch's backup
    uint8_t touched;       // got effort since the last redistribution
    float v, complexity;   // logit V(n); |v - max q|
    float mu, sigma;       // belief about n's minimax value, n's view
    float effort;          // cost units spent in the subtree, this node's expansion included
    float reach;           // the best action key in the subtree, relative to the node's own weight
    float mu_snap, effort_snap, trend, volatility;  // redistribution (section 9)
    float summary_mu, summary_sigma, summary_effort;  // the collapsed summary this node was rebuilt from
};

class Tree {
public:
    // Bytes counted per node and per edge slot: the records plus their share of the cache and the heap.
    static constexpr size_t NODE_BYTES = sizeof(Node) + 48;
    static constexpr size_t EDGE_BYTES = sizeof(Edge) + 24;
    static constexpr int MAX_EDGES = 256;

    explicit Tree(size_t budget_bytes = size_t{256} << 20) : budget_(budget_bytes) {}

    void clear();
    void set_budget(size_t bytes) { budget_ = bytes; }
    size_t budget() const { return budget_; }
    size_t used() const { return live_nodes_ * NODE_BYTES + live_edge_slots_ * EDGE_BYTES; }
    size_t live_nodes() const { return live_nodes_; }
    // Whether `nodes` more nodes with `edges` more edge slots fit in the budget.
    bool fits(size_t nodes, size_t edges) const {
        return used() + nodes * NODE_BYTES + rounded(static_cast<int>(edges)) * EDGE_BYTES <= budget_;
    }

    // A node with a block of `edges` edges (uninitialised), linked under (parent, slot). Edges are not
    // touched; the caller fills them.
    int32_t new_node(int edges, int32_t parent, uint16_t slot);
    // Frees the node and every node below it, and their cache entries.
    void free_subtree(int32_t node);
    // Gives the node a block of `edges` edges, keeping the first min(old, edges) in their slots.
    void resize_edges(int32_t node, int edges);

    Node& node(int32_t i) { return nodes_[static_cast<size_t>(i)]; }
    const Node& node(int32_t i) const { return nodes_[static_cast<size_t>(i)]; }
    Edge* edges(int32_t i) { return &edges_[nodes_[static_cast<size_t>(i)].first_edge]; }
    const Edge* edges(int32_t i) const { return &edges_[nodes_[static_cast<size_t>(i)].first_edge]; }
    Edge& parent_edge(int32_t i) { return edges(node(i).parent)[node(i).parent_slot]; }
    size_t node_slots() const { return nodes_.size(); }
    size_t edge_slots() const { return edges_.size(); }

    // The moves from the root to `node` (in order).
    void path(int32_t node, std::vector<uint16_t>& moves) const;
    // `board` set to the root board, then the moves to `node` played.
    void replay(const chess::Board& root_board, int32_t node, chess::Board& board) const;

    // Expansion cache: position hash -> a live node with the network's outputs for it.
    int32_t cached(uint64_t hash) const {
        auto it = cache_.find(hash);
        return it == cache_.end() ? -1 : it->second;
    }
    void remember(uint64_t hash, int32_t node) { cache_.emplace(hash, node); }

    int32_t root = -1;

private:
    static int size_class(int edges) { return (edges + 3) / 4; }
    static size_t rounded(int edges) { return static_cast<size_t>(size_class(edges) * 4); }
    uint32_t take_block(int edges);
    void give_block(uint32_t first, int capacity);

    size_t budget_;
    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    std::vector<int32_t> free_nodes_;
    std::vector<std::vector<uint32_t>> free_blocks_ = std::vector<std::vector<uint32_t>>(MAX_EDGES / 4 + 1);
    std::unordered_map<uint64_t, int32_t> cache_;
    size_t live_nodes_ = 0, live_edge_slots_ = 0;
};

}  // namespace hybrid
