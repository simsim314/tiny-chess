// plenty: UCI engine. PlentyChess j1 net (net.h, AVX2) + lazy PUCT search on N threads.
//
// Search (as psearch.cpp / the lc0 `lazy` plugin): a node's first visit evaluates only its value; later visits back
// the same value up again for free; the visit that finds it with >= ExpandVisits visits expands it (the side net
// scores every move, policy = softmax(logit(E(v + d)) / temp), violent children x vmult). PUCT per head (16 sets).
// Threads descend the shared tree concurrently with virtual loss (an edge in flight counts as a lost visit); a child
// is created by the thread that claims its edge, an expansion by the thread that claims the node.
// Accumulators: kept for expanded nodes (up to Hash MB); a new node's accumulator is built from the nearest stored
// ancestor's by the piece changes in between.
//
//   plenty                                  UCI
//   plenty search --nodes N [--params F] [--threads T] [--movetime MS]    positions on stdin ("fen" or "id<TAB>fen"),
//                                           one JSON line each (as psearch search)
//   plenty eval                             per position: head, v, every move: uci, child bit, d, q, p (temp 1)
#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include "net.h"
#include "syzygy.h"
#ifndef DEFAULT_SYZYGY
#define DEFAULT_SYZYGY "syzygy/3-4"
#endif
#ifdef PLENTY_GPU
#include <array>
#include "gpu.h"
#endif

#ifndef DEFAULT_NET
#define DEFAULT_NET "net/net-j1.bin"
#endif

using Clock = std::chrono::steady_clock;

// ---- rules ------------------------------------------------------------------------------------------------------

static uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t hash_of(const Position& pos) {
    uint64_t h = pos.sideToMove() == Color::White ? 1 : 2;
    for (Square sq : pos.piecesBB()) h ^= mix(ordinal(sq) * 16 + ordinal(pos.pieceAt(sq)) + 7);
    h ^= mix(1000 + (uint64_t)pos.castlingRights());
    if (pos.epSquare() != Square::none()) h ^= mix(2000 + ordinal(pos.epSquare()));
    return h;
}

static bool insufficient(const Position& pos) {
    const int n = pos.piecesBB().count();
    if (n == 2) return true;
    if (n == 3) {
        for (Color c : {Color::White, Color::Black})
            if (pos.piecesBB(Piece(PieceType::Knight, c)).any() || pos.piecesBB(Piece(PieceType::Bishop, c)).any()) return true;
    }
    return false;
}

// ---- tree -------------------------------------------------------------------------------------------------------

struct Params { float cpuct = 2.3f, factor = 5.88f, fpu = 0.9f, temp = 0.84f, vmult = 1.0f; };

constexpr double WS = 16777216.0;   // fixed point scale of w
static const bool CHECK = getenv("PLENTY_CHECK") != nullptr;
static std::atomic<long> check_n{0}, check_bad{0};

// a node's visit statistics live in the edge that leads to it (the root has a pseudo-edge)
struct Node {
    uint64_t hash;
    float q, vraw;                 // own value in [-1, 1] (side to move); the network's output
    int32_t first_edge, acc;
    uint16_t count;
    std::atomic<uint8_t> state;    // 0 valued, 1 expanded, 2 terminal, 3 being expanded
    uint8_t head;
};

struct Edge {
    Move move;
    float p;
    float v0;                      // child-values mode: the child's network value (its side to move), set at expansion
    uint8_t head0;                 // the child's head for v0; 255 = unknown (side-net expansion)
    std::atomic<int32_t> child;    // -1 none, -2 being created (children are created in edge order: a prefix)
    std::atomic<float> q;          // the parent's view of the child: -w / n, refreshed by every backup
    std::atomic<uint64_t> nv;      // low 32 bits: the child's finished visits; high 32: visits in flight
    std::atomic<int64_t> w;        // sum of the child's backed-up values (its side to move's view) x WS
    uint32_t n() const { return (uint32_t)nv.load(std::memory_order_relaxed); }
};
constexpr uint64_t VL1 = 1ull << 32;

template <class T> static T* reserve_mem(size_t n) {
    void* p = mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
    return (T*)p;
}

struct Search {
    // settings
    Params params[NH];
    int threads = 6, expand_visits = 4;
    // uncertainty temperatures for violent nodes (head >= 8: in check, or a winning capture / promotion available):
    // vtemp: their network value is still used but flattened, q = 2 E(v / vtemp) - 1; vptemp: their policy
    // temperature is the head's temp x vptemp (flatter priors over their moves). 1 = as other nodes
    float vtemp = 1.0f, vptemp = 1.0f;
    float qv(float v, int head) const { return 2.0f * expected_score(head >= 8 ? v / vtemp : v) - 1.0f; }
    bool child_values = false;         // expansions value every child with the network (priors from the values;
                                       // a child's first visit then needs no evaluation)
    size_t node_cap = 30'000'000, edge_cap = 240'000'000, acc_cap = 1024ull * 1024 * 1024 / sizeof(Acc);

    // storage
    Node* nodes = nullptr;
    Edge* edges = nullptr;
    Acc* accs = nullptr;
    std::atomic<int64_t> n_nodes{0}, n_edges{0}, n_accs{0};
    std::atomic<bool> stop{false}, full{false};
    std::atomic<int64_t> evals{0}, expansions{0}, tbhits{0}, child_evals{0};

    struct Kid { Move m; float lg; bool vio; float v0; uint8_t head0; };

    void set_value(Node& nd, float v, int head) {
        nd.vraw = v;
        nd.q = qv(v, head);
        nd.head = (uint8_t)head;
        nd.state.store(0, std::memory_order_relaxed);
    }

    Position root;
    std::vector<uint64_t> game_hist;   // positions since the last irreversible move, root included

    void alloc() {
        if (!nodes) {
            nodes = reserve_mem<Node>(node_cap);
            edges = reserve_mem<Edge>(edge_cap);
        }
    }
    void set_accs(size_t mb) {
        if (accs) munmap(accs, acc_cap * sizeof(Acc));
        acc_cap = std::max<size_t>(16, mb * 1024 * 1024 / sizeof(Acc));
        accs = reserve_mem<Acc>(acc_cap);
    }

    int32_t new_acc() {
        const int64_t i = n_accs.fetch_add(1, std::memory_order_relaxed);
        return i < (int64_t)acc_cap ? (int32_t)i : -1;
    }

    // a new node at `pos` (hist: positions on the path, for repetitions); terminal nodes are complete, otherwise
    // `need_eval` is set and its value must be filled in
    int32_t make_node(const Position& pos, const std::vector<uint64_t>& hist, bool& need_eval) {
        need_eval = false;
        const int64_t i = n_nodes.fetch_add(1, std::memory_order_relaxed);
        if (i >= (int64_t)node_cap - 1) { full = true; stop = true; n_nodes.fetch_sub(1); return -1; }
        Node& nd = nodes[i];
        nd.hash = hash_of(pos);
        nd.first_edge = -1;
        nd.acc = -1;
        nd.count = 0;
        nd.head = 0;
        nd.vraw = 0;
        bool any = false;
        movegen::forEachLegalMove(pos, [&](Move) { any = true; });
        bool draw = pos.rule50Counter() >= 100 || insufficient(pos);
        if (!draw)
            for (size_t k = hist.size(); k-- > 0;) if (hist[k] == nd.hash) { draw = true; break; }
        int tbw = 0;
        bool tb_ok = false;
        if (any && !draw && (int)pos.piecesBB().count() <= tb::max_pieces()) tbw = tb::probe_wdl(pos, tb_ok);
        if (!any) { nd.q = pos.isCheck() ? -1.0f : 0.0f; nd.state.store(2, std::memory_order_relaxed); }
        else if (draw) { nd.q = 0.0f; nd.state.store(2, std::memory_order_relaxed); }
        else if (tb_ok) {   // tablebase: exact result (wins/losses the 50-move rule turns into draws count as draws)
            nd.q = tbw == 2 ? 1.0f : tbw == -2 ? -1.0f : 0.0f;
            nd.state.store(2, std::memory_order_relaxed);
            tbhits.fetch_add(1, std::memory_order_relaxed);
        }
        else need_eval = true;
        return (int32_t)i;
    }

    // a new node at `pos`, valued on the CPU; its accumulator from `from` (position fpos)
    int32_t make(const Position& pos, const Position& fpos, const Acc& from, const std::vector<uint64_t>& hist, Acc& tmp,
                 const Edge* known = nullptr) {
        bool need = false;
        const int32_t i = make_node(pos, hist, need);
        if (i >= 0 && need && known && known->head0 != 255) { set_value(nodes[i], known->v0, known->head0); return i; }
        if (i >= 0 && need) {
            Node& nd = nodes[i];
            acc_from(fpos, from, pos, tmp);
            if (CHECK) {   // PLENTY_CHECK=1: the incremental accumulator must equal a rebuild
                Acc b;
                acc_full(pos, b);
                check_n++;
                if (memcmp(tmp.v, b.v, sizeof b.v)) check_bad++;
            }
            const int head = head_of(pos);
            if (CHECK) { check_n++; if (head != (pos.piecesBB().count() - 2) / 4 + 8 * (violent_ref(pos) ? 1 : 0)) check_bad++; }
            const float v = evaluate(tmp, pos.sideToMove() == Color::White ? 0 : 1, head);
            nd.vraw = v;
            nd.q = qv(v, head);
            nd.head = (uint8_t)head;
            nd.state.store(0, std::memory_order_relaxed);
            evals.fetch_add(1, std::memory_order_relaxed);
        }
        return i;
    }

    // expand node idx at pos on the CPU (its accumulator from `from`)
    bool expand(int32_t idx, const Position& pos, const Position& fpos, const Acc& from, Acc& tmp) {
        Node& nd = nodes[idx];
        Acc* a = &tmp;
        const int32_t slot = new_acc();
        if (slot >= 0) a = &accs[slot];
        acc_from(fpos, from, pos, *a);
        if (child_values) return expand_exact(idx, pos, *a, slot);
        float act[64];
        evaluate(*a, pos.sideToMove() == Color::White ? 0 : 1, nd.head, act);
        return expand_moves(idx, pos, act, slot);
    }

    // the child's head and row changes: kid k of pos (the move and its violent flag)
    static Kid kid_of(const Position& pos, Move m, Position& ch) {
        ch = pos;
        ch.doMove(m);
        const bool vio = violent(ch);
        return {m, 0.0f, vio, 0.0f, (uint8_t)((ch.piecesBB().count() - 2) / 4 + 8 * (vio ? 1 : 0))};
    }

    // expansion on the CPU with every child valued by the network (a: the node's accumulator)
    bool expand_exact(int32_t idx, const Position& pos, const Acc& a, int32_t slot) {
        Kid ms[256];
        int cnt = 0;
        Acc t;
        movegen::forEachLegalMove(pos, [&](Move m) {
            Position ch;
            Kid k = kid_of(pos, m, ch);
            acc_from(pos, a, ch, t);
            k.v0 = evaluate(t, ch.sideToMove() == Color::White ? 0 : 1, k.head0);
            k.lg = logit(expected_score(-k.v0));
            ms[cnt++] = k;
        });
        child_evals.fetch_add(cnt, std::memory_order_relaxed);
        return publish(idx, pos, ms, cnt, slot);
    }

    // the moves of node idx from its head's a1, a2 (act): side net, policy, edges; publishes state 1 at the end
    bool expand_moves(int32_t idx, const Position& pos, const float* act, int32_t slot) {
        Node& nd = nodes[idx];
        float zpos[32];
        const int stm_c = pos.sideToMove() == Color::White ? 0 : 1;
        side_pos(act, nd.head, zpos);
        const Enc e0 = enc_of(pos, stm_c), e1 = enc_of(pos, 1 - stm_c);
        Kid ms[256];
        int cnt = 0;
        movegen::forEachLegalMove(pos, [&](Move m) {
            Position ch = pos;
            ch.doMove(m);
            int a0[4], r0[4], a1[4], r1[4], na0, nr0, na1, nr1;
            move_delta(pos, m, e0, a0, na0, r0, nr0);
            move_delta(pos, m, e1, a1, na1, r1, nr1);
            const bool vio = violent(ch);
            if (CHECK) {   // the move's rows and the violent flag must equal the reference computations
                int b0[16], q0[16], b1[16], q1[16], nb0, nq0, nb1, nq1;
                delta(pos, ch, e0, b0, nb0, q0, nq0, 16);
                delta(pos, ch, e1, b1, nb1, q1, nq1, 16);
                auto eq = [](int* x, int nx, int* y, int ny) { std::sort(x, x + nx); std::sort(y, y + ny); return nx == ny && std::equal(x, x + nx, y); };
                check_n++;
                if (!eq(a0, na0, b0, nb0) || !eq(r0, nr0, q0, nq0) || !eq(a1, na1, b1, nb1) || !eq(r1, nr1, q1, nq1) || vio != violent_ref(ch))
                    check_bad++;
            }
            const float d = side_d(zpos, nd.head, vio, a0, na0, r0, nr0, a1, na1, r1, nr1);
            ms[cnt++] = {m, logit(expected_score(nd.vraw + d)), vio, 0.0f, 255};
        });
        return publish(idx, pos, ms, cnt, slot);
    }

    // the node's edges from its moves' logits (policy = softmax(lg / temp), violent children x vmult); state 1 at the end
    bool publish(int32_t idx, const Position& pos, const Kid* ms, int cnt, int32_t slot) {
        (void)pos;
        Node& nd = nodes[idx];
        const Params& P = params[nd.head];
        float top = -1e30f;
        for (int k = 0; k < cnt; ++k) top = std::max(top, ms[k].lg);
        float p[256], sum = 0;
        const float temp = P.temp * (nd.head >= 8 ? vptemp : 1.0f);
        for (int k = 0; k < cnt; ++k) sum += p[k] = std::exp((ms[k].lg - top) / temp) * (ms[k].vio ? P.vmult : 1.0f);
        int order[256];
        for (int k = 0; k < cnt; ++k) order[k] = k;
        std::stable_sort(order, order + cnt, [&](int x, int y) { return p[x] > p[y]; });
        const int64_t fe = n_edges.fetch_add(cnt, std::memory_order_relaxed);
        if (fe + cnt > (int64_t)edge_cap) { full = true; stop = true; return false; }
        for (int k = 0; k < cnt; ++k) {
            Edge& e = edges[fe + k];
            e.move = ms[order[k]].m;
            e.p = p[order[k]] / sum;
            e.v0 = ms[order[k]].v0;
            e.head0 = ms[order[k]].head0;
            e.child.store(-1, std::memory_order_relaxed);
            e.nv.store(0, std::memory_order_relaxed);
            e.w.store(0, std::memory_order_relaxed);
            e.q.store(0, std::memory_order_relaxed);
        }
        nd.first_edge = (int32_t)fe;
        nd.count = (uint16_t)cnt;
        nd.acc = slot;
        expansions.fetch_add(1, std::memory_order_relaxed);
        nd.state.store(1, std::memory_order_release);
        return true;
    }

    int pick(const Node& nd, const Edge& in) {
        const Params& P = params[nd.head];
        const uint64_t inv = in.nv.load(std::memory_order_relaxed);
        const uint32_t n = (uint32_t)inv;
        const uint32_t visits = n + (uint32_t)(inv >> 32);   // own visit in flight included
        const float parent_q = n ? (float)(in.w.load(std::memory_order_relaxed) / WS / n) : 0.0f;
        const float cpuct = P.cpuct + P.factor * std::log1p(visits / 38739.0f);
        const float factor = cpuct * std::sqrt((float)std::max<uint32_t>(visits - 1, 1));
        float visited = 0, best_score = -1e30f;
        int best = -1, first_unvisited = -1;
        const Edge* es = edges + nd.first_edge;
        for (int k = 0; k < nd.count; ++k) {
            const Edge& e = es[k];
            const int32_t c = e.child.load(std::memory_order_relaxed);
            if (c == -1) { first_unvisited = k; break; }   // the rest are unvisited too
            const uint64_t env = e.nv.load(std::memory_order_relaxed);
            const uint32_t evl = (uint32_t)(env >> 32);
            visited += e.p;
            float q;
            uint32_t den;
            if (c >= 0) {
                const uint32_t en = (uint32_t)env;
                den = en + evl;
                if (!evl && en) q = e.q.load(std::memory_order_relaxed);
                else {
                    if (!den) den = 1;
                    q = (float)((-(double)e.w.load(std::memory_order_relaxed) / WS - evl) / den);
                }
            } else {
                if (skip_pending) continue;          // being created (waiting for the GPU): choose something else
                den = std::max<uint32_t>(evl, 1);
                q = -1.0f;
            }
            const float score = q + factor * e.p / (1.0f + den);
            if (score > best_score) { best_score = score; best = k; }
        }
        if (first_unvisited >= 0) {
            const float score = parent_q - P.fpu * std::sqrt(visited) + factor * es[first_unvisited].p;
            if (best < 0 || score > best_score || (score == best_score && first_unvisited < best)) best = first_unvisited;
        }
        return best;
    }

    Edge root_edge;                    // the root's statistics
#ifdef PLENTY_GPU
    static constexpr bool skip_pending = true;
#else
    static constexpr bool skip_pending = false;
#endif

    struct Ctx {
        std::vector<int32_t> path;
        std::vector<Edge*> pe;
        std::vector<uint64_t> hist;
        std::unique_ptr<Acc> tmp{new Acc};
        // a visit waiting for the GPU
        Position pos, apos;              // its leaf; the position of the nearest ancestor with a stored accumulator
        int32_t aslot = -1, node = -1, slot = -1;
        Edge* edge = nullptr;
        uint8_t kind = 0, head = 0;      // kind 0: a new node to value, 1: a node to expand
        std::vector<Kid> kids;           // child-values mode: the expansion's moves (their values come from the GPU)
        int kid_off = 0;                 // their requests' offset in the batch's child region
    };

    // pe[i] is the edge into path[i] (pe[0] = the root's pseudo-edge); v: the last node's side to move's view
    void backup(Ctx& cx, float v) {
        for (size_t i = cx.pe.size(); i-- > 0;) {
            Edge* e = cx.pe[i];
            const int64_t dw = (int64_t)std::llrint(v * WS);
            const int64_t w = e->w.fetch_add(dw, std::memory_order_relaxed) + dw;
            const uint32_t n = (uint32_t)e->nv.fetch_add(1 - VL1, std::memory_order_relaxed) + 1;  // one more finished, one less in flight
            e->q.store(-(float)((double)w / WS / n), std::memory_order_relaxed);
            v = -v;
        }
    }

    void visit(Ctx& cx) {
        cx.path.assign(1, 0);
        cx.pe.assign(1, &root_edge);
        cx.hist = game_hist;
        Position pos = root, apos = root;
        const Acc* anc = &accs[nodes[0].acc];
        int32_t idx = 0;
        root_edge.nv.fetch_add(VL1, std::memory_order_relaxed);
        uint8_t st;
        for (;;) {
            Node& nd = nodes[idx];
            st = nd.state.load(std::memory_order_acquire);
            if (st != 1) break;
            if (nd.acc >= 0) { anc = &accs[nd.acc]; apos = pos; }
            const int k = pick(nd, *cx.pe.back());
            Edge& e = edges[nd.first_edge + k];
            e.nv.fetch_add(VL1, std::memory_order_relaxed);
            cx.pe.push_back(&e);
            pos.doMove(e.move);
            int32_t c = e.child.load(std::memory_order_acquire);
            if (c == -1) {
                int32_t expect = -1;
                if (e.child.compare_exchange_strong(expect, -2, std::memory_order_acq_rel)) {
                    c = make(pos, apos, *anc, cx.hist, *cx.tmp, &e);
                    if (c < 0) {                     // out of memory: undo and stop
                        e.child.store(-1, std::memory_order_release);
                        cx.pe.pop_back();
                        e.nv.fetch_sub(VL1, std::memory_order_relaxed);
                        backup(cx, nodes[idx].q);
                        return;
                    }
                    e.child.store(c, std::memory_order_release);
                    cx.path.push_back(c);
                    backup(cx, nodes[c].q);
                    return;
                }
                c = expect;
            }
            while (c < 0) { _mm_pause(); c = e.child.load(std::memory_order_acquire); }
            cx.hist.push_back(nodes[c].hash);
            idx = c;
            cx.path.push_back(idx);
        }
        Node& nd = nodes[idx];
        if (st == 0 && cx.pe.back()->n() >= (uint32_t)expand_visits) {
            uint8_t expect = 0;
            if (nd.state.compare_exchange_strong(expect, 3, std::memory_order_acq_rel))
                if (!expand(idx, pos, apos, *anc, *cx.tmp)) nd.state.store(0, std::memory_order_release);
        }
        backup(cx, nd.q);
    }

    struct Limits { long nodes = 0; double ms = 0; bool infinite = false; };

#ifdef PLENTY_GPU
    // ---- GPU: visits are gathered into batches; new nodes and expansions are valued on the GPU ----
    int batch = 16, max_collisions = 16;
    static constexpr int PMAX = 64, CMAX = 8192;   // a batch's requests: nodes in [0, PMAX), children after
    size_t slot_cap = 0;
    std::atomic<int64_t> n_slots{0};
    std::vector<std::array<Enc, 2>> slot_enc;    // the encodings of each GPU accumulator slot
    std::vector<GpuBatch*> gbs;                  // one per thread
    std::atomic<int64_t> collisions{0}, batches{0};

    int32_t new_slot() {
        const int64_t i = n_slots.fetch_add(1, std::memory_order_relaxed);
        return i < (int64_t)slot_cap ? (int32_t)i : -1;
    }

    void undo(Ctx& cx) { for (Edge* e : cx.pe) e->nv.fetch_sub(VL1, std::memory_order_relaxed); }

    // 0: finished (backed up), 1: collision (virtual loss undone), 2: waiting for the GPU (cx holds it)
    int descend_gpu(Ctx& cx) {
        cx.path.assign(1, 0);
        cx.pe.assign(1, &root_edge);
        cx.hist = game_hist;
        Position pos = root;
        cx.apos = root;
        cx.aslot = nodes[0].acc;
        int32_t idx = 0;
        root_edge.nv.fetch_add(VL1, std::memory_order_relaxed);
        uint8_t st;
        for (;;) {
            Node& nd = nodes[idx];
            st = nd.state.load(std::memory_order_acquire);
            if (st != 1) break;
            if (nd.acc >= 0) { cx.aslot = nd.acc; cx.apos = pos; }
            const int k = pick(nd, *cx.pe.back());
            if (k < 0) { undo(cx); return 1; }  // every child is waiting for the GPU
            Edge& e = edges[nd.first_edge + k];
            e.nv.fetch_add(VL1, std::memory_order_relaxed);
            cx.pe.push_back(&e);
            pos.doMove(e.move);
            int32_t c = e.child.load(std::memory_order_acquire);
            if (c == -1) {
                int32_t expect = -1;
                if (e.child.compare_exchange_strong(expect, -2, std::memory_order_acq_rel)) {
                    bool need = false;
                    c = make_node(pos, cx.hist, need);
                    if (c < 0) {
                        e.child.store(-1, std::memory_order_release);
                        cx.pe.pop_back();
                        e.nv.fetch_sub(VL1, std::memory_order_relaxed);
                        backup(cx, nodes[idx].q);
                        return 0;
                    }
                    if (need && e.head0 != 255) { set_value(nodes[c], e.v0, e.head0); need = false; }   // valued at expansion
                    if (!need) { e.child.store(c, std::memory_order_release); backup(cx, nodes[c].q); return 0; }
                    cx.kind = 0; cx.node = c; cx.edge = &e; cx.pos = pos; cx.head = (uint8_t)head_of(pos);
                    return 2;
                }
                c = expect;
            }
            if (c < 0) { undo(cx); return 1; }  // another visit is creating this child
            cx.hist.push_back(nodes[c].hash);
            idx = c;
            cx.path.push_back(idx);
        }
        Node& nd = nodes[idx];
        if (st == 0 && cx.pe.back()->n() >= (uint32_t)expand_visits) {
            uint8_t expect = 0;
            if (nd.state.compare_exchange_strong(expect, 3, std::memory_order_acq_rel)) {
                cx.kind = 1; cx.node = idx; cx.pos = pos; cx.head = nd.head;
                return 2;
            }
        }
        backup(cx, nd.q);
        return 0;
    }

    void fill_req(Ctx& cx, GpuReq& r) {
        const int32_t dst = cx.kind == 1 ? new_slot() : -1;
        cx.slot = dst;
        for (int c = 0; c < 2; ++c) {
            const Enc e = enc_of(cx.pos, c);
            int add[16], rem[16], na, nr;
            if (cx.aslot >= 0 && same(e, slot_enc[cx.aslot][c]) && delta(cx.apos, cx.pos, e, add, na, rem, nr, 16) && na + nr <= 16) {
                r.src[c] = cx.aslot;
                r.nadd[c] = (uint8_t)na;
                r.nrem[c] = (uint8_t)nr;
                for (int k = 0; k < na; ++k) r.rows[c][k] = add[k];
                for (int k = 0; k < nr; ++k) r.rows[c][na + k] = rem[k];
            } else {
                r.src[c] = -1;
                r.nadd[c] = (uint8_t)feats(cx.pos, e, r.rows[c]);
                r.nrem[c] = 0;
            }
            if (dst >= 0) slot_enc[dst][c] = e;
        }
        r.dst = dst;
        r.stm = cx.pos.sideToMove() == Color::White ? 0 : 1;
        r.head = cx.head;
        r.want_a = cx.kind == 1 && !child_values;
        r.flags = cx.kind == 1 && child_values ? 1 : 0;   // child-values expansion: store the accumulator only
    }

    // child-values expansion: one request per legal move of cx.pos, each from the node's new slot (cx.slot) plus the
    // move's rows (a view whose king encoding changes, or no slot: all of the child's features); returns the count
    int fill_kids(Ctx& cx, GpuReq* out) {
        cx.kids.clear();
        Enc pe[2] = {enc_of(cx.pos, 0), enc_of(cx.pos, 1)};
        movegen::forEachLegalMove(cx.pos, [&](Move m) {
            Position ch;
            const Kid k = kid_of(cx.pos, m, ch);
            GpuReq& r = out[cx.kids.size()];
            for (int c = 0; c < 2; ++c) {
                const Enc ce = enc_of(ch, c);
                if (cx.slot >= 0 && same(ce, pe[c])) {
                    int add[4], rem[4], na, nr;
                    move_delta(cx.pos, m, pe[c], add, na, rem, nr);
                    r.src[c] = cx.slot;
                    r.nadd[c] = (uint8_t)na;
                    r.nrem[c] = (uint8_t)nr;
                    for (int j = 0; j < na; ++j) r.rows[c][j] = add[j];
                    for (int j = 0; j < nr; ++j) r.rows[c][na + j] = rem[j];
                } else {
                    r.src[c] = -1;
                    r.nadd[c] = (uint8_t)feats(ch, ce, r.rows[c]);
                    r.nrem[c] = 0;
                }
            }
            r.dst = -1;
            r.stm = ch.sideToMove() == Color::White ? 0 : 1;
            r.head = k.head0;
            r.want_a = 0;
            r.flags = 0;
            cx.kids.push_back(k);
        });
        return (int)cx.kids.size();
    }

    std::atomic<long> gcheck_n{0}, gcheck_bad{0};
    std::atomic<double> gcheck_maxdv{0};

    void finish_gpu(Ctx& cx, const GpuOut& out, const GpuOut* kid_outs) {
        Node& nd = nodes[cx.node];
        if (cx.kind == 1 && child_values) {
            const int cnt = (int)cx.kids.size();
            for (int k = 0; k < cnt; ++k) {
                Kid& kd = cx.kids[k];
                kd.v0 = kid_outs[cx.kid_off + k].v;
                kd.lg = logit(expected_score(-kd.v0));
                if (CHECK) {   // the GPU's child value must equal the CPU's
                    Position ch = cx.pos;
                    ch.doMove(kd.m);
                    Acc a;
                    acc_full(ch, a);
                    const double dv = std::fabs(evaluate(a, ch.sideToMove() == Color::White ? 0 : 1, kd.head0) - kd.v0);
                    gcheck_n++;
                    if (dv > 0.01) gcheck_bad++;
                    double m = gcheck_maxdv.load();
                    while (dv > m && !gcheck_maxdv.compare_exchange_weak(m, dv)) {}
                }
            }
            child_evals.fetch_add(cnt, std::memory_order_relaxed);
            if (!publish(cx.node, cx.pos, cx.kids.data(), cnt, cx.slot)) nd.state.store(0, std::memory_order_release);
            backup(cx, nd.q);
            return;
        }
        if (CHECK) {   // the GPU's value (and a1, a2) must equal the CPU's
            Acc a;
            acc_full(cx.pos, a);
            float act[64];
            const float v = evaluate(a, cx.pos.sideToMove() == Color::White ? 0 : 1, cx.head, act);
            double dv = std::fabs(v - out.v);
            if (cx.kind == 1) for (int i = 0; i < 64; ++i) dv = std::max(dv, 1000.0 * std::fabs(act[i] - out.a[i]));
            gcheck_n++;
            if (dv > 0.01) gcheck_bad++;
            double m = gcheck_maxdv.load();
            while (dv > m && !gcheck_maxdv.compare_exchange_weak(m, dv)) {}
        }
        if (cx.kind == 0) {
            nd.vraw = out.v;
            nd.q = qv(out.v, cx.head);
            nd.head = cx.head;
            nd.state.store(0, std::memory_order_relaxed);
            evals.fetch_add(1, std::memory_order_relaxed);
            cx.edge->child.store(cx.node, std::memory_order_release);
        } else if (!expand_moves(cx.node, cx.pos, out.a, cx.slot)) nd.state.store(0, std::memory_order_release);
        backup(cx, nd.q);
    }

    // two batches per thread: one is gathered on the CPU while the other is evaluated on the GPU
    void worker_gpu(int t, const Limits& lim) {
        GpuBatch* gb[2] = {gbs[2 * t], gbs[2 * t + 1]};
        std::vector<Ctx> cxs[2] = {std::vector<Ctx>(batch), std::vector<Ctx>(batch)};
        for (auto& v : cxs) for (Ctx& cx : v) { cx.path.reserve(256); cx.pe.reserve(256); cx.hist.reserve(512); }
        for (auto& v : cxs) for (Ctx& cx : v) cx.kids.reserve(256);
        int pending[2] = {0, 0}, pending_kids[2] = {0, 0};
        const int max_tries = child_values ? std::max(64, 8 * batch) : 4 * batch;
        auto gather = [&](int b) {
            GpuReq* reqs = gpu_reqs(gb[b]);
            int n = 0, coll = 0, tries = 0, nk = 0;
            while (n < batch && nk + 256 <= CMAX && !stop.load(std::memory_order_relaxed)) {
                Ctx& cx = cxs[b][n];
                const int r = descend_gpu(cx);
                if (r == 2) {
                    fill_req(cx, reqs[n]);
                    if (cx.kind == 1 && child_values) { cx.kid_off = nk; nk += fill_kids(cx, reqs + PMAX + nk); }
                    ++n;
                }
                else if (r == 1 && ++coll >= max_collisions) break;
                if (++tries >= max_tries) break;
                if (lim.nodes && (long)root_edge.n() >= lim.nodes) break;
            }
            collisions.fetch_add(coll, std::memory_order_relaxed);
            if (!n && coll) std::this_thread::yield();
            pending_kids[b] = nk;
            return n;
        };
        auto finish = [&](int b) {
            if (!pending[b]) return;
            gpu_wait(gb[b]);
            GpuOut* outs = gpu_outs(gb[b]);
            for (int i = 0; i < pending[b]; ++i) finish_gpu(cxs[b][i], outs[i], outs + PMAX);
            batches.fetch_add(1, std::memory_order_relaxed);
            pending[b] = 0;
        };
        int cur = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            pending[cur] = gather(cur);
            gpu_launch_range(gb[cur], 0, pending[cur]);                  // nodes (and the expanded nodes' slots) first,
            gpu_launch_range(gb[cur], PMAX, pending_kids[cur]);          // then the children (same stream: in order)
            finish(1 - cur);                          // the other batch, launched one round ago
            cur = 1 - cur;
            if (lim.nodes && (long)root_edge.n() >= lim.nodes) stop = true;
        }
        finish(0);
        finish(1);
    }
#endif

    // ---- one search ----

    int best_child(const Node& nd) const {
        int best = -1;
        uint32_t bn = 0;
        double bq = -2;
        for (int k = 0; k < nd.count; ++k) {
            const Edge& e = edges[nd.first_edge + k];
            if (e.child.load() < 0) continue;
            const uint32_t n = e.n();
            const double q = n ? -(double)e.w.load() / WS / n : -2;
            if (best < 0 || n > bn || (n == bn && q > bq)) { best = k; bn = n; bq = q; }
        }
        return best < 0 && nd.count ? 0 : best;
    }

    std::string pv_string(int max_len = 12) const {
        std::string s;
        Position pos = root;
        int32_t idx = 0;
        for (int d = 0; d < max_len; ++d) {
            const Node& nd = nodes[idx];
            if (nd.state.load() != 1) break;
            const int k = best_child(nd);
            if (k < 0) break;
            const Edge& e = edges[nd.first_edge + k];
            s += (d ? " " : "") + uci::moveToUci(pos, e.move);
            pos.doMove(e.move);
            const int32_t c = e.child.load();
            if (c < 0 || e.n() == 0) break;
            idx = c;
        }
        return s;
    }

    std::atomic<std::atomic<bool>*> ext_stop{nullptr};   // UCI "stop"
    bool tb_root = false;                                // the last move came from the tablebase

    // returns the best move (Move::null() if none); prints UCI info lines if `uci`
    Move run(const Limits& lim, bool uci_out, double* secs_out = nullptr) {
        alloc();
        if (!accs) set_accs(1024);
        const auto t0 = Clock::now();
        n_nodes = 0; n_edges = 0; n_accs = 0; evals = 0; expansions = 0; tbhits = 0; child_evals = 0;
        stop = false; full = false;
        // a tablebase position at the root: the best move by DTZ, no search
        if ((int)root.piecesBB().count() <= tb::max_pieces()) {
            bool repeated = false;
            for (size_t i = 0; i < game_hist.size() && !repeated; ++i)
                for (size_t j = i + 1; j < game_hist.size(); ++j) if (game_hist[i] == game_hist[j]) { repeated = true; break; }
            Move m;
            int wdl = 0, dtz = 0;
            if (tb::root_move(root, repeated, m, wdl, dtz)) {
                tb_root = true;
                if (uci_out) {
                    const int cp = wdl == 2 ? 20000 - std::abs(dtz) : wdl == -2 ? -20000 + std::abs(dtz) : 0;
                    printf("info depth 1 nodes 1 time 0 score cp %d tbhits 1 string tablebase wdl %d dtz %d pv %s\n", cp, wdl, dtz,
                           uci::moveToUci(root, m).c_str());
                    fflush(stdout);
                }
                if (secs_out) *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
                return m;
            }
        }
        tb_root = false;
        // root: valued, then expanded
        Acc* ra = &accs[new_acc()];
        acc_full(root, *ra);
        std::vector<uint64_t> h0(game_hist.begin(), game_hist.end() - (game_hist.empty() ? 0 : 1));
        Acc tmp;
        const int32_t r = make(root, root, *ra, h0, tmp);
        Node& rn = nodes[r];
        root_edge.child = r;
        root_edge.nv = 1;
        root_edge.w = (int64_t)std::llrint(rn.q * WS);
        if (rn.state.load() == 2 || [&] { bool any = false; movegen::forEachLegalMove(root, [&](Move) { any = true; }); return !any; }()) {
            // terminal by repetition or rule at the root: still pick a legal move if one exists
            Move m = Move::null();
            movegen::forEachLegalMove(root, [&](Move x) { if (m == Move::null()) m = x; });
            return m;
        }
        n_accs = 0;                                   // the root's expansion stores its accumulator in slot 0
        expand(r, root, root, *ra, tmp);
        // a single legal move: play it at once
        if (rn.count == 1 && !lim.infinite) return edges[rn.first_edge].move;
        std::vector<std::thread> pool;
#ifdef PLENTY_GPU
        gpu_upload_acc(0, accs[0].v[0]);              // the root's accumulator is GPU slot 0 too
        slot_enc[0] = {accs[0].enc[0], accs[0].enc[1]};
        n_slots = 1;
        collisions = 0; batches = 0;
        while ((int)gbs.size() < 2 * threads) gbs.push_back(gpu_batch(PMAX + CMAX));
        batch = std::min(batch, PMAX);
        for (int t = 0; t < threads; ++t) pool.emplace_back([this, t, &lim] { worker_gpu(t, lim); });
#else
        auto worker = [&] {
            Ctx cx;
            cx.path.reserve(256); cx.pe.reserve(256); cx.hist.reserve(512);
            while (!stop.load(std::memory_order_relaxed)) {
                visit(cx);
                if (lim.nodes && (long)root_edge.n() >= lim.nodes) stop = true;
            }
        };
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
#endif
        double last_info = 0;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            const double el = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::atomic<bool>* es = ext_stop.load();
            if (es && es->load()) stop = true;
            if (!lim.infinite && lim.ms > 0 && el >= lim.ms) stop = true;
            if (stop.load()) break;
            if (uci_out && el - last_info >= 1000) { last_info = el; info(el); }
        }
        for (auto& t : pool) t.join();
        const double el = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (uci_out) { info(el); root_info(); }
        if (secs_out) *secs_out = el / 1000.0;
        const int k = best_child(rn);
        return k >= 0 ? edges[rn.first_edge + k].move : Move::null();
    }

    // "info string root <move> <visits> <q> ..." for every visited root move; q is the root side's value in [-1, 1]
    void root_info() const {
        const Node& rn = nodes[0];
        std::string out = "info string root";
        char buf[64];
        for (int k = 0; k < (int)rn.count; ++k) {
            const Edge& e = edges[rn.first_edge + k];
            const uint32_t n = e.n();
            if (!n) continue;
            snprintf(buf, sizeof buf, " %s %u %.4f", uci::moveToUci(root, e.move).c_str(), n, -(double)e.w.load() / WS / n);
            out += buf;
        }
        printf("%s\n", out.c_str());
        fflush(stdout);
    }

    void info(double ms) const {
        const Node& rn = nodes[0];
        const int k = best_child(rn);
        double q = 0;
        if (k >= 0) {
            const Edge& e = edges[rn.first_edge + k];
            if (e.n()) q = -(double)e.w.load() / WS / e.n();
        }
        q = std::clamp(q, -0.999, 0.999);
        const int cp = (int)std::lround(90.0 * std::tan(1.5637541897 * q));
        const uint32_t n = root_edge.n();
        printf("info depth %d nodes %u nps %d time %d score cp %d tbhits %ld string evals %ld expansions %ld pv %s\n",
               (int)std::max(1.0, std::log((double)n) / std::log(3.0)), n, (int)(n / std::max(ms, 1.0) * 1000), (int)ms, cp,
               (long)tbhits.load(), (long)evals.load(), (long)expansions.load(), pv_string().c_str());
        fflush(stdout);
    }
};

static bool read_params(const char* path, Params* p) {
    FILE* f = fopen(path, "r");
    if (!f) return false;
    char line[512];
    for (int h = 0; h < NH; ++h) {
        p[h].vmult = 1.0f;
        if (!fgets(line, sizeof line, f) ||
            sscanf(line, "%f %f %f %f %f", &p[h].cpuct, &p[h].factor, &p[h].fpu, &p[h].temp, &p[h].vmult) < 4) {
            fclose(f);
            return false;
        }
    }
    fclose(f);
    return true;
}

#ifdef PLENTY_GPU
static bool gpu_ready = false;
static size_t gpu_mb = 2048;
static void setup_gpu(Search& s) {
    if (gpu_ready) return;
    static GpuSmall sm;
    memcpy(sm.hb1, NET.hb1, sizeof sm.hb1);
    memcpy(sm.hw2, NET.hw2, sizeof sm.hw2);
    memcpy(sm.hb2, NET.hb2, sizeof sm.hb2);
    memcpy(sm.hw3, NET.hw3, sizeof sm.hw3);
    memcpy(sm.hb3, NET.hb3, sizeof sm.hb3);
    s.slot_cap = std::max<size_t>(16, gpu_mb * 1024 * 1024 / (2 * L1 * 2));
    if (!gpu_init(NET.tw, NET.tb, NET.w1q, sm, s.slot_cap)) exit(1);
    s.slot_enc.resize(s.slot_cap);
    s.set_accs(16);
    gpu_ready = true;
}
#endif

// ---- modes ------------------------------------------------------------------------------------------------------

static bool next_line(std::string& id, std::string& fen) {
    std::string line;
    if (!std::getline(std::cin, line)) return false;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    const size_t tab = line.find('\t');
    if (tab != std::string::npos) { id = line.substr(0, tab); fen = line.substr(tab + 1); }
    else { id = ""; fen = line; }
    return true;
}

static int mode_eval() {
    Search s;
    for (Params& p : s.params) p = {1, 0, 0, 1, 1};
    s.alloc();
    s.set_accs(16);
    std::string id, fen;
    while (next_line(id, fen)) {
        s.root = Position::fromFen(fen.c_str());
        s.n_nodes = 0; s.n_edges = 0; s.n_accs = 0;
        Acc a, tmp;
        acc_full(s.root, a);
        std::vector<uint64_t> h;
        const int32_t r = s.make(s.root, s.root, a, h, tmp);
        if (s.nodes[r].state.load() == 2) { printf("%s terminal %.6f\n", id.c_str(), s.nodes[r].q); continue; }
        s.expand(r, s.root, s.root, a, tmp);
        const Node& nd = s.nodes[r];
        printf("%s head %d v %.6f\n", id.c_str(), nd.head, nd.vraw);
        for (int k = 0; k < nd.count; ++k) {
            const Edge& x = s.edges[nd.first_edge + k];
            // d recovered from the stored prior is not possible after softmax; recompute it the same way
            Position ch = s.root;
            ch.doMove(x.move);
            float act[64], zpos[32];
            const int stm_c = s.root.sideToMove() == Color::White ? 0 : 1;
            evaluate(a, stm_c, nd.head, act);
            side_pos(act, nd.head, zpos);
            const Enc e0 = enc_of(s.root, stm_c), e1 = enc_of(s.root, 1 - stm_c);
            int a0[16], r0[16], a1[16], r1[16], na0, nr0, na1, nr1;
            delta(s.root, ch, e0, a0, na0, r0, nr0, 16);
            delta(s.root, ch, e1, a1, na1, r1, nr1, 16);
            const bool bit = violent(ch);
            const float d = side_d(zpos, nd.head, bit, a0, na0, r0, nr0, a1, na1, r1, nr1);
            printf("  %s %d %.6f %.6f %.6f\n", uci::moveToUci(s.root, x.move).c_str(), (int)bit, d,
                   expected_score(nd.vraw + d), x.p);
        }
    }
    return 0;
}

static int mode_search(int argc, char** argv) {
    Search s;
    tb::init(DEFAULT_SYZYGY);                          // --syzygy PATH replaces it ("" = none)
    Search::Limits lim;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--nodes") lim.nodes = atol(argv[i + 1]);
        else if (k == "--movetime") lim.ms = atof(argv[i + 1]);
        else if (k == "--threads") s.threads = atoi(argv[i + 1]);
        else if (k == "--expand") s.expand_visits = atoi(argv[i + 1]);
        else if (k == "--vtemp") s.vtemp = atof(argv[i + 1]);
        else if (k == "--vptemp") s.vptemp = atof(argv[i + 1]);
        else if (k == "--children") s.child_values = atoi(argv[i + 1]) != 0;
        else if (k == "--hash") s.set_accs(atol(argv[i + 1]));
        else if (k == "--params") { if (!read_params(argv[i + 1], s.params)) { fprintf(stderr, "bad params file\n"); return 1; } }
        else if (k == "--syzygy") tb::init(argv[i + 1]);
#ifdef PLENTY_GPU
        else if (k == "--batch") s.batch = atoi(argv[i + 1]);
        else if (k == "--collisions") s.max_collisions = atoi(argv[i + 1]);
        else if (k == "--gpu-hash") gpu_mb = atol(argv[i + 1]);
#endif
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
#ifdef PLENTY_GPU
    setup_gpu(s);
#endif
    std::string id, fen;
    while (next_line(id, fen)) {
        s.root = Position::fromFen(fen.c_str());
        s.game_hist.assign(1, hash_of(s.root));
        double secs = 0;
        const Move m = s.run(lim, false, &secs);
        if (m == Move::null()) { printf("{\"id\": \"%s\", \"move\": null}\n", id.c_str()); fflush(stdout); continue; }
        const Node& rn = s.nodes[0];
        long coll = 0, bat = 0;
#ifdef PLENTY_GPU
        coll = s.collisions.load(); bat = s.batches.load();
#endif
        printf("{\"id\": \"%s\", \"move\": \"%s\", \"visits\": %u, \"evals\": %ld, \"expansions\": %ld, \"child_evals\": %ld, \"seconds\": %.4f, "
               "\"nps\": %.0f, \"root_head\": %d, \"collisions\": %ld, \"batches\": %ld, \"tbhits\": %ld, \"tb_root\": %s}\n",
               id.c_str(), uci::moveToUci(s.root, m).c_str(), s.tb_root ? 0u : s.root_edge.n(), (long)s.evals.load(), (long)s.expansions.load(), (long)s.child_evals.load(),
               secs, s.tb_root ? 0.0 : s.root_edge.n() / std::max(secs, 1e-9), s.tb_root ? -1 : rn.head, coll, bat, (long)s.tbhits.load(),
               s.tb_root ? "true" : "false");
        fflush(stdout);
    }
    if (CHECK) fprintf(stderr, "incremental accumulators checked %ld, mismatched %ld\n", check_n.load(), check_bad.load());
#ifdef PLENTY_GPU
    if (CHECK) fprintf(stderr, "GPU values checked %ld, off by more than 0.01: %ld, largest difference %.2e\n",
                       s.gcheck_n.load(), s.gcheck_bad.load(), s.gcheck_maxdv.load());
#endif
    return 0;
}

// ---- UCI --------------------------------------------------------------------------------------------------------

static int mode_uci() {
    auto s = std::make_unique<Search>();
    std::string net_path = DEFAULT_NET, syz_path = DEFAULT_SYZYGY;
    bool net_loaded = false, syz_loaded = false;
    double overhead = 30;
    std::vector<Move> moves;
    std::string start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    std::thread th;
    std::atomic<bool> uci_stop{false};
    auto ensure_net = [&] {
        if (!net_loaded) { if (!load_net(net_path.c_str())) exit(1); net_loaded = true; }
        if (!syz_loaded) { tb::init(syz_path == "<empty>" ? std::string() : syz_path); syz_loaded = true; }
#ifdef PLENTY_GPU
        setup_gpu(*s);
#endif
    };
    auto join = [&] { if (th.joinable()) { uci_stop = true; th.join(); } };
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        if (cmd == "uci") {
#ifdef PLENTY_GPU
            printf("id name plenty-lazy-gpu\nid author chess-tiny\n");
#else
            printf("id name plenty-lazy\nid author chess-tiny\n");
#endif
            printf("option name Threads type spin default 6 min 1 max 64\n");
            printf("option name Hash type spin default 1024 min 16 max 65536\n");
            printf("option name NetFile type string default %s\n", DEFAULT_NET);
            printf("option name Params type string default <lazy defaults>\n");
            printf("option name ExpandVisits type spin default 4 min 0 max 64\n");
            printf("option name ChildValues type check default false\n");
            printf("option name ViolentValueTemp type spin default 1000 min 100 max 10000\n");
            printf("option name ViolentPolicyTemp type spin default 1000 min 100 max 10000\n");
            printf("option name MoveOverhead type spin default 30 min 0 max 5000\n");
            printf("option name SyzygyPath type string default %s\n", DEFAULT_SYZYGY);
#ifdef PLENTY_GPU
            printf("option name Batch type spin default 16 min 1 max 64\n");
            printf("option name GpuHash type spin default 2048 min 64 max 5000\n");
#endif
            printf("uciok\n");
            fflush(stdout);
        } else if (cmd == "isready") {
            join();
            ensure_net();
            s->alloc();
            if (!s->accs) s->set_accs(1024);
            printf("readyok\n");
            fflush(stdout);
        } else if (cmd == "setoption") {
            std::string tok, name, value;
            is >> tok;                                     // "name"
            while (is >> tok && tok != "value") name += (name.empty() ? "" : " ") + tok;
            std::getline(is, value);
            while (!value.empty() && value.front() == ' ') value.erase(0, 1);
            if (name == "Threads") s->threads = std::max(1, atoi(value.c_str()));
            else if (name == "Hash") s->set_accs(std::max(16, atoi(value.c_str())));
            else if (name == "NetFile") { net_path = value; net_loaded = false; }
            else if (name == "Params") { if (value != "<lazy defaults>" && !read_params(value.c_str(), s->params)) printf("info string bad params file %s\n", value.c_str()); }
            else if (name == "ExpandVisits") s->expand_visits = atoi(value.c_str());
            else if (name == "ChildValues") s->child_values = value == "true";
            else if (name == "ViolentValueTemp") s->vtemp = atoi(value.c_str()) / 1000.0f;
            else if (name == "ViolentPolicyTemp") s->vptemp = atoi(value.c_str()) / 1000.0f;
            else if (name == "MoveOverhead") overhead = atof(value.c_str());
            else if (name == "SyzygyPath") { syz_path = value; syz_loaded = false; }
#ifdef PLENTY_GPU
            else if (name == "Batch") s->batch = std::clamp(atoi(value.c_str()), 1, 64);
            else if (name == "GpuHash") gpu_mb = std::max(64, atoi(value.c_str()));
#endif
            fflush(stdout);
        } else if (cmd == "ucinewgame") {
            join();
        } else if (cmd == "position") {
            join();
            std::string tok;
            is >> tok;
            if (tok == "startpos") { start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"; is >> tok; }
            else if (tok == "fen") {
                start_fen.clear();
                while (is >> tok && tok != "moves") start_fen += (start_fen.empty() ? "" : " ") + tok;
            }
            Position pos = Position::fromFen(start_fen.c_str());
            std::vector<uint64_t> hist{hash_of(pos)};
            if (tok == "moves")
                while (is >> tok) {
                    const Move m = uci::uciToMove(pos, tok);
                    pos.doMove(m);
                    hist.push_back(hash_of(pos));
                }
            s->root = pos;
            const size_t keep = std::min<size_t>(hist.size(), (size_t)pos.rule50Counter() + 1);
            s->game_hist.assign(hist.end() - keep, hist.end());
        } else if (cmd == "go") {
            join();
            ensure_net();
            Search::Limits lim;
            double wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1;
            int movestogo = 0;
            std::string tok;
            while (is >> tok) {
                if (tok == "infinite") lim.infinite = true;
                else if (tok == "nodes") is >> lim.nodes;
                else if (tok == "movetime") is >> movetime;
                else if (tok == "wtime") is >> wtime;
                else if (tok == "btime") is >> btime;
                else if (tok == "winc") is >> winc;
                else if (tok == "binc") is >> binc;
                else if (tok == "movestogo") is >> movestogo;
            }
            const bool white = s->root.sideToMove() == Color::White;
            const double left = white ? wtime : btime, inc = white ? winc : binc;
            if (movetime >= 0) lim.ms = std::max(1.0, movetime - overhead);
            else if (left >= 0) {
                const double mtg = movestogo > 0 ? std::min(movestogo, 30) : 30;
                lim.ms = std::max(1.0, std::min(left / mtg + inc * 0.8, left / 3.0) - overhead);
            }
            uci_stop = false;
            s->ext_stop = &uci_stop;
            th = std::thread([&s, lim] {
                const Move m = s->run(lim, true);
                printf("bestmove %s\n", m == Move::null() ? "0000" : uci::moveToUci(s->root, m).c_str());
                fflush(stdout);
            });
        } else if (cmd == "stop") {
            uci_stop = true;
            if (th.joinable()) th.join();
        } else if (cmd == "quit") {
            uci_stop = true;
            if (th.joinable()) th.join();
            break;
        }
    }
    if (th.joinable()) { uci_stop = true; th.join(); }
    return 0;
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    if (argc >= 2) {
        const std::string mode = argv[1];
        const char* np = getenv("PLENTY_NET");
        if (!load_net(np ? np : DEFAULT_NET)) return 1;
        if (mode == "eval") return mode_eval();
        if (mode == "search") return mode_search(argc, argv);
        fprintf(stderr, "usage: plenty [eval | search --nodes N --params F --threads T]\n");
        return 1;
    }
    return mode_uci();
}
