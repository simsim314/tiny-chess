// Lazy PUCT on the GPU: the host side. One wave =
//   wave_start     one root task with D descents
//   select_level   level by level, the descents are split among edges by PUCT (search/select.cuh)
//   launch_eval    the new nodes get their value, the claimed nodes are expanded (search/eval_phases.cuh)
//   backup_kernel  every leaf's value goes up its task chain
// Waves are pipelined over two buffers: the select of wave k (stream A) runs while wave k - 1 is evaluated and
// backed up (stream B). The host decides each wave's size from a root snapshot two waves back.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>
#include "search/tree.cuh"
#include "search/select.cuh"
#include "search/eval_phases.cuh"

namespace gs {
namespace {

// One thread per leaf: its value times its descents up the task chain, negated at every level.
__global__ void backup_kernel(Tree T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T.wc[1]) return;
    const Leaf& L = T.leaves[i];
    const float c = (float)L.copies;
    float val = L.value;
    Node& n = T.nodes[L.node];
    atomicAdd(&n.w, c * val);
    atomicAdd(&n.n, L.copies);
    for (int t = L.parent; t >= 0; t = T.tasks[t].parent) {
        val = -val;
        Node& m = T.nodes[T.tasks[t].node];
        atomicAdd(&m.w, c * val);
        atomicAdd(&m.n, L.copies);
    }
}

// A new wave: one root task with `count` descents. With count == 0 (search start) the root itself is expanded.
__global__ void wave_start(Tree T, Board root, int count) {
    const int i = threadIdx.x;
    for (int l = i; l < MAXD; l += blockDim.x) T.lvl_cnt[l] = 0;
    for (int k = i; k < 32 + MAXD; k += blockDim.x) if (k >= 8) T.wc[k] = 0;
    __syncthreads();
    if (i) return;
    T.wc[0] = 1; T.wc[1] = 0; T.wc[2] = 0; T.wc[3] = 0; T.wc[4] = 0;
    Task& t = T.tasks[0];
    const Node& rn = T.nodes[0];
    t.node = 0; t.count = count; t.parent = -1; t.depth = 0; t.board = root;
    t.edge0 = rn.edge0; t.nedges = rn.nedges; t.n = rn.n; t.w = rn.w;
    uint64_t bl = key_bits(root.key);
    for (int d = 1, h = T.nhist - 1; d <= root.rule50 && h >= 0; ++d, --h) bl |= key_bits(T.hist[h]);
    t.bloom = bl;
    if (count == 0) {
        Node& r = T.nodes[0];
        r.n = 0; r.pad = 0; r.w = 0; r.v = 0; r.edge0 = 0; r.nedges = 0; r.state = S_EXPANDING; r.slot = -1;
        T.counters[0] = 1;
        for (int k = 1; k < 32; ++k) T.counters[k] = 0;
        T.wc[1] = 1;
        Leaf& L = T.leaves[0];
        L.type = L_EXPAND; L.node = 0; L.parent = -1; L.copies = 1; L.value = 0; L.board = root;
    } else {
        T.lvl_cnt[0] = 1;
    }
}

// debug_eval: n boards as expansions of fresh nodes 1..n (no parents, so no incremental accumulators)
__global__ void debug_setup(Tree T, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) { T.counters[1] = 0; T.wc[1] = n; T.wc[2] = 0; T.wc[3] = 0; T.wc[4] = 0; for (int k = 8; k < 32 + MAXD; ++k) T.wc[k] = 0; }
    if (i >= n) return;
    Node& nd = T.nodes[i + 1];
    nd.n = 0; nd.pad = 0; nd.w = 0; nd.v = 0; nd.edge0 = 0; nd.nedges = 0; nd.state = S_EXPANDING; nd.slot = -1;
    Leaf& L = T.leaves[i];
    L.type = L_EXPAND; L.node = i + 1; L.parent = -1; L.copies = 1;
}

template <class X> X* upload(const X* src, size_t n) {
    X* d;
    CK(cudaMalloc(&d, n * sizeof(X)));
    CK(cudaMemcpy(d, src, n * sizeof(X), cudaMemcpyHostToDevice));
    return d;
}

// The weights into GPU memory, some repacked: fc0 and the head projection with 4 int8 inputs per 32-bit word
// (for __dp4a) and outputs fastest, so that a warp's loads are coalesced.
void upload_weights(const net::Weights& w) {
    DevW d;
    d.ti8 = upload(w.ti8.data(), w.ti8.size());
    d.tpsq = upload(w.tpsq.data(), w.tpsq.size());
    d.bias = upload(w.bias.data(), w.bias.size());
    d.psqt = upload(w.psqt.data(), w.psqt.size());
    std::vector<int8_t> w0(2 * NB * 32 * L1), w1(2 * NB * 32 * 64), w2(2 * NB * 128);
    std::vector<int32_t> b0(2 * NB * 32), b1(2 * NB * 32), b2(2 * NB);
    for (int s = 0; s < 2; ++s)
        for (int bk = 0; bk < NB; ++bk) {
            const net::Stack& st = w.stacks[s][bk];
            const int sb = s * NB + bk;
            memcpy(&w0[(size_t)sb * 32 * L1], st.w0, sizeof(st.w0));
            memcpy(&w1[(size_t)sb * 32 * 64], st.w1, sizeof(st.w1));
            memcpy(&w2[(size_t)sb * 128], st.w2, sizeof(st.w2));
            memcpy(&b0[sb * 32], st.b0, sizeof(st.b0));
            memcpy(&b1[sb * 32], st.b1, sizeof(st.b1));
            b2[sb] = st.b2;
        }
    d.w0 = upload(w0.data(), w0.size()); d.b0 = upload(b0.data(), b0.size());
    d.w1 = upload(w1.data(), w1.size()); d.b1 = upload(b1.data(), b1.size());
    d.w2 = upload(w2.data(), w2.size()); d.b2 = upload(b2.data(), b2.size());
    const net::MoveHead& h = w.head;
    std::vector<int8_t> waT((size_t)ADIM * L1);
    for (int j = 0; j < L1; ++j)
        for (int o = 0; o < ADIM; ++o) waT[(size_t)o * L1 + j] = h.wa[j][o];
    d.waT = upload(waT.data(), waT.size());
    auto pack = [](const int8_t* p4) {
        return (int)((uint8_t)p4[0] | ((uint8_t)p4[1] << 8) | ((uint8_t)p4[2] << 16) | ((uint32_t)(uint8_t)p4[3] << 24));
    };
    std::vector<int> w0t((size_t)2 * NB * (L1 / 4) * 32), wat((size_t)(L1 / 4) * ADIM);
    for (int sb = 0; sb < 2 * NB; ++sb)
        for (int q = 0; q < L1 / 4; ++q)
            for (int i = 0; i < 32; ++i) w0t[((size_t)sb * (L1 / 4) + q) * 32 + i] = pack(&w0[((size_t)sb * 32 + i) * L1 + 4 * q]);
    for (int q = 0; q < L1 / 4; ++q)
        for (int o = 0; o < ADIM; ++o) {
            int8_t p4[4];
            for (int e = 0; e < 4; ++e) p4[e] = h.wa[4 * q + e][o];
            wat[(size_t)q * ADIM + o] = pack(p4);
        }
    d.w0t = upload(w0t.data(), w0t.size());
    d.wat = upload(wat.data(), wat.size());
    d.ba = upload(h.ba, ADIM);
    d.ef = upload(&h.e_from[0][0], 384 * DESC); d.et = upload(&h.e_to[0][0], 384 * DESC);
    d.ec = upload(&h.e_cap[0][0], 384 * DESC); d.ep = upload(&h.e_promo[0][0], 5 * DESC);
    d.ev = upload(&h.e_cvio[0][0], 2 * DESC);
    std::vector<float> hw1((size_t)NHEAD * DESC * K2);
    for (int i = 0; i < NHEAD * DESC * K2; ++i) hw1[i] = (&h.w1[0][0][0])[i] / 64.0f;
    d.hw1 = upload(hw1.data(), hw1.size());
    d.hb1 = upload(&h.b1[0][0], NHEAD * K2); d.hw2 = upload(&h.w2[0][0], NHEAD * K2); d.hb2 = upload(h.b2, NHEAD);
    const ThreatTable tt = threat_table_init();
    d.tt = upload(&tt, 1);
    CK(cudaMemcpyToSymbol(W, &d, sizeof(d)));
}

}  // namespace

struct Search::Impl {
    Tree T{};
    static constexpr int max_wave = 16384;
    Task* tasks[2]; int* lvl_cnt[2]; Leaf* leaves[2]; int* wc[2];   // two wave buffers (pipelining)
    cudaEvent_t ev_sel[2], ev_done[2];
    cudaStream_t stream, stream2;
    Node* h_root;                     // [2] root snapshots after each buffer's backup (pinned host memory)
    int* h_cnt;                       // [2][16] counter snapshots
    cudaDeviceProp prop;
};

Search::Search(const net::Weights& w, int gpu_mb, int device) {
    impl_ = new Impl;
    Impl& I = *impl_;
    CK(cudaSetDevice(device));
    CK(cudaGetDeviceProperties(&I.prop, device));
    upload_weights(w);
    // Capacities. A 1 s search on a GTX 1060 makes ~2M nodes and ~25M edges; slots are a ring (fewer slots: more
    // full accumulator rebuilds). Weights, CUDA context and wave buffers take ~620 MB.
    size_t nodes = 16u << 20, edges = 100u << 20, slots = 400u << 10;
    constexpr double slot_bytes = 2 * L1 * 2 + 16 * 4 + 4 + 2 * (128 + 32) * 4 + 2 * 4;   // = 5452
    if (gpu_mb > 0) {
        const double rest = std::max(200.0, gpu_mb - 620.0) * 1048576.0;
        const double tree = std::min(0.32 * rest, (16.0 * 32 + 100.0 * 10) * 1048576.0);
        nodes = (size_t)(tree * (512.0 / 1512.0) / 32);
        edges = (size_t)(tree * (1000.0 / 1512.0) / 10);
        slots = (size_t)std::max(16384.0, (rest - tree) / slot_bytes);
    }
    Tree& T = I.T;
    T.node_cap = (int)nodes; T.edge_cap = (int)edges;
    CK(cudaMalloc(&T.nodes, nodes * sizeof(Node)));
    CK(cudaMalloc(&T.e_move, edges * sizeof(uint16_t)));
    CK(cudaMalloc(&T.e_p, edges * sizeof(float)));
    CK(cudaMalloc(&T.e_child, edges * sizeof(int)));
    CK(cudaMalloc(&T.counters, 32 * sizeof(int)));
    CK(cudaMemset(T.counters, 0, 32 * sizeof(int)));
    T.lvl_stride = I.max_wave;
    T.task_cap = I.max_wave * MAXD;
    T.leaf_cap = I.max_wave + 1;
    for (int k = 0; k < 2; ++k) {
        CK(cudaMalloc(&I.tasks[k], (size_t)T.task_cap * sizeof(Task)));
        CK(cudaMalloc(&I.lvl_cnt[k], MAXD * sizeof(int)));
        CK(cudaMalloc(&I.leaves[k], (size_t)T.leaf_cap * sizeof(Leaf)));
        CK(cudaMalloc(&I.wc[k], (32 + MAXD) * sizeof(int)));
        CK(cudaEventCreateWithFlags(&I.ev_sel[k], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&I.ev_done[k], cudaEventDisableTiming));
    }
    T.tasks = I.tasks[0]; T.lvl_cnt = I.lvl_cnt[0]; T.leaves = I.leaves[0]; T.wc = I.wc[0];
    CK(cudaHostAlloc(&I.h_root, 2 * sizeof(Node), cudaHostAllocDefault));
    CK(cudaHostAlloc(&I.h_cnt, 2 * 16 * sizeof(int), cudaHostAllocDefault));
    T.slot_cap = (int)slots;
    CK(cudaMalloc(&T.slot_acc, slots * 2 * L1 * sizeof(int16_t)));
    CK(cudaMalloc(&T.slot_psqt, slots * 16 * sizeof(int32_t)));
    CK(cudaMalloc(&T.slot_owner, slots * sizeof(int)));
    CK(cudaMemset(T.slot_owner, 0xff, slots * sizeof(int)));
    CK(cudaMalloc(&T.slot_rows, slots * 2 * SLOT_ROWS * sizeof(int)));
    CK(cudaMalloc(&T.slot_nrows, slots * 2 * sizeof(int)));
    CK(cudaMalloc((void**)&T.hist, 1024 * sizeof(uint64_t)));
    const size_t n = T.leaf_cap;
    CK(cudaMalloc(&T.lx, n * sizeof(LeafX)));
    CK(cudaMalloc(&T.g_rows, n * 2 * SLOT_ROWS * sizeof(int)));
    CK(cudaMalloc(&T.g_diff, n * 2 * DIFF_ROWS * sizeof(int)));
    CK(cudaMalloc(&T.g_l0, n * L1));
    CK(cudaMalloc(&T.g_moves, n * MAX_MOVES * sizeof(Move)));
    CK(cudaMalloc(&T.g_feat, n * MAX_MOVES * sizeof(MoveFeat)));
    CK(cudaMalloc(&T.g_desc, n * DESC * sizeof(float)));
    CK(cudaMalloc(&T.g_logit, n * MAX_MOVES * sizeof(float)));
    CK(cudaMalloc(&T.exp_list, n * sizeof(int)));
    CK(cudaMalloc(&T.chunks, n * 32 * sizeof(int)));
    CK(cudaMalloc(&T.big_list, n * sizeof(int)));
    CK(cudaMalloc(&T.sb_list, 2 * NB * n * sizeof(int)));
    // the select (a latency-bound chain of small kernels) gets the high-priority stream, so that it takes SM slots
    // ahead of the evaluation of the previous wave
    int lo = 0, hi = 0;
    CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CK(cudaStreamCreateWithPriority(&I.stream, cudaStreamNonBlocking, hi));
    CK(cudaStreamCreateWithPriority(&I.stream2, cudaStreamNonBlocking, lo));
}

Search::~Search() { delete impl_; }   // device memory is released with the process

std::string Search::gpu_name() const { return impl_->prop.name; }

std::vector<Search::EvalOut> Search::debug_eval(const std::vector<Board>& boards) {
    Tree T = impl_->T;
    T.p = params;
    std::vector<EvalOut> out;
    for (size_t first = 0; first < boards.size(); first += T.leaf_cap - 1) {
        const int n = (int)std::min<size_t>(T.leaf_cap - 1, boards.size() - first);
        debug_setup<<<(n + 255) / 256, 256>>>(T, n);
        for (int i = 0; i < n; ++i)
            CK(cudaMemcpy(&T.leaves[i].board, &boards[first + i], sizeof(Board), cudaMemcpyHostToDevice));
        launch_eval(T, 0, n);
        CK(cudaDeviceSynchronize());
        std::vector<Node> nodes(n);
        CK(cudaMemcpy(nodes.data(), T.nodes + 1, n * sizeof(Node), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            EvalOut e;
            e.q = nodes[i].v;
            e.moves.resize(nodes[i].nedges); e.p.resize(nodes[i].nedges);
            if (nodes[i].nedges) {
                CK(cudaMemcpy(e.moves.data(), T.e_move + nodes[i].edge0, nodes[i].nedges * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(e.p.data(), T.e_p + nodes[i].edge0, nodes[i].nedges * sizeof(float), cudaMemcpyDeviceToHost));
            }
            out.push_back(std::move(e));
        }
    }
    return out;
}

Result Search::run(const Board& root, const std::vector<uint64_t>& history, const Limits& lim,
                   void (*info)(const Result&, void*), void* ctx) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    stop_ = false;
    Impl& I = *impl_;
    Tree T = I.T;
    T.p = params;
    T.p.wave_max = std::min(params.wave_max, (int)Impl::max_wave);
    const size_t nh = std::min<size_t>(history.size(), 1024);
    T.nhist = (int)nh;
    if (nh) CK(cudaMemcpy((void*)T.hist, history.data() + history.size() - nh, nh * sizeof(uint64_t), cudaMemcpyHostToDevice));
    // a fresh tree: expand the root (no tree reuse between moves)
    cudaStream_t sa = I.stream, sb = I.stream2;
    wave_start<<<1, 128, 0, sa>>>(T, root, 0);
    launch_eval(T, sa, 1);
    backup_kernel<<<1, 32, 0, sa>>>(T);
    CK(cudaStreamSynchronize(sa));
    Result r;
    long root_visits = 1;
    double last_info = 0;
    CK(cudaMemcpy(I.h_cnt, T.counters, 16 * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(I.h_root, T.nodes, sizeof(Node), cudaMemcpyDeviceToHost));
    I.h_root[1] = I.h_root[0];
    for (int i = 0; i < 16; ++i) I.h_cnt[16 + i] = I.h_cnt[i];
    bool used[2] = {false, false};
    for (long k = 0;; ++k) {
        const int buf = (int)(k & 1);
        if (used[buf]) CK(cudaEventSynchronize(I.ev_done[buf]));   // wave k - 2 done: its buffer is free
        const Node rn = I.h_root[buf];
        const int* cnt = I.h_cnt + 16 * buf;
        const double el = std::chrono::duration<double>(Clock::now() - t0).count();
        root_visits = std::max<long>(root_visits, rn.n);
        const int levels = std::min(MAXD - 1, cnt[8] + 4);        // the tree can grow by a few levels per wave
        const bool full = cnt[0] > T.node_cap - 3 * T.p.wave_max - 8 || cnt[1] > T.edge_cap - 3 * T.p.wave_max * 256;
        const bool done = stop_ || full || (lim.nodes && root_visits >= lim.nodes) ||
                          (lim.seconds > 0 && el >= lim.seconds) || rn.state == S_TERMINAL || rn.nedges == 0;
        if (info && !done && el - last_info >= 1.0) {
            last_info = el;
            r.visits = root_visits; r.seconds = el;
            info(r, ctx);
        }
        if (done) break;
        // wave size: grows with the tree (few descents in flight while the tree is small)
        int D = (int)std::min<long>(T.p.wave_max, std::max<long>(T.p.wave_min, root_visits / T.p.wave_div));
        if (lim.nodes) D = (int)std::max<long>(1, std::min<long>(D, (lim.nodes - root_visits) / 2));
        Tree Tk = T;
        Tk.tasks = I.tasks[buf]; Tk.lvl_cnt = I.lvl_cnt[buf]; Tk.leaves = I.leaves[buf]; Tk.wc = I.wc[buf];
        wave_start<<<1, 128, 0, sa>>>(Tk, root, D);
        const int blocks = std::min((D * 32 + 255) / 256, SELECT_BLOCKS);
        for (int l = 0; l <= levels; ++l) select_level<<<blocks, 256, 0, sa>>>(Tk, l);   // empty levels exit fast
        CK(cudaEventRecord(I.ev_sel[buf], sa));
        CK(cudaStreamWaitEvent(sb, I.ev_sel[buf], 0));
        launch_eval(Tk, sb, D);
        backup_kernel<<<(D + 255) / 256, 256, 0, sb>>>(Tk);
        CK(cudaMemcpyAsync(I.h_root + buf, T.nodes, sizeof(Node), cudaMemcpyDeviceToHost, sb));
        CK(cudaMemcpyAsync(I.h_cnt + 16 * buf, T.counters, 16 * sizeof(int), cudaMemcpyDeviceToHost, sb));
        CK(cudaEventRecord(I.ev_done[buf], sb));
        used[buf] = true;
        r.waves++;
    }
    CK(cudaStreamSynchronize(sb));
    CK(cudaStreamSynchronize(sa));
    // results: statistics, root moves, the PV by visits
    Node rn;
    CK(cudaMemcpy(&rn, T.nodes, sizeof(Node), cudaMemcpyDeviceToHost));
    r.visits = rn.n; r.q = rn.n ? rn.w / rn.n : 0;
    r.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    int c[16];
    CK(cudaMemcpy(c, T.counters, sizeof(c), cudaMemcpyDeviceToHost));
    r.lost = c[2]; r.evals = c[3]; r.expansions = c[4]; r.terminals = c[5];
    r.incremental = c[10]; r.full = c[11]; r.big = c[14];
#ifdef SFGPU_CHECK
    r.check_bad = c[12]; r.check_total = c[12] + c[13];
#endif
    Node cur = rn;
    for (int depth = 0; depth < 16 && cur.state == S_EXPANDED && cur.nedges > 0; ++depth) {
        std::vector<uint16_t> mv(cur.nedges);
        std::vector<float> p(cur.nedges);
        std::vector<int> ch(cur.nedges);
        CK(cudaMemcpy(mv.data(), T.e_move + cur.edge0, cur.nedges * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(p.data(), T.e_p + cur.edge0, cur.nedges * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ch.data(), T.e_child + cur.edge0, cur.nedges * sizeof(int), cudaMemcpyDeviceToHost));
        int best = -1, bestn = -1;
        Node bestnode{};
        for (int k = 0; k < cur.nedges; ++k) {
            Node ck{};
            if (ch[k] >= 0) CK(cudaMemcpy(&ck, T.nodes + ch[k], sizeof(Node), cudaMemcpyDeviceToHost));
            if (depth == 0) r.root.push_back(RootMove{mv[k], ck.n, ck.n ? -ck.w / ck.n : 0.f, p[k]});
            const float qk = ck.n ? -ck.w / ck.n : -2.f;
            const float qb = bestn > 0 ? -bestnode.w / bestnode.n : -2.f;
            if (ck.n > bestn || (ck.n == bestn && qk > qb)) { bestn = ck.n; best = k; bestnode = ck; }
        }
        if (best < 0 || bestn <= 0) {
            if (depth == 0 && best >= 0) r.pv.push_back(mv[best]);
            break;
        }
        r.pv.push_back(mv[best]);
        cur = bestnode;
    }
    r.best = r.pv.empty() ? (Move)0 : r.pv[0];
    return r;
}

}  // namespace gs
