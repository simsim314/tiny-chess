// The select: hands a wave's D descents down the tree, one level at a time (budget splitting).
//
// lc0's lazy PUCT sends descents one by one; on a GPU we send thousands at once. A wave starts with one task: the
// root with D descents. select_level(l) runs every task of level l, one warp per task: the task's descents are split
// among the node's edges by PUCT, exactly as if they arrived one after another, each descent already given to an
// edge counting as a lost visit for it (virtual loss without collisions: no two warps ever work on the same node).
//   score(edge) = Q + U,  Q = -(w + given) / (n + given)      (a visit not yet backed up counts as a loss)
//                         U = F p / (1 + n + given),  F = cpuct(N) sqrt(N - 1)
//   unvisited edges: Q = parent Q - fpu sqrt(sum of the priors of the visited edges)   (lc0's relative FPU)
// An edge's capacity: an unvisited edge takes 1 descent (a new node, value leaf); a valued node takes its free
// revisits plus one expansion; an expanded node takes any number and passes them on as a task of level l + 1;
// a terminal takes any number (its exact value is backed up once per descent).
//
// Large shares (count > WATER_MIN) are first water-filled: one score threshold tau for all edges, found by
// bisection, where each edge takes descents while its score stays >= tau (solving a quadratic). The rest are given
// out in runs: the best edge takes every descent it can before its score falls below the runner-up's.
#pragma once
#include "tree.cuh"

namespace gs {
namespace {

constexpr int SELECT_BLOCKS = 60;    // blocks per select_level launch (warps loop over the level's tasks)
constexpr int WATER_MIN = 8;         // shares above this are water-filled first
constexpr int WATER_STEPS = 16;      // bisection steps for the threshold
constexpr int EPL = 8;               // edges per lane (256 edges per node at most)
__device__ __forceinline__ void select_task(const Tree& T, int level, int ti, int lane) {
    const Task& tk = T.tasks[ti];
    const int ne = tk.nedges, e0 = tk.edge0, nn = tk.n, count = tk.count;
    const float parent_q = nn ? tk.w / nn : 0.f;
    // this lane's edges: k = lane + 32 j
    int ch[EPL], cn0[EPL], cap[EPL], a[EPL];
    float cw[EPL], pp[EPL];
    const int E = T.p.expand_visits;
    unsigned exp_mask = 0;                                      // children expanded when looked at
#pragma unroll
    for (int j = 0; j < EPL; ++j) {
        const int k = lane + 32 * j;
        a[j] = 0; ch[j] = -1; cn0[j] = 0; cw[j] = 0; pp[j] = 0; cap[j] = 0;
        if (k >= ne) continue;
        ch[j] = T.e_child[e0 + k];
        pp[j] = T.e_p[e0 + k];
        if (ch[j] < 0) { cap[j] = 1; continue; }
        const int4 c = *(const int4*)&T.nodes[ch[j]];            // n, vl, w, v
        const int st = T.nodes[ch[j]].state;
        cn0[j] = c.x; cw[j] = __int_as_float(c.z);
        cap[j] = st == S_VALUED ? max(E - c.x, 0) + 1 : (st == S_EXPANDED || st == S_TERMINAL) ? (1 << 30) : 0;
        exp_mask |= (st == S_EXPANDED ? 1u : 0u) << j;
    }
    float vpol = 0;
#pragma unroll
    for (int j = 0; j < EPL; ++j) if (ch[j] >= 0) vpol += pp[j];
    for (int o = 16; o; o >>= 1) vpol += __shfl_xor_sync(0xffffffffu, vpol, o);
    // Descents are handed out in runs: the best edge gets every descent it can take before its score (virtual
    // losses included) falls below the runner-up's; cpuct and the exploration factor are held for the run.
    int given = 0;
    // Water filling for large shares: one score threshold tau for all edges, found by bisection; an edge with
    // x = visits + descents so far keeps taking descents while (C - x) / x + F p / (1 + x) >= tau, C = n - w
    // (a quadratic in x); unvisited edges take one when fpu + F p >= tau. The run loop below places the rest.
    if (count > WATER_MIN) {
        const int vmid = nn + count / 2;
        const float cpuct = T.p.cpuct + T.p.cpuct_factor * log1pf((float)vmid / T.p.cpuct_base);
        const float F = cpuct * sqrtf((float)max(vmid - 1, 1));
        const float fpu = parent_q - T.p.fpu * sqrtf(vpol);
        // descents an edge takes at threshold tau
        auto take = [F, fpu](int capj, int aj, int chj, int cnj, float cwj, float ppj, float tau) -> int {
            const int room = capj - aj;
            if (room <= 0) return 0;
            if (chj < 0 && aj == 0) return fpu + F * ppj >= tau ? 1 : 0;
            if (tau <= -1.0f) return room;
            const float C = (float)cnj - cwj, Bq = C - 1.0f + F * ppj - tau, A = 1.0f + tau;
            const float xs = (Bq + sqrtf(fmaxf(Bq * Bq + 4.0f * A * C, 0.0f))) / (2.0f * A);
            const float x0 = (float)(cnj + aj);
            const float n = floorf(xs) - x0 + 1.0f;
            return n <= 0.f ? 0 : (int)fminf(n, (float)room);
        };
        // bracket: no edge takes a descent above the best score now; every score is above -1
        float smax = -1.0f;
#pragma unroll
        for (int j = 0; j < EPL; ++j) {
            if (lane + 32 * j >= ne || a[j] >= cap[j]) continue;
            const float sc = ch[j] < 0 ? fpu + F * pp[j]
                                       : ((float)cn0[j] - cw[j] - (float)cn0[j]) / (float)max(cn0[j], 1) + F * pp[j] / (1.0f + cn0[j]);
            smax = fmaxf(smax, sc);
        }
        for (int o = 16; o; o >>= 1) smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, o));
        float lo = -1.0f, hi = smax + 1e-4f * fabsf(smax) + 1e-6f;   // sum(take(hi)) = 0 < count
        for (int it = 0; it < WATER_STEPS; ++it) {
            const float mid = 0.5f * (lo + hi);
            int sum = 0;
#pragma unroll
            for (int j = 0; j < EPL; ++j) {
                if (32 * j >= ne) break;                        // warp-uniform
                if (lane + 32 * j < ne) sum += take(cap[j], a[j], ch[j], cn0[j], cw[j], pp[j], mid);
            }
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sum >= count) lo = mid; else hi = mid;
        }
        // take(hi) for every edge (sum < count), then the rest to the marginal edges, take(lo) - take(hi) each at
        // most (sum(take(lo)) >= count), in edge order: one prefix sum over the warp's marginal counts
        int th[EPL], mg[EPL];
        int sum = 0, msum = 0;
#pragma unroll
        for (int j = 0; j < EPL; ++j) {
            th[j] = 0; mg[j] = 0;
            if (lane + 32 * j >= ne) continue;
            th[j] = take(cap[j], a[j], ch[j], cn0[j], cw[j], pp[j], hi);
            mg[j] = min(max(take(cap[j], a[j], ch[j], cn0[j], cw[j], pp[j], lo) - th[j], 0), count);
            sum += th[j]; msum += mg[j];
        }
        int tot = sum;
        for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        int rest = max(count - tot, 0);
        // marginal descents before this lane's (lanes in order; a lane's slots j in order after them: edge order is
        // lane + 32 j, so this is not exactly edge order, which only matters among edges at the same threshold)
        int incl = msum;
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
        int before = incl - msum;
        float newp = 0;
        int got = 0;
#pragma unroll
        for (int j = 0; j < EPL; ++j) {
            const int extra = min(mg[j], max(rest - before, 0));
            before += mg[j];
            const int t = th[j] + extra;
            if (t > 0 && ch[j] < 0 && a[j] == 0) newp += pp[j];
            a[j] += t;
            got += t;
        }
        for (int o = 16; o; o >>= 1) {
            got += __shfl_xor_sync(0xffffffffu, got, o);
            newp += __shfl_xor_sync(0xffffffffu, newp, o);
        }
        given = min(got, count);
        vpol += newp;
    }
    while (given < count) {
        const int visits = nn + given;
        const float cpuct = T.p.cpuct + T.p.cpuct_factor * log1pf((float)visits / T.p.cpuct_base);
        const float factor = cpuct * sqrtf((float)max(visits > 0 ? visits - 1 : 0, 1));
        const float fpu = parent_q - T.p.fpu * sqrtf(vpol);
        float s1 = -1e30f, s2 = -1e30f;
        int k1 = 1 << 30, first_unv = 1 << 30;
#pragma unroll
        for (int j = 0; j < EPL; ++j) {
            if (32 * j >= ne) break;                            // warp-uniform
            const int k = lane + 32 * j;
            if (k >= ne || a[j] >= cap[j]) continue;
            if (ch[j] < 0 && a[j] == 0) { first_unv = min(first_unv, k); continue; }
            const int cn = cn0[j] + a[j];
            const float sc = (-cw[j] - (float)a[j]) / (float)cn + factor * pp[j] / (1.0f + cn);
            if (sc > s1 || (sc == s1 && k < k1)) { s2 = s1; s1 = sc; k1 = k; }
            else if (sc > s2) s2 = sc;
        }
        for (int o = 16; o; o >>= 1) {
            const float t1 = __shfl_xor_sync(0xffffffffu, s1, o), t2 = __shfl_xor_sync(0xffffffffu, s2, o);
            const int tk = __shfl_xor_sync(0xffffffffu, k1, o);
            if (t1 > s1 || (t1 == s1 && tk < k1)) { s2 = fmaxf(s1, t2); s1 = t1; k1 = tk; }
            else s2 = fmaxf(s2, t1);
            first_unv = min(first_unv, __shfl_xor_sync(0xffffffffu, first_unv, o));
        }
        float pu = 0, su = -1e30f;
        if (first_unv < ne) {
            float mine = 0;
            const int ju = first_unv >> 5;
#pragma unroll
            for (int j = 0; j < EPL; ++j) mine += j == ju ? pp[j] : 0.f;   // sums, not a select: no local array
            pu = __shfl_sync(0xffffffffu, mine, first_unv & 31);
            su = fpu + factor * pu;
        }
        int k, run = 1;
        if (first_unv < ne && (k1 >= ne || su > s1 || (su == s1 && first_unv < k1))) {
            k = first_unv;                                      // an unvisited edge takes one descent
            vpol += pu;
        } else if (k1 < ne) {
            k = k1;
            const float rival = fmaxf(s2, su);
            if ((k & 31) == lane) {
                const int jk = k >> 5;
                int capj = 0, aj = 0, cnj = 0;
                float cwj = 0.f, ppj = 0.f;
#pragma unroll
                for (int j = 0; j < EPL; ++j) {
                    const bool m = j == jk;
                    capj += m ? cap[j] : 0; aj += m ? a[j] : 0; cnj += m ? cn0[j] : 0;
                    cwj += m ? cw[j] : 0.f; ppj += m ? pp[j] : 0.f;
                }
                // largest i in [0, hi] with score(a + i) >= rival; run = i + 1
                int lo = 0, hi = min(count - given, capj - aj) - 1;
                if (rival <= -1e29f) lo = hi;
                while (lo < hi) {
                    const int mid = (lo + hi + 1) >> 1, cn = cnj + aj + mid;
                    const float sc = (-cwj - (float)(aj + mid)) / (float)cn + factor * ppj / (1.0f + cn);
                    if (sc >= rival) lo = mid; else hi = mid - 1;
                }
                run = lo + 1;
            }
            run = __shfl_sync(0xffffffffu, run, k & 31);
        } else {
            break;                                              // every edge at capacity
        }
        if ((k & 31) == lane) {
            const int jk = k >> 5;
#pragma unroll
            for (int j = 0; j < EPL; ++j) a[j] += j == jk ? run : 0;
        }
        given += run;
    }
    if (lane == 0 && given < count) atomicAdd(&T.counters[2], count - given);
    // leaves and next-level tasks: a rolled loop over this lane's given edges (their values picked out of the
    // register arrays by unrolled sums, so that the arrays stay in registers); one atomic per warp and counter
    unsigned given_mask = 0;
#pragma unroll
    for (int j = 0; j < EPL; ++j) given_mask |= (a[j] > 0 ? 1u : 0u) << j;
    const bool task_ok = tk.depth + 1 < MAXD;
    int c_new = 0, c_task = 0, c_all = __popc(given_mask);
#pragma unroll
    for (int j = 0; j < EPL; ++j) {
        if (!(given_mask >> j & 1)) continue;
        if (ch[j] < 0) ++c_new;
        else if (task_ok && (exp_mask >> j & 1)) ++c_task;
    }
    const int packed = c_new | (c_task << 10) | ((c_all - c_task) << 20);   // new nodes, tasks, leaves
    int incl = packed;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
    const int total = __shfl_sync(0xffffffffu, incl, 31);
    int nb = 0, tb = 0, lb = 0;
    if (lane == 0) {
        if (total & 1023) nb = atomicAdd(&T.counters[0], total & 1023);
        if ((total >> 10) & 1023) { tb = atomicAdd(&T.lvl_cnt[level + 1], (total >> 10) & 1023); atomicMax(&T.counters[8], level + 1); }
        if (total >> 20) lb = atomicAdd(&T.wc[1], total >> 20);
    }
    const int excl = incl - packed;
    int my_new = __shfl_sync(0xffffffffu, nb, 0) + (excl & 1023);
    int my_task = __shfl_sync(0xffffffffu, tb, 0) + ((excl >> 10) & 1023);
    int my_leaf = __shfl_sync(0xffffffffu, lb, 0) + (excl >> 20);
#pragma unroll 1
    while (given_mask) {
        const int jj = __ffs(given_mask) - 1;
        given_mask &= given_mask - 1;
        int aj = 0, chj = 0, cnj = 0;
#pragma unroll
        for (int j = 0; j < EPL; ++j) { const bool m = j == jj; aj += m ? a[j] : 0; chj += m ? ch[j] : 0; cnj += m ? cn0[j] : 0; }
        const int k = lane + 32 * jj, e = e0 + k;
        const int mv = T.e_move[e];
        if (chj < 0) {                                          // new node (draws are found by prep_kernel)
            const int idx = my_new++, li = my_leaf++;
            Leaf& L = T.leaves[li];
            L.parent = ti; L.copies = 1; L.value = 0; L.move = mv;
            if (idx >= T.node_cap) { L.type = L_NONE; L.node = 0; L.copies = 0; atomicAdd(&T.counters[2], aj); continue; }
            Node& c = T.nodes[idx];
            *(int4*)&c = make_int4(0, 0, 0, 0);
            *((int4*)&c + 1) = make_int4(0, 0, S_NEW, -1);
            T.e_child[e] = idx;
            L.type = L_NEW; L.node = idx;
            continue;
        }
        Node& c = T.nodes[chj];
        if (task_ok && (exp_mask >> jj & 1)) {
            const int pos = my_task++;
            if (pos >= T.lvl_stride) { atomicAdd(&T.counters[2], aj); continue; }
            Task& nt = T.tasks[(level + 1) * T.lvl_stride + pos];
            const int4 c0 = *(const int4*)&c, c1 = *((const int4*)&c + 1);   // n, vl, w, v | edge0, nedges, ..
            nt.node = chj; nt.count = aj; nt.parent = ti; nt.depth = tk.depth + 1;
            nt.edge0 = c1.x; nt.nedges = c1.y; nt.n = c0.x; nt.w = __int_as_float(c0.z); nt.move = mv;
            continue;
        }
        Leaf& L = T.leaves[my_leaf++];
        L.node = chj; L.parent = ti; L.copies = aj; L.value = c.v; L.move = mv;
        const bool expand = c.state == S_VALUED && cnj + aj > E;
        if (expand) c.state = S_EXPANDING;                     // this wave's only visitor of the node
        L.type = expand ? L_EXPAND : L_BACKUP;
    }
    if (lane == 0 && tk.parent >= 0) {                         // this task's board, for its children (not used by the select)
        const Task& pt = T.tasks[tk.parent];
        Board b = pt.board;
        make_move(b, (Move)tk.move);
        T.tasks[ti].board = b;
        T.tasks[ti].bloom = (b.rule50 ? pt.bloom : 0ull) | key_bits(b.key);
    }
}

__global__ void __launch_bounds__(256, 3) select_level(Tree T, int level) {
    const int lane = threadIdx.x & 31;
    const int count_level = T.lvl_cnt[level];
    // warps take the level's tasks one at a time (wc[32 + level]): tasks differ a lot in length
    while (true) {
        int w = 0;
        if (lane == 0) w = atomicAdd(&T.wc[32 + level], 1);
        w = __shfl_sync(0xffffffffu, w, 0);
        if (w >= count_level) break;
        select_task(T, level, level * T.lvl_stride + w, lane);
    }
}


}  // namespace
}  // namespace gs
