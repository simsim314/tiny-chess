# 4. The search on the GPU

Files: [`engine/search/tree.cuh`](../engine/search/tree.cuh) (data), [`engine/search/select.cuh`](../engine/search/select.cuh)
(the select), [`engine/search.cu`](../engine/search.cu) (backup, the wave loop).

A CPU PUCT engine (lc0) runs a few threads, each descending the tree, collecting a batch of positions, and sending
the batch to the GPU. At a few million visits per second that design breaks down: the CPU spends ~2 µs per descent
walking the shared tree and ~5 µs building each position's input, plus ~10 µs per expansion. Our first version,
inside lc0, topped out at 610k visits/s on six CPU cores while the GPU waited.

So everything moves to the GPU: the tree lives in GPU memory, the boards are made by GPU threads, and the CPU only
starts *waves* and watches the clock. The result is ~4M visits/s on a GTX 1060.

## Memory layout

```
Node  { n, pad, w, v, edge0, nedges, state, slot }      32 bytes, in one big pool
Edge  move[], p[], child[]                               structure of arrays, nodes own a contiguous range
```

No pointers, no allocation: a node is an index into the pool, a new node is `atomicAdd(&counters[0], 1)`, a node's
edges are `atomicAdd(&counters[1], nmoves)`. A child index of -1 means "not visited yet" (lazy: the node object is
created on first visit). The tree is rebuilt for every move (no tree reuse).

## A wave: thousands of descents at once

A wave sends `D` descents into the tree together (D grows with the tree: root visits / 16, up to 16384).

```
wave_start      the root becomes one task: (root, D descents)
select_level 0  the root's task splits its D descents among its edges
select_level 1  every expanded child that got descents is a task: it splits them among its own edges
...             (one kernel launch per level, one warp per task)
launch_eval     new nodes get values, claimed nodes are expanded (chapter 5)
backup_kernel   one thread per leaf adds value × descents up its chain of tasks
```

This is **budget splitting**: instead of 16384 threads each walking from the root and fighting over the same nodes,
each node is visited by exactly one warp per wave, which decides how its share of descents divides among its
children. No two warps ever touch the same node, so there are no locks and no collisions.

### Splitting a share like sequential PUCT would

The warp must give out `count` descents as if they arrived one after another, each already-given descent counting as
a lost visit for its edge (this is *virtual loss*: it keeps the next descent from following the same path):

```
score(edge) = -(w + a) / (n + a) + F · p / (1 + n + a)      a = descents given to this edge so far
```

The edges are spread over the 32 lanes (8 per lane, up to 256 moves). Two techniques make it fast:

* **Runs** (`select.cuh`, main loop): find the best and second-best edge with warp shuffles; the best edge keeps
  taking descents until its score drops below the runner-up's. The run length is found by binary search on `a`,
  not one descent at a time.
* **Water-filling** for big shares (count > 8): the final state of the sequential process is "every edge's score is
  about the same threshold τ". For a given τ each edge's number of descents solves a quadratic, so the warp
  bisects τ (16 steps) until the descents add up to `count`, then places the few leftovers with a prefix sum.

What an edge can take depends on its child: an unvisited edge takes 1 (it becomes a value leaf); a valued node takes
its free revisits plus one expansion; an expanded node takes any number and becomes a task of the next level; a
terminal takes any number. Descents that cannot be placed anywhere are dropped ("lost").

### Leaves and tasks

Each given edge becomes either a **Leaf** (new node, free revisit, expansion, terminal) or a **Task** at the next
level. A warp writes its outputs with one atomic per counter, then a prefix sum across lanes gives each lane its slot
(`select_task`, end). The task's board is made from its parent's board by `make_move`, so positions are never stored
in the tree: they are rebuilt along the path every wave.

## Pipelining

The select is a chain of small, latency-bound kernels (one per level); the evaluation is big and throughput-bound.
They overlap: wave *k*'s select runs on a high-priority stream while wave *k − 1* is evaluated and backed up on
another, using two sets of wave buffers. The host decides each wave from a root snapshot two waves old
(`Search::run`).

## Costs

Per 2M visits on a GTX 1060 (kernels run one after another, for profiling): select ~160 ms, evaluation ~410 ms
(next chapter), backup ~22 ms. With pipelining the total is ~0.5 s, i.e. ~4M visits/s.
