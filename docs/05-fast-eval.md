# 5. Fast evaluation

Files: [`engine/search/eval_block.cuh`](../engine/search/eval_block.cuh) (simple),
[`engine/search/eval_phases.cuh`](../engine/search/eval_phases.cuh) (fast); tests: `tests/test_eval.cpp`, the check build.

## The simple version: one block per leaf

`eval_block.cuh` is `eval_ref.h` translated directly: one 256-thread block per leaf, everything in shared memory.
Warps 0–1 compute the rows of the two views, warp 2 the pseudo-legal moves, warp 3 the violent flag; then all
threads accumulate (each thread owns 4 columns), run the layer stack with `__dp4a` (4 int8 multiply-adds per
instruction), and for expansions run the move head (one warp per move).

It is correct and readable, but slow: the kernel needs ~20 KB of shared memory and many registers, so only a few
blocks fit on each SM, and while one warp waits for memory there is little else to run. The engine keeps it only for
rare leaves whose row lists overflow the fast path's buffers.

## The fast version: one small kernel per phase

| Kernel | Work unit | Does |
|---|---|---|
| `prep_kernel` | warp per leaf | board, draw test, rows of both views, violent flag, any legal move |
| `moves_kernel` | warp per expansion | legal moves, sorted; split into chunks of 8 for the head |
| `feat_kernel` | thread per move | move features |
| `diff_kernel` | warp per leaf | rows that differ from the parent's |
| `acc_kernel` | block per leaf | accumulators, PSQT, transform → `l0` |
| `stack_kernel` | warp per 4 leaves of one stack | fc0, fc1, fc2 → value; descriptor for expansions |
| `head_kernel` | warp per 8 moves | move head → logits |
| `final_kernel` | warp per expansion | softmax, edges sorted by prior, node published |

Intermediates go through global memory (`Tree::lx`, `g_rows`, `g_l0`, …). That costs some bandwidth but each
kernel is small, uses few registers and so runs with many warps per SM, which is what hides memory latency on a GPU.
`moves_kernel` and `feat_kernel` run on a side stream, next to `diff`/`acc`/`stack`.

Time per 2M visits on a GTX 1060 (serial, for profiling): prep ~98 ms, moves + features + diff ~67, accumulate ~125,
stack ~47, head ~65, final ~7.

## Incremental accumulators

Accumulating ~150 rows of 1–2 KB for both views reads ~300 KB per position: at the 1060's 192 GB/s that alone
limits the engine to well under a million evaluations per second. A child differs from its parent by one move, so
only ~10–30 rows change.

* When a node is expanded, it writes its accumulators, PSQT and row lists to a **slot**: a ring buffer of slots
  (~400k), reused in order. `slot_owner[slot]` says which node the slot currently holds.
* A child's evaluation (`diff_kernel`) puts the parent's rows in a small hash table, marks the child's rows found
  there, adds the others and removes the unmarked parent rows. `acc_kernel` then starts from the parent's
  accumulator and applies only those differences: ~30 KB instead of ~300 KB.
* If the slot was recycled in the meantime (`slot_owner` changed), the child rebuilds from scratch. In practice
  >99% of evaluations are incremental.

The check build (`make build/sfgpu_check`, `-DSFGPU_CHECK`) recomputes every incremental accumulator from scratch
and counts differences; `make test` requires zero.

## What made it fast (in order of effect)

1. **No local memory.** Small arrays indexed by a runtime value spill to local memory (DRAM). NVCC even turns
   `if (j == k) x = arr[j]` back into indexing; write `x += (j == k) ? arr[j] : 0` in an unrolled loop instead.
   Check with `cuobjdump -sass build/search.o | grep LDL`, find the line with `nvdisasm -g`.
2. **Small kernels** (this chapter's table) instead of one big one.
3. **Work spread evenly over lanes**: threat rows are (piece, target) pairs, so they are distributed by pairs, not by
   pieces (a queen has 20 targets, a pawn 1); leaves of the same layer stack share a warp so each weight is loaded
   once for 4 leaves.
4. **Data layout for coalescing**: fc0 weights are repacked as 4 inputs per 32-bit word with the 32 outputs
   fastest, so a warp's 32 loads are one 128-byte transaction.

Tried without gain: fp16 move-head embeddings (the head is latency-bound, not bandwidth-bound), staging diff rows
in registers (spills), more head occupancy.

## Test

```
make build/test_eval && ./build/test_eval net < tests/ref500.jsonl
```

Runs the GPU kernels as expansions on 17,530 positions (the 500 test positions and all their children) and
compares with `eval_ref.h`: the values must be identical and every prior within 1e-4.
