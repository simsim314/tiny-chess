# Hybrid search engine: specification (C++ and CUDA only)

**Network:** `/mnt/verb/chess-tiny/runs/move-side-play-2026-11-29/play-random-tops/best-elo-2026-12-01/elo-1305-games-255456.pt`
(`TopExpertsWithMoves`, 1.6M parameters; no-search Elo 1305 on our Stockfish ladder).

The engine is C++17 and CUDA, with no Python at runtime. It reads the PyTorch checkpoint file itself, runs the
network with its own CUDA kernels, and speaks UCI. Python remains only where it already is: the training
code that produced the checkpoint.

## 1. Principles

1. **One network call expands a node.** It gives `V(n)`, the node's value, and `Q(n, m)` for every legal
   move, the mover's win probability after `m`. So every child has an estimate before it is expanded.
2. **Values are minimax; effort is allocated by probability.** Backups are negamax, not averages. Effort
   follows each move's posterior probability of being the best move at its node, as MCTS does with visits.
3. **Compute is a resource that is redistributed as information arrives.** The first allocation comes from
   the network's priors. Every *epoch*, a **redistribution phase** recomputes all allocations from what the
   search has learned:
   - a line whose value rose with effort ("high effort, high reward") gets more;
   - a line whose value keeps moving (unreliable estimate) gets more;
   - a line that settled as clearly worse gets less.

   The total for the move also grows or shrinks (time management).
4. **The GPU sees large batches.** Selection takes the B most valuable frontier leaves at once, with no
   virtual loss. B is 2k–8k on the GTX 1060.
5. **We write the search and the network kernels; everything else is taken.** Board, move generation,
   hashing and the match runner come from existing projects.

## 2. Code taken from existing sources

| Need | Source | How it is used |
|---|---|---|
| Board, legal moves, make/unmake, Zobrist hash, repetition, FEN, UCI move strings | **Disservin chess-library** `chess.hpp` v0.8.2 (MIT, header-only), the copy in Deep-Formix `nnue32_cpp_engine/chess.hpp` | `engine/third_party/chess.hpp`, unchanged, with its licence (done) |
| Engine-against-engine matches with Elo | **fastchess** (MIT, C++17, the tool Stockfish development uses) | Built in `engine/third_party/fastchess`. It runs our UCI engine against the Stockfish ladder |
| Opponent engine | Stockfish 14.1, already in `.tools` | The ladder rungs (depth, nodes) |
| Reference token encoder | `chess_tiny/expert_pairs.c` (C, includes `value_delta.c`, `permissive_policy.c`, `king_capture.c`) | Linked into the C++ encoding test as the ground truth |
| **Later:** GPU move generation and child generation | Deep-Formix `MoveGeneratorBitboard.cu`, `generateBoardsAndMovesCombinedKernel` (from perft_gpu) | Phase 3, if the CPU becomes the bottleneck; check its licence first |
| **Later:** Syzygy tablebase probing | Fathom (MIT) | Phase 3 |

### Token format: exactly what the network was trained on

| Index | Content |
|---|---|
| `tokens[0..63]` | Square 0 = a1 … 63 = h8. 0 empty; 1–6 white P N B R Q K; 7–12 black P N B R Q K |
| (same) | 13 = en-passant square (it is always empty) |
| (same) | 14 / 15 = white / black rook that still has castling rights |
| `tokens[64]` | Side to move: 0 white, 1 black |

- chess.hpp's piece enum gives `token = piece + 1`, and square numbering is the same.
- **En passant:**
  - Parent boards mark the en-passant square only when the capture is legal, as chess.hpp's `enpassantSq()`
    does.
  - Child boards mark it after every double push, as `kc_apply` does.

  Done in `engine/src/encode.hpp`, and checked byte for byte against the training encoders.
- **Promotions:** queen promotions only, as in training.

## 3. Files

```
engine/
  Makefile                     g++ + nvcc (-arch=sm_61 by default, ARCH= to change)
  third_party/chess.hpp        (done)
  third_party/fastchess/       match runner (built separately, not linked)
  src/encode.hpp               board -> tokens; playable moves; move -> changed squares       (done, +diff)
  src/checkpoint.hpp/.cpp      reads the .pt file: zip (stored entries) + minimal unpickler -> named tensors
  src/net.hpp                  Net interface: expand(batch) -> V, Q; NetWeights layout
  src/net_cpu.cpp              plain C++ reference of the network (the ground truth for the kernels)
  src/net_cuda.cu              CUDA kernels: embed+gate+top3, experts with taps, head, moves
  src/belief.hpp               logit math, Phi, prob-of-best, Params (all constants)          (done)
  src/tree.hpp/.cpp            Node / Edge arenas with free lists, storage budget, expansion cache, path replay  (done)
  src/evaluator.hpp            the two actions as an interface; CPU reference, CUDA (net_cuda.cu), fake nets  (done)
  src/search.hpp/.cpp          Search: select batch, apply results, backup, redistribute, stop rule, PV  (done)
  src/uci.cpp                  main(): UCI loop, options, time -> resource                     (done)
  tests/test_encode.cpp        tokens == the C encoders on random-game positions          (replaces the Python test)
  tests/make_net_fixture.py    test tooling (Python): PyTorch V, Q, experts on 512 dataset boards -> fixtures/  (done)
  tests/fixture.hpp            loads the fixture and builds the move diffs
  tests/test_net.cpp           checkpoint names/shapes; CPU reference == PyTorch fixture                 (done)
  tests/test_net_cuda.cpp      CUDA == CPU; evaluate V == expand V; throughput of both actions           (done)
  tests/test_search.cpp        material-count fake net: mates, hanging queen, draws, proofs, redistribution, storage, beam  (done)
  tools/bench.cpp              end-to-end throughput and where the time goes                  (done)
```

The build output goes to `engine/build/`: the `hybrid` engine, the test binaries and `bench`.

## 4. Reading the checkpoint (`checkpoint.cpp`)

The `.pt` file is a zip of **stored** (uncompressed) entries:
- `<name>/data.pkl`, a pickle of `{"model": state_dict, "setup": ..., "record": ...}`, about 4 KB;
- `<name>/data/<key>`, the raw little-endian tensor storages.

The reader:
1. **Zip:** finds entries in the central directory. No decompression is needed; anything compressed is
   rejected.
2. **Unpickler:** handles protocol-2 opcodes for dicts, lists, tuples, strings, ints, floats, bools, None,
   memo, `GLOBAL`, `REDUCE`, `BUILD` and `BINPERSID`.
   - `torch._utils._rebuild_tensor_v2(storage, offset, size, stride, ...)` and persistent ids
     `('storage', FloatStorage, key, location, numel)` become tensor records.
   - Other objects become opaque values and are ignored.
3. **Output:** `std::map<std::string, Tensor{shape, float data}>` for `model.*`, checked against the
   expected names and shapes:

```
embeddings (1024,128)     input_weight (80,128,32)   input_bias (80,1,32)
layer_weight (10,80,32,32) layer_bias (10,80,1,32)   route_bias (80)
norm.weight/bias (128)    gate.weight (80,128) gate.bias (80)
head.weight (32,96) head.bias (32)
move_from/move_to/move_capture (1024,32)
tap_weight (80,10,64,4) tap_bias (80,10,4)
read.0.weight (8,120) read.0.bias (8)  read.2.weight (1,8) read.2.bias (1)
```

## 5. The network (`net.hpp`, `net_cpu.cpp`, `net_cuda.cu`)

**Batch input:**
- `parents`: `uint8 [n][65]` (Legal mode).
- `moves`: `MoveDiff [m]`, the squares each move changes, in the parent's mover frame. Up to 8 entries of
  `(square, before, after)`, plus `parent index`.

  This replaces the 65-byte child boards of training. It is computed in C++ by diffing the parent tokens with
  the child tokens mirrored to the parent's frame, so it is exactly `move_codes` in `expert_value.py`.

**Output:** `V [n]` and `Q [m]`, as win probabilities.

The forward pass, following `expert_value.py` (`TopResidualExpertBins.mixture`, `TopExpertsWithMoves`):

```
mirror      if black to move: t[s] = MIRROR_TOKEN[t[s ^ 56]]   (side to move as White)
embed       code = sum_s E[16 s + BASE_TOKEN[t_s]] + sum_{s: t_s >= 13} E[16 s + t_s]      (128)
            code = LayerNorm(code)
gate        p = softmax(G code + g);  chosen = top3 of (logits + route_bias);  w = p[chosen] / sum, sorted desc
expert k    h0 = W_in[k]^T code + b_in[k];  h_l = h_{l-1} + relu(W_l[k]^T h_{l-1} + b_l[k]), l = 1..10
            keep h_1..h_10 (the streams after each block)
head        V = softmax(H [w_1 h^1_10; w_2 h^2_10; w_3 h^3_10] + h_b) . linspace(0, 1, 32)
board taps  B[k,l,:] = T[k,l,:32]^T h^k_l   (3 x 10 x 4)
move code   e = sum of +F[16 s + before] where a mover's piece or mark leaves (MOVER_TOKENS),
                       -C[16 s + before] where an opponent piece is captured,
                       +A[16 s + after]  where a piece arrives                                  (32)
move taps   u[k,l,:] = relu(B[k,l,:] + T[k,l,32:]^T e + t_b[k,l])   (120)
Q           sigmoid(r2 . relu(R1 u + r1) + r2_b)
```

**CUDA kernels** (fp32; Pascal has no fast fp16):

1. **`embed_gate`:** one block of 128 threads per board, one thread per embedding column. It accumulates 64
   to 128 rows, runs LayerNorm with block reductions, the gate (80 dot products) and top-3. Output:
   `code [n][128]`, `chosen [n][3]`, `w [n][3]`.
2. **`experts`:** one warp per (board, slot), one lane per hidden unit, so 32 lanes.
   - The 128→32 input layer, then 10 blocks of 32×32. Each block is 32 shuffles of `h` with weights read
     through `__ldg`.
   - It writes the board taps (`3×10×4` per board) and the final `h_10`.
   - Weights per expert are 14.3K floats. **Version 2** groups the pairs by expert (a counting sort in the
     kernel), so each block keeps one expert's layers in shared memory.
3. **`head`:** one warp per board; 96→32 logits, softmax and the expected value.
4. **`moves`:** one warp per move. It sums the move code from up to 8 table rows, adds 120 taps (the board
   half precomputed), then the 120→8→1 read-out and sigmoid.

All four run on one stream, called from the search's GPU thread. The search double-buffers batches (section 9a),
so the CPU applies the previous batch and prepares the next while the GPU runs the current one.

**`net_cpu.cpp`** is the same pass in plain loops, readable and slow. It is the reference the kernels are
tested against, and the fallback when no GPU is present.

**Checking it against PyTorch:** the CPU reference is a transcription of `expert_value.py`, so it is checked
once against the PyTorch model's outputs on a recorded set of positions. The fixture file
(`engine/tests/fixtures/net_reference.bin`) is produced by the existing training code. Apart from that, the
check is the no-search player: playing argmax over the value net of the side net's top 5 should land near
Elo 1305 again.

## 5b. Two network actions, and storage as a second budget

**Two actions with different costs** (multiply-adds per board):

| Action | Kernel path | Cost | Gives |
|---|---|---|---|
| **evaluate** a position | embed, gate, 3 experts, head | ~50K–70K | `V` of one board. Used on the child of an edge: a **probe** |
| **expand** a position | the same plus taps, and the side net for every move | ~150K (about 30 moves × 4.8K + the trunk) | `V` of the board and `Q` for all its moves |

So an edge has three levels of knowledge:
- **prior:** `q` from its parent's expansion;
- **probed:** `q` plus `V(child)`, about a third the cost of an expansion and with no node allocated;
- **expanded:** a node with its own edges.

**Selection spends cost units:** probe = 1, expand = 3.
- A leaf edge whose target effort `W * R` reaches 1 is probed.
- A probed or expanded line whose target reaches 3 is expanded.
- Cheap probes settle most of the frontier; expansions go only where the search needs children.
- A probed edge's belief is `mu = -logit V(child)` blended with `q` (weights tuned), with
  `sigma = sigma_V < sigma_Q`.
- A probe encodes the child as training's children were (en passant marked after every double push); an expansion
  encodes the board as training's parents were (en passant only when legal).
- Terminal children (mate, stalemate, repetition, 50 moves, insufficient material) are found while replaying, before
  any network call, and become proven edges.

**Storage is budgeted too.** It is the second resource, besides compute. The budget `S` comes from the UCI
`Hash` option, and the search must never overflow it.

1. **Store fewer edges.** At expansion a node stores its top `K_store` edges by `q` (16), plus every forcing
   move. The rest collapse into one **tail edge**:
   - its `mu` is the best dropped `q`, and its `sigma` is inflated;
   - if the tail ever gets effort, the node is re-expanded and the tail materialised again.
2. **Prune lines, keeping their scores.** At every redistribution, if storage is above the high-water mark
   (85% of `S`):
   - subtrees are ranked by their retention weight, the posterior realization weight `W` of their root edge;
   - the lowest are **collapsed** until storage is below the low-water mark (70%);
   - a collapsed subtree is freed, but its edge keeps the subtree's summary: `mu`, `sigma`, effort and trend;
   - "scores down the line": nothing learned is lost, only the detail;
   - if the line becomes relevant again, it is re-expanded with the summary as its prior instead of `q`.
3. **Optional beam:** a hard cap on expanded children per node (beam width), for tests and for very long
   searches.
4. **Boards are never stored:** they are rebuilt from the root by replaying moves.

**Edge record** (20 bytes):
- `move` (u16), `flags` (u8), `state` (u8: prior / probed / expanded / collapsed / tail);
- `q`;
- `mu`, `sigma` (the probe value or the collapsed summary);
- `child` (node index, or -1).

**Nodes** come from a free list, so collapsing returns memory at once.

## 6. Search data structures (`tree.hpp`)

All values are **logits of the mover's win probability**, so negamax is a sign flip.

```cpp
struct Edge {                 // 12 bytes; a node's edges are contiguous and sorted by q, best first
    uint16_t move;            // chess::Move raw value
    uint16_t flags;           // capture / check / promotion
    float    q;               // logit Q(parent, move), parent's view: the prior estimate
    int32_t  child;           // node index, or -1 while the edge is a leaf
};
struct Node {
    uint64_t hash;
    int32_t  parent;  uint32_t parent_edge;  uint32_t first_edge;  uint16_t edge_count;
    uint8_t  state;           // Leaf, Expanded, Terminal
    uint8_t  proven;          // the exact result is known (sigma = 0)
    float v, complexity;      // logit V(n); |v - max_e q_e|
    float mu, sigma;          // belief about n's minimax value, n's view
    uint32_t effort;          // expansions in the subtree
    float mu_snap; uint32_t effort_snap; float trend, volatility;   // for redistribution
};
```

- **Boards are not stored.** A leaf's board is rebuilt by replaying moves from the root with
  `chess::Board::makeMove`.
- **Expansion cache:** `hash -> node`. A transposition copies the network outputs without a GPU call.
- **Memory:** about 12 B per edge and 64 B per node, so 1M expansions take about 0.5 GB. The cap comes from
  the UCI `Hash` option.

## 7. Beliefs (`belief.hpp`)

```
leaf edge e at node n      mu_e = q_e;  sigma_e = sigma_Q * (1 + kappa * complexity_n)
expanded child on edge     mu_e = -child.mu;  sigma_e = child.sigma
expanded node n            mu_n = max_e mu_e                                  (hard negamax)
                           sigma_n^2 = rho * sum_e pi_e sigma_e^2 + volatility_n^2
terminal                   mate: mu = -M; draw (stalemate, repetition, 50 moves, bare kings,
                           insufficient material): mu = 0; sigma = 0, proven
```

**Prob-of-best:** (`Phi` is the logistic approximation `1 / (1 + exp(-z (1.5976 + 0.070566 z^2)))`, error
1.4e-4.)
- Take `b` = the edge with the highest `mu'`, and `z_e = (mu'_e - mu'_b) / sqrt(sigma_e^2 + sigma_b^2)`. Then
  `pi_e = Phi(z_e) / sum_j Phi(z_j)`.
- It is computed over the top 16 edges; the rest get 0.

**`mu'` is the projected value, used only for allocation:** `mu'_e = mu_e + clamp(trend_e, ±t_max)`.
- A line that improves as it is searched draws effort before its value has fully risen (high effort, high
  reward).
- It never enters `mu`, so the move played is decided by values alone.

**Proven results** follow MCTS-solver rules; proven edges get no effort.

**`sigma_Q`:** a starting value in the config, updated online from `(-v_child - q_edge)^2` of every expanded
child.

## 8. Allocation and selection (`search.cpp`)

The **posterior realization weight** of a leaf edge is `W_l = prod of pi_e on its path`. A leaf is due once
`W_l * R >= 1`, where `R` is the resource spent so far plus the next epoch's. It is the same as expanding the
leaves with the highest `W` first.

- **Before any search, `pi` comes from the priors.** That is realization-probability search driven by the
  network.
- **After search, `pi` comes from the evidence**: searched values, trends and volatility.
- **Pruning:** `pi_e < pi_cut` (1e-4) gives the edge no effort, a soft alpha-beta cut that is re-examined at
  every redistribution.
- **Root:** every root move is expanded first, and two plies for the best 3.

**Selection is a sweep, not a heap.** An action's key is `W / cost` (probe 1, expansion 3). `select(B)` collects
every action whose key is at least a threshold `t` by a sweep from the root, and keeps the best B:
- **Branch and bound:** every node caches `reach`, the best key in its subtree per unit of its own weight. It is
  kept current by the backup, which treats a 1% change in `reach` as a change. The sweep enters a child only if
  `W_child * reach >= t`, so it visits about 4–7k nodes of a 200k-node tree.
- **The threshold adapts:** the next batch's `t` is 0.9× the key of the 1.5B-th candidate, so one sweep usually
  suffices (about 1.15 sweeps per batch). If fewer than B qualify, `t` halves and the sweep repeats.
- **Parallel:** breadth-first from the root until there are 16 subtrees per thread, then the subtrees on the CPU
  threads. Only the best B are sorted, by key, then node, then slot, so the order is deterministic.
- **Always current:** the weights are each node's as of its last backup and the root's plan, with no stale heap
  entries. The heap took 25–30% of a 1M-node search: pushes as leaves appeared, and a rebuild every epoch.
- Edges in flight on the GPU are skipped; duplicates by hash wait for the next batch (then they are cache hits);
  terminals are resolved while replaying.

**Backup after `apply`:** every touched node is recomputed once, deepest first, and a parent only when its
child's `mu`, `sigma` or `reach` changed by more than 1e-4 (`reach`: 1%). Nodes of one depth do not read each
other, so each level runs on the CPU threads.

## 8a. The root is a decision between moves, not a line to deepen

The search exists to choose a root move. So effort is split in two kinds:
- **between** the viable root moves, to find out which is best;
- **within** each one, to find that move's own best line: its value against the opponent's best replies.

Deepening only the leading move's line can never show that another move is better.

1. **Candidates.**
   - A root move is viable while its probability of being best, `pi_root`, is at least `pi_viable` (0.02), or
     it is within `margin` (0.05 in win probability) of the leader.
   - The candidate set is updated at every redistribution.
   - Each candidate keeps its own principal line, the best moves down its own subtree. The engine reports it
     in UCI as MultiPV.
2. **Between candidates: best-arm identification, top-two style.**
   - Every redistribution names the **leader**, the highest `mu`, and the **challenger**, the candidate most
     likely to beat it: the largest `P(mu_c > mu_leader)` under their beliefs.
   - The next epoch's resource goes:
     - `beta` (0.5 of the contested part) to the leader;
     - `1 - beta` to the challenger;
     - a floor of `share_min` (2%) to every other viable candidate, so none goes stale.
   - When the leader is clear (`pi_leader >= 0.98`), the move is decided and the search stops early (section 9).
3. **Within a candidate:** the posterior realization weights of section 8, computed from the candidate's own
   root edge. `W` starts at 1 under each candidate and is scaled by the candidate's share.
   - At the opponent's nodes, `pi` finds the best reply, the refutation.
   - At our nodes, it finds the best continuation.
   - So each candidate's effort goes into its own principal line and the lines that could change that line's
     value.
4. **Moves that are not viable** keep a share equal to their `pi_root` (at most `share_min`, together at most
   25%), not zero. Otherwise a move the prior underrates is never searched again: in the test, Legal's mate
   (Nf6+, a knight sacrifice, 15th by the material prior) stayed at zero effort for 20k nodes until this rule.
5. **Re-evaluation.** A challenger that overtakes the leader becomes the leader at the next redistribution.
   The old leader becomes the challenger. A move whose `pi_root` falls below `pi_viable` loses its floor; its
   subtree is the first to be collapsed when storage runs low (section 5b), and its summary is kept.

## 9. The redistribution phase

It runs every epoch: when effort has grown 25% since the last one, or after 4 batches if it has grown at least
15%, or when storage is full. The rule uses effort only, so `go nodes` is reproducible. It first drains the
pipeline (it frees nodes the batch in flight refers to).

As built, it touches only what changed:
- **Backup is batched** (section 8). One walk per result took 46% of the time.
- **Allocation weights are cached** per edge whenever its node is recomputed.
- **Learning visits only touched nodes:** every node that got effort since the last epoch is listed as it gets
  it. Of those, only nodes whose trend or volatility moved by more than 1e-3 are recomputed, with their parents (a
  child's trend changes its parent's split).
- **The whole tree is recomputed** only when the learned `sigma_q` has drifted by more than 20% (`sigma_refresh`).
  At 5% it happened at 28 of 40 redistributions and took 14% of a 1M-node search; nodes that get effort pick up
  the new `sigma_q` anyway.

1. **Learn:** for every touched node whose effort grew by at least 10% (`trend_growth`) since its snapshot:
   - `trend = (mu - mu_snap) / log2(effort / effort_snap)` (EMA 0.5);
   - `volatility = EMA(|mu - mu_snap|)`;
   - then a new snapshot. A node that grew less keeps its snapshot, so its change accumulates: dividing by the
     log of a 0.1% growth gave root trends like +18.9 logits.

   New nodes take their first snapshot at their first backup.
2. **Recompute beliefs** bottom-up where they changed: `sigma` with volatility, `pi` with `mu'`.
3. **Root resource plan:** the candidate set, leader and challenger, and the shares (section 8a), then:
   - **Stop** if `pi_best >= 0.98` and effort ≥ `R_min`.
   - **Extend `R`** towards `R_max` (3× nominal, never past the clock's hard limit) if the best move changed
     this epoch or `pi_best < 0.6`.
4. **Storage:** collapse the lowest-weight subtrees when above the high-water mark (section 5b).
5. **Report** in UCI `info string`: per root move, its share of the next epoch, `mu`, `sigma`, `trend`, and the
   change in its share.

## 9a. The batch pipeline: what runs on the CPU and what on the GPU

The GPU runs the network: every probe and every expansion. The CPU runs everything else:
- the tree (beliefs, backup, selection, the root plan, collapse);
- replaying each leaf from the root with chess.hpp, finding its legal moves and terminals, and encoding it.

A batch goes through three stages, and two batches are in flight:
1. **Stage (CPU):**
   - select B actions;
   - replay, check for terminals and encode them on the CPU threads;
   - pack the network's inputs.

   Its edges are flagged in flight, so the next selection skips them. Its storage and beam slots are reserved.
2. **Network (GPU thread):** probes, then expansions.
3. **Complete (CPU):**
   - digest each expansion's results on the CPU threads (sort the moves by q, logits, the edge list);
   - apply them in order (new nodes, effort, the expansion cache);
   - back up.

While the GPU evaluates batch k, the CPU completes batch k−1 and stages batch k+1. Selection is one batch
stale. The order of everything is fixed, so `go nodes` stays reproducible (tested).

**Encoding without playing the move:** an expansion's children are the parent's tokens patched at the squares
the move touches (from, to, the old en-passant mark, the captured en-passant pawn, the castling rook, the corners
whose rights go, the new en-passant mark). Only those squares are diffed. The patch equals the full re-encoding
on all 1.77M children of the encoding test. Child boards are built only for evaluators that read them (the
test's fake nets); the CUDA network reads the diffs.

**Why the tree stays on the CPU:** board work (replay, moves, encoding) is now under 20% of the time. Moving it
to the GPU, as in Deep-Formix, would save at most that, and the tree would still be on the CPU. The tree work is
pointer-chasing over a few thousand nodes per batch, which a GTX 1060 does poorly. The next CPU savings are in the
sweep and the backup; the next GPU savings are version 2 kernels.

## 10. UCI (`uci.cpp`)

**Commands:** `uci`, `isready`, `ucinewgame`, `position`, `go` (`wtime`/`btime`/`winc`/`binc`/`movetime`/
`nodes`/`infinite`), `stop`, `quit`.

**Options:**
- `Weights` (path to the .pt), `Hash` (MB, the storage budget);
- `Batch`, `Threads` (CPU threads for staging, the sweep, digesting and backup), `MultiPV`, `KStore`, `Beam`, `MoveOverhead`;
- the belief and redistribution constants, for tuning matches: `SigmaQ`, `Kappa`, `ProbeWeight`, `TrendMax`,
  `PiViable`, `Margin`, `Beta`, `ShareMin`, `PiStop`, `EpochGrowth`.

Output: `info depth` (the PV length) `seldepth score nodes nps hashfull time pv`, one line per viable candidate
with MultiPV, and `info string plan` with each candidate's share, `pi`, win probability, sigma, trend and effort.

**Time:** the time manager turns the clock into `R_nominal`, `R_min` and `R_max` expansions, using the
measured expansions per second (updated every move).

**`go nodes N`** stops after N network evaluations (probes plus expansions; cache hits and terminals are free),
with no early stop or extension, and it is deterministic. This is what the strength curve uses.

## 11. Tests, measurements, phases

**Tests:**
- **Encoding:**
  - Tokens equal the C encoders on positions from random legal games, plus castling, en-passant and
    promotion cases.
  - Every move we score is accepted by the training's move generator.
  - Done: 78,001 positions and 1.77M children (5,856 promotions, 223 en passant, 1,040 castling), all equal.
- **Checkpoint:** names and shapes. Done: the .pt file is read directly.
- **Network:** the CPU reference equals the PyTorch fixture. Done: 512 boards and 14,624 moves, max |dV| 7e-6, max |dQ| 4e-6, same experts on every board. Also done: CUDA equals the CPU reference (max |dV| 7e-6, |dQ| 5e-6, same experts), and `evaluate` gives exactly `expand`'s V.
- **Throughput, version 1 kernels, GTX 1060, batch 8192, host copies included:** evaluate 865k boards/s; expand 391k boards/s (11.2M move scores/s). PyTorch did 80k expansions/s.
- **Search with the fake net, done** (`tests/test_search.cpp`, all pass, under 1 s):
  - mate in 1 for both colours, found and proven in 37 evaluations;
  - Legal's mate in 2 (Nf6+ gxf6 Bxf7#): the material prior ranks Nf6+ 15th, the search switches to it and
    proves the mate (`mate 2`); chance of being best 0.003 at 120 nodes, 1.0 at the end;
  - every stalemating root move in K+Q vs K is a proven draw and none is played; returning to a repeated position is a
    proven draw; the queen attacked by a pawn is saved;
  - root effort equals the effort spent; evaluations stay within `go nodes`;
  - 1 MB storage over 60k nodes: peak 0.90 MB, subtrees collapsed with their summaries kept;
  - beam 3: no node below the root expands more than 3 children.
- **With the real network** (`build/hybrid`): Legal's mate is proven in 196 nodes. Over UCI: `go movetime 2000`
  runs at 480–510k nodes/s; MultiPV 3 reaches 1M nodes in 1.8 s.
- **Throughput** (`build/bench`, five positions, batch 4096, 4 CPU threads, GTX 1060, evaluations per second):

  | | 100k nodes | 1M nodes |
  |---|---|---|
  | First version: heap, serial, no overlap | 218k | 126k |
  | Sweep with `reach` bound, instead of the heap | 300k | 231k |
  | Incremental learning, `sigma_refresh` 20% | 350k | 260k |
  | Pipeline: GPU overlaps CPU | 454k | 317k |
  | Parallel sweep and backup levels | 545k | 407k |
  | Expansions digested in parallel | 555k | 463k |
  | Patched children, diffs at touched squares | 650–686k | 505–555k |

  Batch 8192 gives 625k/s at 1M (with staler selection).

  Where the wall time goes now:
  - **At 100k:** the GPU is busy 69% of the time, and the CPU waits for it 25%.
  - **At 1M:** the GPU is busy 52–56%. The CPU's critical path is select 22% (half of it the sweep), staging 19%
    (of the thread time: replay 42%, moves 26%, encoding 32%), apply 8%, backup 14% and redistribution 13%.

  The GPU limit for this mix (about 80% probes) is about 650–700k/s with version 1 kernels.

The original test plan:
- **Search** with a fake net (material count):
  - mate in 1 and in 2, found and proven;
  - never leaves a queen hanging;
  - repetition and stalemate are draws;
  - `select`/`apply` sizes are consistent.
- **Redistribution:** a scripted net whose low-prior move wins when searched deeper. Its root share must
  rise after a redistribution, and the search must switch to it.

**Measurements** (fastchess against the Stockfish ladder):
- Elo at `go nodes` 64, 1k, 10k and 100k.
- Throughput: net alone, search alone (target ≥ 500k expansions/s, so the network is the limit), and end to
  end.
- Ablations at equal nodes: redistribution off, trend off, volatility off, and the leaf value rule.

**Phases:**
1. **Prototype:** everything above.
2. **Speed:**
   - kernels grouped by expert in shared memory;
   - done: CPU threads for selection and backup, and CPU/GPU overlap;
   - pinned host memory and two streams;
   - next on the CPU: replaying leaves from the root (42% of staging), and the sweep's sort.
3. **Engine:**
   - Deep-Formix GPU move generation;
   - Fathom tablebases;
   - for TCEC Season 30, the CPU and GPU machines together.
