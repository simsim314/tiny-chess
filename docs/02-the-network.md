# 2. The network

Files: [`engine/features.cuh`](../engine/features.cuh), [`engine/net.h`](../engine/net.h),
[`engine/eval_ref.h`](../engine/eval_ref.h) (the whole network in ~170 lines of plain C++);
test: [`tests/test_ref.cpp`](../tests/test_ref.cpp).

An MCTS-style search needs two things from its network for every position it expands: a **value** (who is better)
and a **policy** (a prior probability for each legal move). This engine reuses Stockfish 19's NNUE for the value and
adds two trained parts:

| Part | Where from | Used for |
|---|---|---|
| Feature transformer (82k feature rows × 1024) | Stockfish 19, frozen | every evaluation |
| 8 quiet layer stacks | Stockfish 19, frozen | value of quiet positions |
| 8 violent layer stacks | trained here ([chapter 7](07-training.md)) | value of tactical positions |
| Move head | trained here | priors of the moves |

Why the violent stacks: Stockfish's net was trained only on quiet positions (its trainer skips positions in check
or with a capture as the best move), because alpha-beta resolves tactics with quiescence search before it calls the
network. PUCT has no quiescence search: it evaluates whatever position it reaches, often in the middle of an
exchange. The violent stacks learn exactly those positions; on held-out data they cut the loss on violent
positions by ~41% compared with Stockfish's own stacks.

## Step by step (as in `eval_ref.h`)

1. **Features** (`features.cuh`, `view_rows`). For each of the two views (white's and black's), the list of active
   rows:
   * *Full_Threats*: every (attacker on square, attacked piece on square) pair, ~20–100 rows, int8;
   * *PP_3Wide*: pairs of pawns on the same or neighbouring files, int8;
   * *HalfKAv2_hm*: one row per piece (piece, square) relative to the king's bucket, int16.
   Squares are mirrored so the view's king is always on the e–h side, and flipped for black.
2. **Accumulate.** `acc[view] = bias + Σ rows` (1024 int16 per view), and 8 PSQT values per view (one per bucket).
   This is the only expensive step: ~150 rows × 1–2 KB each.
3. **Transform.** Pairwise product of the two halves: `l0[j] = clamp(acc[j]) · clamp(acc[j+512]) / 512`, both views,
   side to move first → 1024 bytes.
4. **Layer stack.** Bucket = (pieces − 1) / 4; the *violent rule* picks the stack. fc0 1024 → 32 (int8 weights,
   `__dp4a` on the GPU), squared and plain activations → fc1 64 → 32, again → fc2 128 → 1, plus Stockfish's
   skip connection from fc0's last two outputs.
5. **Value.** `v = psqt/16 + positional/16` in Stockfish's internal units; the search uses
   `q = 2·E(v) − 1 ∈ [−1, 1]` with Stockfish's win-rate model `E`.
6. **Move head.** A 192-wide descriptor of the position = the 128 stack activations + a 64-wide projection of `l0`.
   For each legal move: add learned embeddings of (piece, from), (piece, to), (captured piece, to), promotion and
   "the position after the move is violent", clamp, then a tiny MLP 192 → 6 → 1 gives `d`, the change of the value
   this move brings. The prior is `softmax(logit(E(v + 600·d)) / T)` with `T = 0.84`.

So the policy is "how good does the move look", expressed in the same units as the value. About 1.2k
multiply-adds per move plus 65k per expansion: much cheaper than evaluating every child.

### The violent rule

A position is violent when the side to move is in check; or attacks an enemy non-king piece that is undefended or
attacked by a piece worth no more (P 1, N/B 3, R 5, Q 9); or can promote (push or capture). It comes from the
PlentyChess engine's capture filter. On the GPU it is computed from attack maps (one lane per piece).

## Test

```
make build/test_ref && ./build/test_ref net < tests/ref500.jsonl
```

`tests/ref500.jsonl` holds the trainer's own PyTorch forward pass (from `training/dump_ref.py`) on 500 positions:
violent flag, head, value, stack activations, and every move's features and `d`. The C++ reference must match:
no mismatching flag, feature or move; the value within 2 internal units (the trainer computes in float, the engine
in Stockfish's integers); `d` within 0.001.
