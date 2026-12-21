# 7. Training: violent stacks and the move head

The engine evaluates positions with Stockfish 19's NNUE, but two parts of `net/` are ours: a second set of layer
stacks for tactical ("violent") positions, and a move head that gives the PUCT search its move priors. This chapter
explains what they are, how they were trained, and what `net/` contains. The code is in `training/`; the step-by-step
commands, data sources and expected numbers are in `training/README.md`.

## 7.1 Starting point: Stockfish 19's network

`nn-1a298aa575a0.nnue` (SF19's default net) has two very different parts.

**The feature transformer** (the "accumulator"). Three sparse feature sets, each active feature adds one row of
1024 weights to a per-side accumulator:

| feature set | rows | weight type | what a feature is |
|---|---|---|---|
| Full_Threats | 59,808 | int8 | "piece X on square a attacks piece Y on square b" |
| PP_3Wide | 4,560 | int8 | pawn-pair features |
| HalfKAv2_hm | 22,528 | int16 | piece on square, per king bucket (32 buckets x 704) |

Each row also has 8 PSQT values (one per material bucket) that go straight to the output. Per side, the 1024 sums are clamped to [0, 1] and the
two halves multiplied pairwise (512 values); both sides together give the 1024-wide `l0`. That is ~90 M weights,
but the engine only touches the rows of the features that change with a move (incremental update).

**The layer stacks.** 8 small dense nets, one per material bucket `(pieces - 1) / 4`:

```
l0 (1024) -> fc0 -> 32 -> [x^2, x] = 64 -> fc1 -> 32 -> [x^2, x] = 64
          concat(64, 64) = 128 -> fc2 -> 1  (+ a skip from two fc0 outputs)
value v = (stack output + PSQT[bucket]) * 600            (score units)
```

Each stack has about 35 k weights. The value is turned into an expected score with SF's win-draw-loss curve
`E(v) = ½ (1 + σ((v − 285.3) / 295.7) − σ((−v − 285.3) / 295.7))`.

## 7.2 Why freeze SF19 and train only small parts

- The feature transformer is where almost all of SF19's knowledge sits, trained on billions of positions. We cannot
  improve it on one GTX 1060, and retraining it would change every evaluation.
- Frozen features keep quiet positions **bit-exact** to Stockfish: the engine reproduces SF19's integer inference,
  and the export can copy SF19's quantized weights instead of re-quantizing them.
- Both new parts read the accumulator the engine already maintains, so they add almost nothing to the cost of a
  leaf.

## 7.3 Stage 1: violent layer stacks

**The problem.** Stockfish is an alpha-beta engine: quiescence search plays out captures before it evaluates, so
its net is trained only on quiet positions (the data loader drops positions where the best move is a capture or
the side to move is in check). Our engine is a PUCT search that evaluates every leaf, many of them in the middle of
an exchange. SF19's stacks are poor there.

**The fix.** Eight more layer stacks with the same shape, used only when a position is *violent*:

> side to move is in check, or has a "good" capture (victim worth at least the attacker, with values
> 1/3/3/5/9, or the target is undefended), or has a promotion available (PlentyChess's rule).

The rule is implemented three times and the three copies must agree: in the patched C++ data loader
(`training/nnue/data_loader/cpp/training_data_loader.cpp`), in `training/move_lines.py`, and in the engine.

**Training** (`train_vstacks.py`):

- The new stacks start as copies of SF19's, so at step 0 the model *is* SF19 (the log checks this).
- Data: SF's binpacks with Leela-relabelled scores; the loader keeps **only** violent positions, with SF's
  capture/check filter turned off and its other skip rules (early plies, piece-count balance, win/draw/loss) kept.
- Target: the stored search score, mapped to an expected score (`E` with offset 366 and scale 228). Loss: SF's own,
  `|t − p|^2.43`, 23% heavier when the net is too optimistic.
- Only the per-bucket stack weights train (280 k parameters); the shared "factorized" part, the feature transformer
  and PSQT stay fixed. Adam, lr 1e-4 → 1e-5, 30 k steps of 16 k positions.
- **Quantization-aware.** nnue-pytorch's stack modules fake-quantize weights and activations in the forward pass
  (round to the integer grid, pass the gradient straight through) and weights are clipped to the int8 range after
  every step. The trained float weights therefore quantize to exactly the integer net that was evaluated in
  training.

**Result.** On held-out violent positions the loss drops 40.9% below SF19's (main held-out set) and 46.3% on
positions from Stockfish games, the set that best predicts playing strength. Most of the gain comes in the first
1,000 steps (−35% / −40%).

## 7.4 Stage 2: the move head

PUCT needs a prior for every legal move of each node it expands. Evaluating every child with the value net costs one
accumulator update and one stack per move. The move head scores all moves from things the engine already has.

```
parent position (once per expansion)
  c  = the 128 stack activations (input of fc2) of the stack the parent used     128
  a  = clamp(l0 · Wa + ba, 0, 1),   Wa: 1024 x 64                                  64
  desc = [c, a]                                                                   192

each legal move m
  emb = E_from[piece, from] + E_to[piece, to] + E_cap[captured, to]
        + E_promo[promotion] + E_cvio[child is violent]                           192
  z1  = clamp(desc + emb, 0, 1)                                                   192
  z2  = clamp(z1 · W1[h] + b1[h], 0, 1)         h = bucket + 8 · parent violent    6
  d   = (z2 · W2[h] + b2[h]) · 600                                                 1

move score for the mover:  s_m = E(v_parent + d)
```

Squares are relative to the side to move (ranks flipped when Black moves), castling is the king's two-square move,
pieces are P N B R Q K = 0..5, captures 0 = none and 1..5 = P N B R Q (en passant is a pawn capture), promotions
0 = none and 1..4 = N B R Q. There are 16 heads (8 material buckets × violent or not).

The head predicts **the change** `d` that the move makes to the parent's value, not the child's value from scratch:
the parent's evaluation already carries most of the information. Cost: 65.5 k multiply-adds per expansion (the
projection), then per move 960 additions (five embedding rows) and 1,158 multiply-adds.

**Data.** ChessBench's action values: for each position every legal move with Stockfish's win probability `p` after
it. `move_lines.py` converts parquet rows into fixed 1382-byte records (FEN, parent violent flag, up to 128 moves
with the features above and `p`); several worker processes stream them into a shuffle buffer.

**Targets and loss.** ChessBench probabilities are put on SF19's scale as `t = E(cb_scale · logit(p))`;
`cb_scale` (500) is fitted once on the held-out set so that the parent's SF19 value best predicts the best move's
`p`. The loss is mostly **relative**, because the search only needs the moves in the right order and spacing:

```
rel = mean over moves of |(s_best − s_m) − (t_best − t_m)|^2.43      best = ChessBench's best move
abs = mean over moves of |s_m − t_m|^2.43
loss = rel + 0.1 · abs
```

`Wa` and `W1` are fake-quantized to int8 with scale 64 (stored value = round(64·w)), which is how they are exported;
the embeddings and the small final layer stay float. Adam, lr 1e-3 → 3e-5, 30 k steps of 1,024 positions.

**Result** (4,000 held-out positions; top-1 = picks ChessBench's best move; lost = win probability given up):

| | top-1 | lost |
|---|---|---|
| random move | 5.1% | 0.211 |
| evaluate every child with SF19 + violent stacks | 33.2% | 0.085 |
| move head m2 | 32.9% | 0.062 |

The head matches full child evaluation on top-1, and its mistakes cost less. It is much better on violent
positions (43.8% top-1) than on quiet ones (22.9%); in quiet positions several moves are often nearly equal, so
top-1 understates it there (lost: 0.063 quiet, 0.062 violent).

## 7.5 Export to `net/`

`export_net.py` writes little-endian raw arrays. SF19's quantized numbers are read directly from the `.nnue` file
(LEB128-compressed arrays decoded). The violent stacks are quantized with nnue-pytorch's serializer code; before
using it, the script checks that this code turns the float SF19 model back into exactly the stacks stored in the
`.nnue`.

| file | contents |
|---|---|
| `ft_bias.i16` | int16 [1024] accumulator bias |
| `ft_i8.i8` | int8 [64368][1024]: Full_Threats rows 0..59807, then PP_3Wide rows 59808..64367 |
| `ft_psq.i16` | int16 [22528][1024]: HalfKAv2_hm, row = bucket·704 + min(plane, 10)·64 + square |
| `psqt.i32` | int32 [86896][8]: PSQT of all rows in the order threats, pawn pairs, HalfKAv2_hm |
| `stacks_quiet.bin` | SF19's 8 stacks; per bucket: fc0 bias i32[32], w i8[32][1024]; fc1 bias i32[32], w i8[32][64]; fc2 bias i32[1], w i8[1][128] |
| `stacks_violent.bin` | the stage-1 stacks, same layout |
| `move_head.bin` | the move head, arrays back to back (below) |
| `meta.json` | sources, row layout, `move_head` layout, `cb_scale`, `in_offset`/`in_scaling` of `E` |

In HalfKAv2_hm the training code uses 768 planes (12 piece types × 64) per king bucket; Stockfish stores 704,
because the two kings share one plane. Hence the `min(plane, 10)` in the export row.

`move_head.bin` (offsets in bytes, also listed in `meta.json`):

| name | type | shape | offset | meaning |
|---|---|---|---|---|
| `wa` | int8 (/64) | [1024][64] | 0 | accumulator projection |
| `ba` | f32 | [64] | 65,536 | projection bias |
| `e_from` | f32 | [384][192] | 65,792 | row piece·64 + from |
| `e_to` | f32 | [384][192] | 360,704 | row piece·64 + to |
| `e_cap` | f32 | [384][192] | 655,616 | row captured·64 + to (unused when captured = 0) |
| `e_promo` | f32 | [5][192] | 950,528 | 0 none, 1..4 N B R Q |
| `e_cvio` | f32 | [2][192] | 954,368 | child position violent |
| `w1` | int8 (/64) | [16][192][6] | 955,904 | per head 192 → 6 |
| `b1` | f32 | [16][6] | 974,336 | |
| `w2` | f32 | [16][6] | 974,720 | per head 6 → 1 |
| `b2` | f32 | [16] | 975,104 | |

Total 975,168 bytes. The engine computes `d` as in 7.4 from these arrays (int8 values divided by 64).

Re-exporting the `v1` and `m2` checkpoints reproduces every file of `net/` byte for byte; `meta.json`
differs only in the source paths it records.

## 7.6 What came from where

- `training/nnue/` is a minimal copy of [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) at
  commit `aa2fff2` (GPL-3): the model, the quantization code, the `.nnue` reader and the C++ binpack loader. Our
  changes (the `violent_mode` loader option, Python 3.10 compatibility, a NumPy LEB128 decoder) are listed with the
  full diff in `training/nnue/PATCHES.md`.
- The violent rule and the relative move loss come from our earlier work on PlentyChess's network.
- Data: Stockfish's public training binpacks (Leela-relabelled) and DeepMind's ChessBench.
