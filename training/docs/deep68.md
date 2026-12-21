> Archived design: this 68-block run is stopped. The active architecture is
> [Deep36](deep36.md); legacy Deep68 checkpoints remain loadable for prediction.

# Deep68: soft-feedback chess network

Implemented, tested, and training on the user's dataset in `runs/deep68` with a
target of **5,000 epochs**, batches of 128, and learning rate 0.001. The previous
12D RL run was stopped safely at update 30,705. Its weights and reports remain
in `runs/legality_rl`.

## Architecture

- Same averaged position features as before, each a trainable 16-vector:
  colored piece × square × side to move, side to move, available castling rights,
  en passant file × side to move, halfmove clock / 50, and fullmove counter / 100.
- 68 residual blocks, each `x + Linear(4,16)(SiLU(Linear(16,4)(x)))`.
- Independent file/rank prediction heads and feedback embeddings at each exit.
- 43,248 parameters with the fullmove feature enabled.

| Pair | From block | To block |
| --- | ---: | ---: |
| Auxiliary 1 | 8 | 12 |
| Auxiliary 2 | 16 | 20 |
| Auxiliary 3 | 24 | 28 |
| Auxiliary 4 | 32 | 36 |
| Auxiliary 5 | 40 | 44 |
| Auxiliary 6 | 48 | 52 |
| Auxiliary 7 | 56 | 60 |
| Final output | **64** | **68** |

At each head, predict two eight-bin softmaxes. Every bin has a learned 16-vector.
Sum the probability-weighted file vectors and rank vectors, then add the result
to the hidden state. There is no argmax, teacher-forced source, or detached
feedback in this path. Block 64's source feedback explicitly feeds blocks
65–68 and the final destination head. Intermediate destination predictions also
feed the remaining blocks. The final destination has no unused feedback table.

`forward_exits` returns all eight prediction pairs for supervision. `forward`
returns the final 64/68 pair for inference.

## Comparable prediction and legality losses

For a distribution `q` over 64 squares and a nonempty acceptable set `A`:

```text
C(q, A) = -log(sum(q[a] for a in A)) / log(64 / len(A))
```

The loss is zero when all probability is in the acceptable set, and one for
uniform predictions, for either singleton targets or variable legal sets.
It is evaluated in log space so confidently wrong predictions retain gradients.
The all-64-acceptable edge case has zero loss.

Each position has its own legal-move matrix `M[source, destination]`. Let `F`
contain sources with at least one legal move, and `T[s]` contain the legal
destinations of source `s`. Queen promotion is the only promotion action.

At prediction pair `i`, using the recorded move `(s*, t*)`:

```text
P[i] = (C(q_from, {s*}) + C(q_to, {t*})) / 2

valid_source_weight[s] = stop_gradient(q_from[s] / sum(q_from[u] for u in F))

G[i] = (C(q_from, F)
        + sum(valid_source_weight[s] * C(q_to, T[s]) for s in F)) / 2
```

Invalid sources receive no destination loss. Only the weights used to aggregate
destination penalties are detached; the probability-embedding path remains
differentiable. Legal moves have equal legality reward regardless of quality.
There is no material evaluation, outcome score, or extra regularization loss.

For auxiliaries from earliest to latest, let `h = [1/8, 1/7, ..., 1/2]`:

```text
H = sum(h) = 481/280
4H = 481/70
8H = 481/35
alpha[i] = h[i] / H

combined_loss = 4 * (2/3 * G[final] + 1/3 * sum(alpha[i] * G[i]))
              + 10/11 * P[final] + 1/11 * sum(alpha[i] * P[i])
```

Legality weights sum to four, prediction weights to one. Final legality is twice
all auxiliary legality combined. Final prediction is ten times all auxiliary
prediction combined. Every head has an immediate loss; the combined loss is
backpropagated once per training batch.

## Dashboard metrics

The main dashboard shows only:

1. **Combined optimized loss**, including all weighted auxiliary losses.
2. **Output training accuracy**: the final 64/68 pair exactly matches the
   recorded source and destination squares.
3. **Output illegal probability mass**:
   `1 - sum(q_from[s] * q_to[t] * M[s,t] for all s,t)`, from the final pair.

Illegal probability mass includes every raw source/destination combination and
is measured before legal filtering. It is different from the fraction of greedy
predictions that happen to be illegal. No intermediate-head charts are shown.
Metrics are averaged over the training positions processed in the current epoch;
there is no held-out partition. The shared chart range control remains available.

The dashboard displays live metrics from the new run:

```bash
.venv/bin/python -m chess_tiny dashboard runs/deep68 --architecture deep68 --port 8765
```

It reads actual metrics as the training run writes to that directory.

## Training and inference

The active run was started with:

```bash
.venv/bin/python -m chess_tiny train-deep data/simsim314.npz --output runs/deep68 --epochs 5000
```

All positions come from the existing player-filtered dataset. The new network
starts with new 16D weights; it cannot directly resume the old 12D architecture.
Old model and optimizer checkpoints remain loadable by their existing commands.

The trainer saves every five minutes and at completion or a graceful stop. A
checkpoint includes the model, optimizer moments, random state, shuffled order,
position offset, counters, and running metric totals. Resuming a partial epoch
does not repeat trained batches:

```bash
.venv/bin/python -m chess_tiny train-deep data/simsim314.npz --output runs/deep68 \
  --resume runs/deep68/last.pt --epochs 100
```

`--lr` explicitly overrides the saved rate; omitting it preserves the saved rate.
Fresh runs default to 0.001. The default batch size is 128. `--max-batches` allows
bounded pipeline checks. No output directory containing another run is overwritten.

```bash
.venv/bin/python -m chess_tiny predict runs/deep68/last.pt
```

Prediction retains the trained soft-feedback path. The legal move picker scores
legal source/destination pairs using the final source and destination probabilities,
with queen-only promotions. Filtering at inference does not alter training losses
or the dashboard's unfiltered illegal probability mass.
