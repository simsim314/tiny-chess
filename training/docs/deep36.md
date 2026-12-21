# Deep36 with board attention

The active network has **36 residual blocks of 16 → 4 → 16** and **204,640
parameters**. The initial global encoding still averages the learned position
features, including side to move, castling, en passant, and both counters.

| Source block | Destination block | Objective |
| --- | --- | --- |
| 8 | 12 | Recorded move and legality |
| 16 | 20 | Recorded move and legality |
| 24 | 28 | Recorded move and legality |
| 32 | 36 | Recorded move and legality, with final weights |

## Independent board reads

The classifier heads are unchanged: eight file logits and eight rank logits.
Each feedback depth **8, 12, 16, 20, 24, 28, 32** has its own learned embedding
table for colored piece × square × side to move, with 16 floats per entry.
These tables are independent of each other and of the input encoder. Each
contains 1,537 rows, including the zero padding vector for an empty square.
The index tensor is computed once and reused; embedding values are separate.

For a head at depth d, read:

`context_d = sum over squares s of P_file(file(s)) * P_rank(rank(s)) * E_d(piece(s), s, turn)`

Then add `context_d` to the current 16D residual state, which carries the
original position encoding. No argmax, sampling, legal masking, or teacher
forcing is used in this feedback. Both coordinate probabilities and cell
embeddings receive gradients through the weighted sum. The source read at
block 32 feeds the following four blocks before the final destination at 36.
The final destination ends the network, so it has no unused feedback table.
Empty squares contribute the existing zero-padding convention; global rule
features remain in the residual state through the initial position encoder.

There are no learned per-file/per-rank feedback vectors in this version.
Parameter count includes the global encoder, 36 residual blocks, eight
coordinate heads, and seven independent board tables.

## Target and legality losses

Let P_i be the mean source/destination negative log recorded-target probability
at pair i, divided by log(64). Every pair receives this target supervision.
Let G_i average source-set legality and source-conditioned destination-set
legality. For an acceptable set A, the normalized penalty is
`-log(probability(A)) / log(64 / |A|)`. Uniform predictions score one for both
prediction and legality; stable log-space evaluation retains gradients even
for saturated wrong predictions.

Destination legality averages over legal sources using the model's source
probabilities, renormalized over those sources and detached from the gradient.
Each source has its own legal destination set, including castling, en passant,
and queen promotions.

The auxiliary harmonic weights are `a = [3/13, 4/13, 6/13]`, from the raw
sequence `[1/4, 1/3, 1/2]` with sum `13/12`. The optimized loss is:

`(10/11) P_final + sum_i (a_i/11) P_i + (8/3) G_final + sum_i (4*a_i/3) G_i`

Total prediction weight is one; final prediction has ten times the combined
auxiliary prediction weight. Total legality weight is four; final legality
has twice the combined auxiliary legality weight. Thus all pairs learn the
recorded move while preserving the previously agreed weighting between exits.

## Performance and cache

The loss batches all four exits and gathers only legal pairs for sparse
segmented logsumexp. Adam uses foreach updates. Reporting computes training
accuracy and illegal probability mass only for the final output. This uses
ordinary PyTorch without compile or JIT.

The persistent packed legality cache already covers **all 1,003,234 positions**.
The dataset and queen-only move rules have not changed, so the cache is reused.
Two background processes fill missing entries if needed; a fully cached run
does not launch workers.

```bash
.venv/bin/python -m chess_tiny cache-legality data/simsim314.npz --workers 4
.venv/bin/python scripts/benchmark_deep.py
```

A short benchmark of complete updates measured about **20,000 positions/second**
with four CPU threads and batch size 4,096. It includes cached-mask retrieval,
data indexing, forward, loss, final metrics, backward, clipping, and optimizer
update. Sustained training can differ; checkpoints and initial loading add cost.

## Fresh run and dashboard

```bash
.venv/bin/python -m chess_tiny train-deep data/simsim314.npz --epochs 5000 --output runs/deep36 --batch-size 4096 --threads 4 --lr 0.001 --checkpoint-seconds 300
.venv/bin/python -m chess_tiny dashboard runs/deep36 --architecture deep36 --port 8765
```

Training starts from new random weights, with no optimizer, epoch, or position
counters inherited from the previous model. All eligible simsim314 moves are
used for training, with no held-out positions. Five thousand epochs is the
configured maximum; no automatic stop at 1–2% illegal mass is implemented.

The dashboard at http://127.0.0.1:8765 reports combined optimized loss, final
exact-move accuracy, final illegal probability mass, total positions, and speed.
Intermediate losses affect optimization but have no accuracy/legality charts.
Illegal probability mass sums the probability on all illegal raw move pairs;
it differs from the fraction of greedy predictions that are illegal.

Checkpoints save every five minutes, at completion, and on a graceful stop.
The first checkpoint appears after five minutes. Resume preserves optimizer,
random state, shuffled order, and partial-epoch offset:

```bash
.venv/bin/python -m chess_tiny train-deep data/simsim314.npz --epochs 5000 --output runs/deep36 --resume runs/deep36/last.pt
```

The previous bin-feedback model stopped after **48,049,022 positions**. Its
checkpoint, metrics, logs, and complete source snapshot were checksum-verified
and moved to `/mnt/verb/chess-tiny/deep36-bin-feedback-2026-11-19_15-09-42`.
Those old weights remain loadable for prediction; their configuration cannot
resume into the new board-attention model.
