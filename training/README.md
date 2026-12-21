# chess-tiny

PGN parser and PyTorch trainer for a small conditional move imitation network.
The default player is `simsim314`; only that player's moves become training
targets, whether playing White or Black. Opponent moves are replayed to obtain
the correct next position.

See the [32D training handoff](docs/training-handoff.md) for the legal-move decoder,
source and destination heads, and the Stockfish self-play results.

The redesigned **Deep36** model has 36 residual blocks of 16 → 4 → 16,
independent board-attention embeddings after each source and intermediate
destination head, three auxiliary pairs, and a final **32/36** pair.
Every pair learns the recorded move and legality. The model has **204,640 parameters**.
Its normalized objective combines legality and recorded-move prediction with the
agreed harmonic weights. The dashboard shows combined loss, final-output
training accuracy, and final-output illegal probability mass.
See [the complete architecture and training guide](docs/deep36.md).

## Run

Use Python 3.10 or newer. A local `.venv` with a working CPU build is already
installed in this workspace. To install from scratch:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[dev]'
```

Merge the exports into a dated archive, retaining the most detailed copy of
each game, then extract training positions:

```bash
.venv/bin/python -m chess_tiny merge *.pgn --output simsim314_all_2026-11-19.pgn
.venv/bin/python -m chess_tiny parse simsim314_all_2026-11-19.pgn --player simsim314 --output data/simsim314.npz
```

Train the redesigned network (currently running):

```bash
.venv/bin/python -m chess_tiny train-deep data/simsim314.npz --epochs 5000 --output runs/deep36
.venv/bin/python -m chess_tiny predict runs/deep36/last.pt
```

The board-attention network is training fresh with a 5,000-epoch maximum in `runs/deep36`.
The previous bin-feedback run and source snapshot were moved to
`/mnt/verb/chess-tiny/deep36-bin-feedback-2026-11-19_15-09-42`. The previous
RL run is stopped, with a final checkpoint at update 30,705.
To view the new network's live dashboard:

```bash
.venv/bin/python -m chess_tiny dashboard runs/deep36 --architecture deep36 --port 8765
```

The original 12D model remains available for old checkpoints:

```bash
.venv/bin/python -m chess_tiny train data/simsim314.npz --epochs 20 --output runs/all_games
.venv/bin/python -m chess_tiny predict runs/all_games/best.pt
.venv/bin/python -m chess_tiny predict runs/all_games/best.pt --fen 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1'
```

The trainer uses **all positions for training**, with no held-out dataset.
Model checkpoints are saved **every five minutes of training and at completion**,
controlled by `--checkpoint-seconds 300`. `last.pt` resumes the most recent save;
`best.pt` has the lowest training loss among saved checkpoints. Checkpoints
include optimizer state, model configuration, dataset hash, counters, random
state, and the shuffled position order and offset for a partially completed epoch.
On a graceful `SIGTERM` stop, the trainer also saves its current batch before exiting.
An output directory represents one run; Deep36 rejects a nonempty directory
unless you explicitly resume.
Use `--resume` to continue it instead:

```bash
.venv/bin/python -m chess_tiny train data/simsim314.npz --epochs 100 --output runs/all_games --resume runs/all_games/last.pt
```

`--epochs` is the total target epoch, including those already completed.
Within an epoch, keep the same batch size when resuming.

## Live dashboard

```bash
.venv/bin/python -m chess_tiny dashboard runs/all_games --port 8765
```

Open [the local training dashboard](http://127.0.0.1:8765). It shows loss,
exact move training accuracy, total positions processed across epochs, positions
per second, epoch progress, and checkpoint timing. Metrics update every ten
batches by default (`--log-every`); writing these small logs does not save model
weights. The server is read-only and listens on loopback only.

The charts default to the latest 50 million processed positions. The shared
Chart range selector offers 10M, 50M, 100M, or all history, and remembers the
selection across page refreshes. Each chart rescales to the selected window.

After each epoch, the trainer checks 128 existing training positions
(`--legality-samples`). It reports raw coordinate legality and verifies that the
actual legal move picker returns legal moves. It also checks each recorded move.
The dashboard shows concrete examples and move-picker agreement with your moves.
These checks never reserve positions from training. Accuracy in the main chart
is measured over training batches before their optimizer update; move-picker
agreement is measured on the small training-position sample after the epoch.

`progress.json`, `events.jsonl`, and `metrics.jsonl` provide live status,
batch progress, and epoch history. Model checkpoints use atomic replacement.

For a short pipeline check, cap the batches per training epoch:

```bash
.venv/bin/python -m chess_tiny train data/simsim314.npz --epochs 1 --max-batches 3 --output runs/smoke
.venv/bin/python -m pytest -q
```

`--device auto` selects CUDA when available, otherwise CPU. The installed build
is CPU only. Deep36 defaults to batch size 4,096 and four PyTorch CPU threads.
Its persistent legality cache uses two background processes for missing entries;
the current dataset is already fully cached.
Other controls include `--batch-size`, `--lr`, `--weight-decay`, and `--seed`.

## Legality reinforcement

Legality-only post-training was previously started at the user's request. It has
separate source and source-conditioned destination losses, using each position's
own legal moves. The default computes expected rewards exactly; an on-policy
RLOO alternative is also available. Legal choices have equal reward regardless
of quality. There is no automatic transition to another training stage.

The previous run in `runs/legality_rl` is stopped at update 30,705.
The current run is Deep36 with combined prediction and legality losses.

See [the design, research sources, and commands](docs/legality_rl.md).

## Legacy position encoding

Every feature vector has 12 trainable floats:

| Feature | Vectors / contribution |
| --- | --- |
| Colored piece, square, side to move | 12 colored piece types × 64 squares × 2 sides = 1,536 vectors; one per occupied square |
| Side to move | 2 vectors; one active |
| Castling rights | 4 vectors: White kingside, White queenside, Black kingside, Black queenside; include each available right |
| En passant file and side to move | 8 files × 2 sides = 16 vectors; include only when present |
| Halfmove clock | One vector multiplied by `halfmove_clock / 50` |
| Fullmove counter | One vector multiplied by `fullmove_number / 100` |

Sum the active vectors and divide by their count. Empty squares and unavailable
castling/en passant features contribute neither a vector nor a count. The clock
vectors each count as one term even when their scalar is zero.

The fullmove vector is a small addition to cover the sixth FEN field. Pass
`--no-fullmove` to use the originally listed features alone. The halfmove divisor
is exactly the requested 50; FEN counts individual plies, so the fifty-move claim
threshold itself is 100 halfmoves. En passant rank follows from side to move.
The parser retains raw FEN en passant targets even when no capture is possible.

All six standard FEN fields are retained in the dataset and can be reconstructed
with `decode_board`. The learned averaged embedding is a compression, with no
guarantee of uniquely identifying every position. FEN does not include the
history needed for repetition claims.

## Legacy network and objective

```text
Mean of feature vectors → 12
  → 30 residual blocks, each x + Linear(2 → 12)(SiLU(Linear(12 → 2)(x)))
  → source file head: 8 logits
  → source rank head: 8 logits

Last 12D hidden state
  + mean(source-file embedding, source-rank embedding)
  → 2 more residual blocks, each 12 → 2 → 12
  → destination file head: 8 logits
  → destination rank head: 8 logits
```

The default network has **21,336 parameters**, including padding rows. Files
are `a..h`; ranks are `1..8`, both represented internally by classes `0..7`.
The loss sums four eight-class cross entropies. Destination training uses the
recorded source square (teacher forcing), so it learns
`P(destination | position, source)`.

Training reports source-square accuracy, destination accuracy with the recorded
source, destination accuracy with the predicted source, and full move accuracy.
These are raw coordinate predictions before legal move filtering. Every
eligible move is trained on in every full epoch, in a shuffled order.

Prediction evaluates every legal source square and its conditioned destination
distribution, then ranks legal moves by:

```text
log P(from-file) + log P(from-rank)
  + log P(to-file | source) + log P(to-rank | source)
```

Reported probabilities are normalized across all legal queen-only moves.
This is a move imitation model; it does not perform search or evaluate outcomes.

## PGN policies and dataset

The current dated archive has **31,213 unique games**, from **14 February 2017
through 19 November 2026**. The three source files contain 42,820 game records;
merging removes 11,607 duplicate records. The original exports are retained.

The prepared dataset has **1,003,234 player moves** from 31,211 standard games.
Eleven player underpromotion targets are excluded. Two nonstandard setup games
remain in the archive and are excluded from training. All 1,003,234 positions
are used for training. The dataset was built from the three source exports;
parsing the merged archive recreates the same eligible moves in chronological
order, with new game indices and a new dataset hash.

- Read standard chess main lines, respecting `SetUp`/`FEN` starting positions.
- Match player names without case sensitivity.
- Deduplicate Lichess game IDs across inputs; fall back to replay fingerprints
  for games without a usable Lichess ID. Distinct known IDs remain distinct games.
- Exclude only underpromotion moves as training targets. Replay the recorded
  underpromotion and retain all later eligible moves from that game.
- Keep queen promotion targets. Inference only returns queen promotions.
- Skip malformed games, nonstandard variants, invalid starts, and null-move
  analysis games. Log filtering counts in the dataset report.

`data/simsim314.npz` contains numeric arrays and JSON metadata, with no pickled
objects: pieces (`N × 64`), side to move, four castling flags, en passant file,
both counters, source and destination squares, promotion type, and game ID.
The companion `data/simsim314.json` reports per-file dates and filtering counts.
The original PGNs are never modified.

The `merge` command preserves original record text, including annotations, and
prefers the longest record when the same game occurs more than once. It reads
Event-delimited exports, deduplicates known game IDs, and falls back to exact
record equality for games without an ID. Its companion JSON report includes the
unique count, dates, source counts, and number of duplicates removed. Repeating
the command with the output itself among the inputs is safe.

Implementation uses [python-chess PGN parsing](https://python-chess.readthedocs.io/en/latest/pgn.html)
and [PyTorch cross entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
