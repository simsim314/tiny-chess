# tiny-chess

**tiny-chess is lazy PUCT on a tiny network.** A 1.6M-parameter network (about 100× smaller than Leela's
production networks) plays at about **2850 Elo** with a search built for its cost structure. The search, lazy
PUCT, runs inside a fork of [Leela Chess Zero](https://github.com/LeelaChessZero/lc0) (lc0), with the network as
a CUDA backend, so the engine speaks UCI and reuses lc0's game handling, time management and tree code.

The idea: a big network makes hundreds of decisions per second; a tiny one can make millions. What matters then
is how carefully the search spends them. The same network plays at 1305 on its own and about 2550–2600 in
lc0's standard MCTS; lazy PUCT takes it to about 2850.

### Lazy PUCT in one paragraph

For this network, evaluating a position (its value, about 56K multiply-adds) is cheap, but expanding it (scoring
every legal move to get the priors, about 60K + 4.8K per move) costs roughly 4× as much. Lazy PUCT is lc0's PUCT
with one change: **a node's first visit asks only for its value, and the node is expanded only when the search
comes back to it** (on its 5th visit). Most nodes are visited once (65% in a 20k-visit tree) and never pay for
expansion, so the same compute buys about 3× the visits at equal move quality. The cheap per-move scores are used
only as priors that decide where to search deeper; real values take over as visits accumulate. A multithreaded
design (one owner thread applies results; five traversal threads descend the tree and run the network) keeps
the GPU busy at about 1M nodes per second on a GTX 1060. Details below in "Lazy PUCT".

| Setup (GTX 1060 6 GB, i7-8750H) | Opponent | Result | Elo (95% range) |
|---|---|---|---|
| lazy PUCT, owner + 5 traversal threads, 3M nodes/move (`tools/tiny-chess`) | Stockfish 19, UCI_Elo 2800, 10+0.1 | 11.5/20 | **2853** (2716–2989) |
| lazy PUCT, 3 threads, 3 s/move | Stockfish 19, UCI_Elo 2800, 10+0.1 | 9.5/20 | 2783 (2647–2918) |
| lc0 classic MCTS, tuned (`tools/tiny-chess-classic`), 3 s/move | Stockfish 19 ladder | — | about 2550–2600 |
| the network alone, no search | Stockfish ladder (depth-limited) | — | 1305 |

Ratings are on Stockfish's UCI_Elo scale (calibrated against CCRL 40/4) and come from small matches, so the
ranges are wide.

## The three branches

| Branch | Engine | Strength (rough) | How complex |
|---|---|---|---|
| **`initial-tinychess-2900`** (this one) | **tiny-chess**: lazy PUCT inside a fork of lc0, on our own small policy+value net (GPU backend) | ≈2850 (Stockfish `UCI_Elo` scale) | lc0 fork, meson build, Python training |
| `plenty-chess-3200` | **plenty**: lazy PUCT on CPU threads, PlentyChess net + our heads and per-move side net (optional GPU evals) | ≈3200 CCRL | **simplest**: `make`, ~1.8k lines of engine |
| `main` | **sfgpu**: the whole lazy PUCT search on the GPU, Stockfish 19 features + our violent layer stacks and move head | ≈3400 CCRL | most complex (CUDA kernels), **strongest**; chapters and training |

This branch is the first engine: the idea of lazy PUCT, worked out inside lc0. For the simplest code to read, see `plenty-chess-3200`; for the strongest engine, `main`.

## Repository layout

| Folder | What it holds |
|---|---|
| `engine/` | lc0 v0.33.0-rc0 with our additions: the `tiny` CUDA backend (`src/neural/backends/tiny/`) and the `lazy` search (`src/search/lazy/lazy.cc`). Build with meson (below). |
| `weights/` | `elo-1305-games-255456.pt`, the network (PyTorch checkpoint; the engine reads it directly), its SHA-256 and the training run's configuration. |
| `tools/` | Launch scripts (`tiny-chess`, `tiny-chess-selfapply`, `tiny-chess-classic`), match runner vs Stockfish, move-quality benchmark, PUCT parameter search, graded benchmark positions. |
| `training/` | The `chess_tiny` Python package that trained the network, its tests and docs. Earlier experiments that the network does not need are in `training/chess_tiny/experiments/`. |

## The network

`TopExpertsWithMoves` (`training/chess_tiny/expert_value.py`), 1,627,073 parameters:

- **Value (V):** the board is embedded (128) and routed to the top 3 of 80 residual experts, each 10 blocks of
  width 32. Their outputs give the side to move's win probability as a 32-bin distribution. About 56K
  multiply-adds per position.
- **Move values (Q):** every legal move is encoded as a sum of rows for the squares it changes (piece leaves,
  piece arrives, piece captured; castling and en passant follow the same rule). The move code meets each chosen
  expert's stream after every block through small 64→4 taps, and the 120 taps go to 8 → 1: the mover's win
  probability after the move. About 4.8K multiply-adds per move, against about 56K for evaluating the child.
- **Policy:** there is no policy head. The backend turns move values into priors:
  p = softmax(logit(Q) / policy_temp), with policy_temp 0.84 (tuned).

Training data: the [Ramora0/chess-av-mates](https://huggingface.co/datasets/Ramora0/chess-av-mates) dataset
(positions with Stockfish win probabilities for every legal move; manifest with checksums in
`training/datasets/`), then games against Stockfish where every decision is labelled by Stockfish
(`training/chess_tiny/side_play.py`). Held-out shards 0804–0811. Configuration of the final run:
`weights/elo-1305-training-config.json`. The checkpoint was chosen by its rating over 500 games against
depth-limited Stockfish (1305, network alone, no search), after 1.83 billion training positions.

## Lazy PUCT

lc0's PUCT (cpuct with its growth term, relative first-play urgency, value averaging, most-visited root move)
with one change that matters for this network: **a node's first visit asks only for its value**. Expanding a
node (all move values and priors) costs about 60K + 4.8K per legal move, roughly 4× a value. So a node is
expanded only when search comes back to it: on its 5th visit by default. In a 20k-visit tree 65% of nodes are
visited once and never pay for an expansion. At equal compute this matched always-expanding search's quality
at about a third of the multiply-adds.

The cheap move values are used only as priors: they decide which children are tried first and how many visits
each gets before real values take over. Using them directly as values of unvisited children
(`LazySeedWeight`) or backing up a one-ply mix (`LazyExpandMix`) was tested and is off by default; both made
results worse.

Main options (UCI names; defaults tuned on 1000 held-out positions at 1G multiply-adds per move):

| Option | Default | Meaning |
|---|---|---|
| `LazyExpandVisits` | 4 | expand on the visit after this many (5th visit); 4th–7th is a flat optimum |
| `LazyCpuct`, `LazyCpuctBase`, `LazyCpuctFactor` | 2.3, 38739, 5.88 | cpuct = 2.3 + 5.88·ln(1 + N/38739) |
| `LazyFpu` | 0.9 | first-play urgency: parent q − 0.9·√(policy of visited children) |
| `LazyBatch` | 64 | visits gathered per network batch |
| `LazyOwner`, `LazyTraversers` | true, 0 | one owner thread applies visits and values; traversal threads descend and run the network (`tools/tiny-chess` uses 5) |
| `LazyLinks`, `LazyBatchDescent`, `LazyStoredBoards`, `LazyOverlap`, `LazySelfApply` | false | faster threading variants (used by `tools/tiny-chess-selfapply`) |
| `LazyMacBudget` | 0 | stop after this many million multiply-adds (benchmarks) |

The `tiny` backend takes `--backend-opts=policy_temp=0.84` (and `underpromotion`, `max_batch`, `gpu`, `check`).
Environment variables: `TINY_WEIGHTS=fp32|int8` (int8 experts are faster but measurably less accurate; fp32 is
the default), `TINY_KERNELS=wide|fused|separate`, `TINY_STREAMS` (CUDA streams, default 4),
`TINY_CODES=0` (decode moves on the CPU).

Info lines report `macs`, `values` and `expansions` alongside lc0's usual output.

## Build

Requirements: Linux, CUDA 12 (tested with 12.9, compute capability 6.1), **g++-13** (gcc 11 crashes on
`chess.hpp` in C++20), meson ≥ 0.61, ninja, Python 3. The build fetches two meson subprojects (abseil, eigen) on
first configure unless their archives are in `engine/subprojects/packagecache/`.

```bash
cd engine
CXX=g++-13 CC=gcc-13 meson setup build/tiny --buildtype=release -Db_lto=true -Dplain_cuda=true -Dcc_cuda=61 \
  -Dgtest=false -Ddefault_search=lazy -Ddefault_backend=tiny
ninja -C build/tiny lc0
```

Set `-Dcc_cuda` to your GPU's compute capability (61 = Pascal, 75 = Turing, 86 = Ampere, 89 = Ada).

## Run

```bash
tools/tiny-chess            # UCI engine: lazy PUCT on weights/elo-1305-games-255456.pt
```

Point any UCI GUI or match runner at `tools/tiny-chess`. A quick check:

```bash
printf 'uci\nisready\nposition startpos\ngo nodes 100000\n' | tools/tiny-chess
```

## Benchmarks and matches

The tools need `python-chess` and a Stockfish binary (`STOCKFISH=/path/to/stockfish`).

- `tools/match.py`: games against Stockfish at UCI_Elo levels or full strength, with adjudication and a
  maximum-likelihood Elo, e.g. `python3 tools/match.py --hybrid tools/tiny-chess --name tiny-chess --levels 2800
  --games 20 --tc 10+0.1 --hybrid-nodes 3000000 --output matches/run1`.
- `tools/lazy_bench.py`: mean win probability lost per move on `tools/data/positions-holdout1000.jsonl` (1000
  positions, every legal move graded by Stockfish), at fixed nodes or multiply-adds.
- `tools/positions.py`, `tools/move_quality.py`, `tools/blunders.py`: build graded position sets, measure move
  quality, inspect bad moves. `tools/random_search.py`: the random search used to tune PUCT settings.

Fixed-node matches are the reliable test. The 1000-position benchmark resolves differences of about 0.0005
and missed effects of multithreading that showed up in games.

## Training

See `training/README.md` and `training/docs/`. The trainers run with system Python 3.10+, PyTorch 2.5+,
python-chess, numpy and pyarrow:

```bash
cd training
PYTHONPATH=. python3 -m chess_tiny --help
PYTHONPATH=. python3 -m pytest tests --ignore=tests/experiments
```

`chess_tiny/experiments/` and `tests/experiments/` are earlier experiments (imitation learning, Deep36, beam
search, king-capture data, legality RL) kept for reference only. They are not maintained, and some of their
tests no longer pass.

The network was trained in stages: the expert value network on the dataset's position pairs, then the move side
net (frozen trunk, then jointly), then joint training with games against Stockfish mixed in
(`train_side_moves.py`, `side_play.py`). The datasets and run folders are not part of this repository.

## Authors and license

tiny-chess is by Michael Simkin, developed with Claude (Anthropic's AI coding agent). The engine is built on
Lc0 by The LCZero Authors.

GPL-3.0 (see `LICENSE`). The engine is a modified version of lc0, which is GPL-3.0 with an additional
permission for linking NVIDIA's CUDA libraries (see `engine/README.md`). `engine/src/neural/backends/tiny/chess.hpp`
is Disservin's chess library (MIT, `LICENSE-chess-library`). What was changed and when: `NOTICE.md`.
