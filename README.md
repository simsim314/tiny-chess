# tiny-chess

A new chess search driven by credence scores from a tiny value and policy network.

tiny-chess is a C++17/CUDA UCI engine. Its network has **1.6M parameters** (6.5 MB, in [`weights/`](weights)) and gives, in one pass, the value of a position and the value of **every legal move** (action values, which the search also uses as its policy). The search does not use alpha-beta or PUCT. It keeps a **credence** for each move, a belief about its value with an uncertainty, and spends GPU evaluations where they can still change the decision.

## Strength

All ratings are on the Stockfish 14.1 `UCI_Elo` scale. Openings come from 20 common lines, each played with both colours. Games are adjudicated at ±1000 cp over 6 Stockfish moves. The hardware is a GTX 1060 6 GB and 4 CPU threads.

| Nodes per move | Time per move | Elo (95% range) | Games | Score vs Stockfish |
|---|---|---|---|---|
| **1M** | ~6 s | **1938** (1801–2074) | 20 | 1800: 7/10, 2000: 4/10 |
| **150k** | ~0.3 s (10+0.1 clock) | **1715** (1612–1817) | 100 | 1500: 18/20, 1800: 6.5/20, 2100: 1/20, 2400: 0/20, 2700: 0/20 |

Stockfish always played at 10+0.1.

The games are in [`results/`](results). Stockfish's `UCI_Elo` is calibrated at 60+0.6, so these blitz numbers are approximate.

### Move quality

The benchmark is 400 positions from the engine's own games ([`tests/data/positions.jsonl`](tests/data/positions.jsonl)). Every legal move is graded by Stockfish 14.1 at depth 14, as win probability p = sigmoid(0.0024 · cp). **Loss** is the win probability a move gives up compared with the best move.

| Player | Elo | Mean loss | Best move | Loss > 0.10 | Loss > 0.25 |
|---|---|---|---|---|---|
| Network alone (highest q) | ≈1050* | 0.0798 | 29.0% | 24.8% | 9.5% |
| tiny-chess, 1k nodes | ≈1500 | 0.0489 | 29.8% | 15.5% | 2.5% |
| tiny-chess, 10k nodes | ≈1780 | 0.0359 | 34.8% | 9.5% | 1.5% |
| tiny-chess, 100k nodes | ≈1895 | 0.0288 | 40.0% | 6.8% | 1.2% |
| tiny-chess, 1M nodes | ≈1900 (games: **1938**) | 0.0285 | 36.5% | 6.8% | 0.5% |
| Full-width minimax, depth 4 | ≈1680 | 0.0401 | 33.2% | 11.2% | 2.2% |
| Full-width minimax, depth 5 (10 s/move) | ≈1730 | 0.0380 | 34.5% | 10.2% | 2.2% |
| Stockfish UCI_Elo 1500 | 1500 | 0.0487 | 25.6% | 13.2% | 2.9% |
| Stockfish UCI_Elo 1800 | 1800 | 0.0351 | 33.9% | 8.4% | 1.9% |
| Stockfish UCI_Elo 2100 | 2100 | 0.0188 | 43.0% | 3.1% | 0.2% |
| Stockfish UCI_Elo 2400 | 2400 | 0.0093 | 57.1% | 0.6% | 0.0% |

The Stockfish rows are the calibration points; their Elo is the `UCI_Elo` level. The other Elo values are estimates, interpolated from mean loss on a log scale between those points. \*The network-alone value is extrapolated below 1500 and is rough. The games agree at 1M nodes (estimate 1900, games 1938). At blitz they come out lower: about 150k nodes per move measured 1715 in games, against about 1895 estimated for 100k. Treat these estimates as optimistic.

Findings:
- **The selective search beats brute force.** At 100k nodes (0.6 s) it gives up less than full-width minimax at depth 5, which takes 10 s.
- **Gains stop after about 100k nodes.** Most remaining errors lose material a few plies past the end of the searched line. The network's static judgment of unsettled positions (exchanges, checks) is now the limit, not the search.

## How the search works

The full design, with every formula, is in [`docs/search.md`](docs/search.md). In short:

- **Two actions.** *Probe* evaluates one child position (its value). *Expand* evaluates a position and gets its value and the value of every legal move at once. The search chooses between them by expected information per unit of cost.
- **Credences.** Every move has a belief (mu, sigma) in logit space:
  - an unexplored move starts from the network's q;
  - a probed move uses the child's value;
  - an expanded move backs up its subtree.

  From these the search computes each move's **probability of being best**. The probabilities weight the effort below each node, and a node's sigma combines its children's sigmas with how much its value has moved.
- **Selection.** Each batch takes the leaf actions with the highest weight per unit of cost, through a parallel threshold sweep over the tree with branch-and-bound pruning. It is deterministic, so runs repeat exactly.
- **Redistribution.** Every few batches the search learns which values are trending and refreshes the beliefs incrementally. The root keeps a leader and a challenger and shares effort between them.
- **Storage budget.** Low-value subtrees are collapsed to summaries, so a fixed memory budget holds very long searches.
- **Pipeline.** The tree stays on the CPU (OpenMP). Network batches (4096 positions) run on custom CUDA kernels on a separate thread, while the CPU prepares the next batch. Child encodings are patched from the parent rather than rebuilt.
- **Throughput:** 505–555k network evaluations per second at 1M nodes on a GTX 1060. That is 4× the first version.

## How the network was trained

The training is described in full in [`docs/training.md`](docs/training.md). In brief, it ran from random weights in about 54 hours on one GPU:

1. **Value trunk.** Trained on [chess-av-mates](https://huggingface.co/datasets/Ramora0/chess-av-mates), 527M positions with Stockfish win probabilities for every legal move (ChessBench-derived). 210M positions.
2. **Move head (q).** Trained to predict every legal move's win probability, first on a frozen trunk, then jointly. 400M positions.
3. **Online distillation.** The network played about 549k games against Stockfish 14.1 at depths 1–3 without search. Each of its decisions was labelled by Stockfish and mixed back into training. 1.83B positions.

The architecture is a sparse mixture of experts: each position is routed to the top 3 of 80 small residual experts. Every legal move is then scored through 120 taps on the experts' hidden states.

## Build and run

Requirements: Linux, CUDA (nvcc), g++ with OpenMP. The default target is a Pascal GPU (`sm_61`); pass `ARCH=sm_86` or similar for other GPUs.

```bash
make            # builds build/tiny-chess and build/bench, then runs the tests
./build/tiny-chess
```

The engine speaks UCI and loads `weights/tiny-chess-1305.pt` by default; the `Weights` option overrides it. Useful options:
- `Hash`: storage budget in MB;
- `Threads`, `Batch`;
- `SearchMode`: `hybrid` (default), `policy`, `minimax` or `playouts`, the last three being reference modes;
- `MultiPV`.

`go nodes N`, `go movetime`, and clock-based `go` are supported.

The tools in [`tools/`](tools) are Python and are used for measurement only; the engine never runs Python. They need `python-chess`, and Stockfish on `PATH` or in `STOCKFISH=/path/to/stockfish`.

| Tool | What it does |
|---|---|
| `match.py` | games against Stockfish `UCI_Elo` levels; `--hybrid-nodes` for fixed nodes per move |
| `move_quality.py` | the benchmark above |
| `blunders.py` | shows the engine's lines next to Stockfish's for its worst moves |
| `tune.py` | parameter search, with tune and check sets split by game |
| `positions.py` | builds graded benchmark positions from a PGN |

## Layout

```
src/          engine: encoding, checkpoint reader, CPU and CUDA network, search, UCI
tests/        C++ tests (encoding, network CPU == PyTorch fixture, CUDA == CPU, search)
tools/        bench (C++) and measurement scripts (Python)
weights/      the network (PyTorch .pt, read directly by the engine)
docs/         search design and training notes
results/      match games (PGN, JSONL)
third_party/  chess.hpp, the Disservin chess-library (MIT)
```

## License

MIT, see [LICENSE](LICENSE). `third_party/chess.hpp` keeps its own MIT license. The network was trained on [chess-av-mates](https://huggingface.co/datasets/Ramora0/chess-av-mates) (CC-BY-4.0).
