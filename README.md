# sfgpu: a chess engine that searches on the GPU

A complete, small chess engine whose **whole search runs on the GPU**: lazy PUCT (the tree search of AlphaZero and
Leela Chess Zero) over Stockfish 19's NNUE features, with the tree, the positions and the network evaluation all in
GPU memory. The CPU only starts *waves* of thousands of descents and watches the clock.

* ~4 million visits per second on a 2016 laptop GPU (GTX 1060 6 GB), 6–7× the same search driven by the CPU
* ≈ CCRL 3390 at 0.8 s per move against strong CPU engines given 0.2 s (details and caveats in
  [chapter 6](docs/06-uci-testing-and-strength.md))
* ~3,300 lines of engine code (CUDA / C++) and ~900 lines of training code (PyTorch), every part tested against a
  reference

The point of the repository is to show **how**, step by step: chess rules that run on a GPU, a neural network
evaluated bit-exactly on CPU and GPU, a sequential tree search turned into a parallel one, and the CUDA techniques
that made it fast.

## The three branches

| Branch | Engine | Strength (rough) | How complex |
|---|---|---|---|
| `initial-tinychess-2900` | **tiny-chess**: lazy PUCT inside a fork of lc0, on our own small policy+value net (GPU backend) | ≈2850 (Stockfish `UCI_Elo` scale) | lc0 fork, meson build, Python training |
| `plenty-chess-3200` | **plenty**: lazy PUCT on CPU threads, PlentyChess net + our heads and per-move side net (optional GPU evals) | ≈3200 CCRL | **simplest**: `make`, ~1.8k lines of engine |
| **`main`** (this one) | **sfgpu**: the whole lazy PUCT search on the GPU, Stockfish 19 features + our violent layer stacks and move head | ≈3400 CCRL | most complex (CUDA kernels), **strongest**; chapters and training |

This branch is the strongest engine and the one explained chapter by chapter. If you only want to see lazy PUCT in plain C++, start with `plenty-chess-3200` (one search file, CPU threads); `initial-tinychess-2900` is where the idea started, inside lc0.

## Chapters

| | Chapter | Code |
|---|---|---|
| 1 | [Chess on the GPU](docs/01-chess-on-the-gpu.md): bitboards without tables, legal moves, perft | `engine/chess.cuh` |
| 2 | [The network](docs/02-the-network.md): Stockfish 19 features, violent layer stacks, a move head | `engine/eval_ref.h` |
| 3 | [Lazy PUCT](docs/03-lazy-puct.md): the search algorithm | |
| 4 | [The search on the GPU](docs/04-search-on-the-gpu.md): waves, budget splitting, no collisions | `engine/search/select.cuh`, `engine/search.cu` |
| 5 | [Fast evaluation](docs/05-fast-eval.md): one kernel per phase, incremental accumulators | `engine/search/eval_*.cuh` |
| 6 | [Playing, testing, strength](docs/06-uci-testing-and-strength.md) | `engine/uci.cpp`, `tests/` |
| 7 | [Training](docs/07-training.md): the violent stacks and the move head | `training/` |

Read `engine/eval_ref.h` first: it is the whole network in plain C++, and every GPU kernel computes exactly that.

## Layout

```
engine/
  chess.cuh            board, attacks, legal moves, Zobrist keys (host + device)
  fen.h                FEN and UCI move text
  features.cuh         the network's input features, the violent rule, move features (host + device)
  net.h                weight file loader
  eval_ref.h           the network on the CPU: the reference
  search.cuh           the search's interface
  search.cu            host side: memory, the wave loop, results
  search/tree.cuh      nodes, edges, tasks, leaves, accumulator slots
  search/select.cuh    select: splitting a wave's descents among edges by PUCT
  search/eval_block.cuh   evaluation, simple version (one block per position)
  search/eval_phases.cuh  evaluation, fast version (one kernel per phase)
  uci.cpp              UCI protocol, time management, bench
tests/                 perft, CPU vs PyTorch, GPU vs CPU, test positions
training/              PyTorch training of the violent stacks and the move head, export to net/
net/                   the network (raw arrays, ~112 MB; see below)
```

## Quick start

Needs an NVIDIA GPU (compute capability 6.1 or newer), the CUDA toolkit and g++ with C++20.

```bash
make ARCH=sm_61            # sm_75 RTX 20xx, sm_86 RTX 30xx, sm_89 RTX 40xx
make test                  # perft, CPU vs PyTorch, GPU vs CPU, incremental accumulators
./build/sfgpu              # UCI; or point a GUI at build/sfgpu
./build/sfgpu bench 1000000 < tests/bench.fens
```

**The network** (`net/`, 112 MB of raw arrays) is in the repository. To rebuild it, run `training/export_net.py`
on Stockfish 19's `nn-1a298aa575a0.nnue` and the two trained checkpoints (see [training/README.md](training/README.md)),
or train your own. The engine reads the directory given on the command line, default `net/` of this repository.

## License

GPL-3.0. The network is derived from Stockfish 19's NNUE (GPL-3.0); `training/nnue/` is a copy of parts of
nnue-pytorch (GPL-3.0).
