# plenty: lazy PUCT on a PlentyChess network

**The simplest of the three engines in this repository.** A tree search of the AlphaZero / Leela kind (PUCT), made
*lazy*, running on CPU threads over an NNUE network: PlentyChess 7.0's feature table plus 16 output heads and a small
per-move "side net" of ours that supplies the policy. One C++ file for the search, one header for the network,
optionally a small CUDA file that moves the value evaluations to the GPU.

## The three branches

| Branch | Engine | Strength (rough) | How complex |
|---|---|---|---|
| `initial-tinychess-2900` | **tiny-chess**: lazy PUCT inside a fork of lc0, on our own small policy+value net | ≈2850 (Stockfish `UCI_Elo` scale) | lc0 fork, meson build, Python training |
| **`plenty-chess-3200`** (this one) | **plenty**: lazy PUCT on CPU threads, PlentyChess net + our heads and side net | ≈3200 CCRL | **simplest**: `make`, ~1.8k lines of engine |
| `main` | **sfgpu**: the whole lazy PUCT search on the GPU, Stockfish 19 features + our violent layer stacks and move head | ≈3400 CCRL | most complex (CUDA kernels), **strongest**; with chapters and training |

Start here to understand lazy PUCT; go to `main` for the strongest engine and the step-by-step GPU chapters.

## Build

Needs g++ with C++20 and an x86-64 CPU with AVX2. The GPU build also needs an NVIDIA GPU and the CUDA toolkit.

```bash
make cpu                    # build/plenty         (CPU only, no CUDA needed)
make ARCH=sm_61             # build/plenty and build/plenty-gpu (sm_75 RTX 20xx, sm_86 RTX 30xx, sm_89 RTX 40xx)
make test                   # tablebase check + a short search on 8 positions
```

The network (`net/net-j1.bin`, 42 MB) and the 3–4 piece Syzygy tablebases (`syzygy/3-4`, 4.3 MB) are in the
repository; the Makefile bakes their absolute paths into the binaries (override with `NET=…` / `SYZYGY=…`, or the
UCI options `NetFile` / `SyzygyPath`).

## Use

`build/plenty` and `build/plenty-gpu` speak UCI: point any chess GUI (Cute Chess, Arena, BanksiaGUI) or match runner
(fastchess, cutechess-cli) at them.

```bash
./build/plenty-gpu
uci
position startpos moves e2e4
go movetime 1000
```

| Option | Default | Meaning |
|---|---|---|
| `Threads` | 6 | search threads |
| `Hash` | 1024 | MB for stored accumulators of expanded nodes |
| `MoveOverhead` | 30 | ms kept back per move |
| `ExpandVisits` | 4 | a node is expanded on the visit after this many (lazy PUCT) |
| `SyzygyPath` | `syzygy/3-4` | tablebases (empty = none) |
| `NetFile` | `net/net-j1.bin` | network |
| `Batch`, `GpuHash` | 16, 2048 | GPU build only: positions per GPU call per thread, GPU memory in MB for accumulators |
| `ChildValues` | false | GPU build: evaluate every child exactly at expansion instead of the side net (slower, not stronger) |

Batch mode for experiments: `build/plenty search --nodes N [--threads T] [--movetime MS]` reads positions (`fen` or
`id<TAB>fen`) on stdin and prints one JSON line per position; `build/plenty eval` prints the network's view of each
position (value, head, every move's score and prior). `PLENTY_CHECK=1` makes every run compare incremental
accumulators, move rows, violent flags and heads (and on the GPU build, GPU values) against full recomputation.

`tools/match.py` (needs `pip install chess`) plays matches against any UCI engine, see its `--help`.

## How it works

**The network** ([`engine/net.h`](engine/net.h)):
* PlentyChess 7.0's feature transformer (12×768 piece-square inputs per king bucket → 1792 int16 accumulators,
  pairwise product to 896 per side).
* 16 output heads = 8 piece-count buckets × {quiet, violent}. A position is *violent* when the side to move is in
  check, can capture without losing material, or can promote; the violent heads were retrained on such positions,
  where the original net was weakest.
* A per-move **side net** (712 multiply-adds per move): from the head's hidden activations and the feature rows the
  move changes, it predicts *d*, how much the move changes the value. The policy is
  `softmax(logit(E(v + d)) / 0.84)`, so the move ordering comes from the same value scale, no separate policy
  training target.
* Integer arithmetic with AVX2 (`maddubs`/`madd`), exactly reproducing the trainer's quantization.

**Lazy PUCT** ([`engine/plenty.cpp`](engine/plenty.cpp)):
* A node's first visit evaluates only its value (no move generation, no policy). Visits 2–4 back the same value up
  again for free. The 5th visit expands it: all legal moves, the side net's priors, children created on demand.
  Two thirds of the nodes in a tree are visited only once, so this saves most of the network work.
* Selection is PUCT with lc0-style `cpuct` growth, FPU reduction and policy temperature (2.3, 5.88, 0.9, 0.84).
* Threads descend one shared tree concurrently with virtual loss; edges hold packed visit counts.
* Accumulators are kept for expanded nodes; a new node builds its accumulator from the nearest stored ancestor by
  the piece changes in between (incremental NNUE).
* Tablebases: nodes with ≤4 pieces are exact terminals, and a root with ≤4 pieces plays the DTZ move at once.

**The GPU build** ([`engine/gpu.cu`](engine/gpu.cu)): the CPU threads still run the tree; value evaluations are
batched and computed on the GPU from accumulators stored on the GPU (`dp4a`), double-buffered with zero-copy
memory. It is only a little faster (the CPU side is the limit) — the `main` branch shows what happens when the whole
search moves to the GPU.

## Speed and strength (i7-8750H 6 cores, GTX 1060 6 GB)

| Build | visits/s (1M-node searches) |
|---|---|
| `plenty`, 1 thread | ~330k |
| `plenty`, 6 threads | ~1.3M |
| `plenty-gpu`, 6 threads | ~1.5M |

Strength, `plenty-gpu` with 3–4 piece tablebases, 6 threads, balanced openings with both colours:

| Opponent (CCRL 40/40 ≈ rating) | Time per move | Score |
|---|---|---|
| Xiphos 0.6 (3385), Weiss 2.0 (3380), Laser 1.7 (3337), 6 threads, 3–4 TB | plenty 0.8 s vs 0.2 s | 33/58 (57%) |
| tiny-chess (`initial-tinychess-2900`) | 0.8 s each | 18/20 |
| sfgpu (`main`) | 0.8 s each | 10/40 |

The gauntlet looks like ≈3400, but at 4× time odds; the head-to-head against `main` (≈3390 on the same gauntlet)
puts plenty about 190 Elo lower, hence ≈3200.

## Tests

`make test`: `tbtest` checks the tablebase port (5600 random ≤4-piece positions WDL-consistent under negamax, 420
won positions converted to mate by DTZ play-outs), then a short search. `PLENTY_CHECK=1` (above) checks the
incremental machinery.

## Files

```
engine/plenty.cpp     search, UCI, batch modes
engine/net.h          the network: loading, AVX2 inference, side net
engine/gpu.cu/.h      GPU value evaluation (build with -DPLENTY_GPU)
engine/syzygy.cpp/.h  Syzygy probing (lc0's code, adapted)
engine/lib/           chess rules (board, move generation) from nnue-pytorch's data loader
net/net-j1.bin        the network
syzygy/3-4/           3–4 piece Syzygy tablebases
tests/                tablebase test, test positions
tools/match.py        match runner
```

## License

GPL-3.0. The feature table comes from PlentyChess 7.0 (GPL-3.0); `engine/lib/` is from nnue-pytorch's data loader (chess rules by Tomasz Sobczyk, MIT, and code under GPL-3.0);
`engine/syzygy.cpp` is adapted from Leela Chess Zero (GPL-3.0), which took it from Ronald de Man's tablebase probing code (cfish).
