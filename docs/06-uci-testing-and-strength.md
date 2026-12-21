# 6. Playing, testing, strength

File: [`engine/uci.cpp`](../engine/uci.cpp).

## UCI

`build/sfgpu [NET_DIR]` speaks UCI, so any chess GUI (Cute Chess, Arena, BanksiaGUI) or match runner (fastchess,
cutechess-cli) can use it. Time per move is `movetime − MoveOverhead`, or for a clock
`min(time / 2, time / movestogo + 3/4 · increment) − MoveOverhead` (movestogo = 30 when not given).

| Option | Default | Meaning |
|---|---|---|
| `GpuMB` | 0 (≈4.3 GB) | GPU memory to use; set before the first `isready`/`go`. 3000 is enough at a few seconds per move |
| `MoveOverhead` | 30 | ms kept back per move |
| `Cpuct`, `CpuctBase`, `CpuctFactor`, `Fpu`, `PolicyTemp` | 2.3, 38739, 5.88, 0.9, 0.84 | PUCT ([chapter 3](03-lazy-puct.md)) |
| `ExpandVisits` | 4 | lazy expansion threshold |
| `WaveMax`, `WaveDiv`, `WaveMin` | 16384, 16, 32 | wave size = clamp(root visits / WaveDiv, WaveMin, WaveMax) |
| `Threads`, `Hash` | | accepted and ignored |

`build/sfgpu bench NODES [NET_DIR] < tests/bench.fens` searches each position to NODES visits and prints speed,
statistics and the principal variation.

`tools/match.py` (python-chess) plays matches against any UCI engine with per-move times or clocks, balanced
openings with both colours and adjudication; see its `--help`. Two GPU engines can share one card if their memory
budgets add up (e.g. `GpuMB=3000` for sfgpu).

## Tests

`make test` runs four checks, each a link in the chain *trainer → CPU reference → GPU kernels → search*:

| Test | Compares | Must be |
|---|---|---|
| `perft` | move generation, CPU and GPU, with Zobrist keys | the published counts |
| `test_ref` | `eval_ref.h` vs the PyTorch trainer (500 positions, 17k moves) | flags/features exact, value ±2, d ±0.001 |
| `test_eval` | GPU kernels vs `eval_ref.h` (17.5k positions, 572k moves) | value exact, priors ±1e-4 |
| `sfgpu_check bench` | incremental accumulators vs full rebuilds (~4.6M) | zero differences |

The search itself is not deterministic: backed-up values are added with float atomics in varying order, so two runs
of the same search differ slightly (on 40 test positions at 300k visits, 39 of 40 best moves agree between runs).

## Speed (GTX 1060 6 GB)

| | visits/s |
|---|---|
| lazy PUCT in lc0 (CPU tree, 6 threads), same network on the GPU | 610k |
| this engine, `bench 300000` on `tests/bench.fens` | ~4.0M |

The bandwidth limit of the 1060 for this network is around 6M evaluations/s, i.e. ~15M visits/s at the measured
mix of ~0.4 evaluations per visit; GPUs with more bandwidth and cache should scale roughly with bandwidth.

## Strength

All games on one laptop (i7-8750H, 6 cores; GTX 1060 6 GB), balanced openings with both colours, adjudication by
the opponent's evaluation. sfgpu has no tablebases; the CPU engines had 3–4 piece Syzygy.

| Opponent (CCRL 40/40 ≈ rating) | Time per move | Games | sfgpu score |
|---|---|---|---|
| Weiss 2.0 (6 threads) | sfgpu 0.8 s vs 0.2 s | 20 | 10 (+3 =14 −3) |
| Laser 1.7 (6 threads) | 0.8 s vs 0.2 s | 20 | 11.5 (+7 =9 −4) |
| Xiphos 0.6 (6 threads) | 0.8 s vs 0.2 s | 20 | 10.5 (+5 =11 −4) |
| **gauntlet total** | | 60 | **32 (53%) ≈ CCRL 3390 ± 55** at 4× time odds |
| PlentyChess alpha-beta with a GPU-evaluated net of ours (≈ CCRL 3400 on the same gauntlet), 3–4 TB | 0.8 s each | 40 | 30 (+27 =6 −7) |
| Leela Chess Zero 0.33, T1-256x10 net (GPU) | 0.8 s each | 40 | 4.5 (+0 =9 −31) |
| Stockfish 19 (6 threads) | 1 s vs 0.2 s | 5 | 0.5 |

Honest reading: the engine is a solid ~3400 CCRL-level engine when it gets 4× the time of strong CPU engines, but a
Leela net searching ~1.5k positions per move beats it clearly at equal time, and Stockfish 19 is far stronger.
Most losses are tactical: a PUCT search on a value-only network still misses short tactics that alpha-beta sees.

### Not done (good exercises)

* tree reuse between moves; tablebases; smarter time management;
* tuning cpuct / FPU / temperature / expand_visits for this network (they were tuned for an earlier, smaller
  network);
* more Leela-style training of the policy (here the move head is trained on ChessBench move values only).
