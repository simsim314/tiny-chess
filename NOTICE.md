# Notices and modifications

## Based on Leela Chess Zero

`engine/` is a modified copy of [Leela Chess Zero (lc0)](https://github.com/LeelaChessZero/lc0), tag
v0.33.0-rc0, commit 9f45ea446baf9ce55e299250cde3053b7e93a035. lc0 is Copyright (C) The LCZero Authors
(`engine/AUTHORS`) and is distributed under the GNU General Public License version 3, with an additional
permission to link NVIDIA's CUDA and cuDNN libraries (`engine/README.md`, `engine/COPYING`). `engine/libs/lczero-common`
is lc0's lczero-common submodule, copied as plain files.

Modifications, December 2026 (tiny-chess):

- **Added** `src/neural/backends/tiny/`: an lc0 backend (`--backend=tiny`) that runs the tiny-chess network on
  the GPU (CUDA kernels in `net_cuda.cu`, CPU reference in `net_cpu.cpp`, a reader for PyTorch checkpoints in
  `checkpoint.cpp`).
- **Added** `src/search/lazy/lazy.cc`: the lazy PUCT search (`lc0 lazy`).
- **Changed** `src/neural/backend.h`, `src/neural/memcache.cc`: optional per-move values (`mq`) in evaluation
  results and the cache, and a split `ComputeAsync` / `Wait` computation.
- **Changed** `src/search/classic/` (`node.h`, `params.cc`, `params.h`, `search.cc`): options to seed unvisited
  moves with the backend's move values and to mix them into backed-up values (off by default).
- **Changed** `meson.build`: builds the lazy search and the tiny backend.
- **Changed** `src/chess/uciloop.cc`, `src/main.cc`, `src/version.h`: the engine identifies itself as tiny-chess
  (based on Lc0) in its UCI id and startup banner.

## Third-party code

- `engine/src/neural/backends/tiny/chess.hpp`: Disservin's chess library, MIT License, Copyright (c) 2023 disservin
  (`engine/src/neural/backends/tiny/LICENSE-chess-library`).

## tiny-chess

The network, its training code (`training/`), the tools (`tools/`) and the additions listed above are by
Michael Simkin, developed with Claude (Anthropic's AI coding agent), 2026, and are distributed under GPL-3.0 as
part of this work.
