# Vendored nnue-pytorch: what is here and what we changed

Source: https://github.com/official-stockfish/nnue-pytorch at commit
`aa2fff2f4a67d1a268dad991fcc03430781fde15` ("Fix FT backward for l1_half > 1024 and remove unused variable").
License: GPL-3.0 (see `LICENSE`). Because this folder is GPL-3, so is anything distributed together with it.

Only what the training scripts import is kept: `model/` (the network definition, quantization, the `.nnue`
reader/writer) and `data_loader/` (the Python bindings plus the C++ binpack loader sources and their CMake file),
plus the upstream PGO build script `compile_data_loader.sh`. Everything else upstream (the Lightning trainer
`train.py`, `serialize.py`, docs, docker files, tests) is not needed and is left out. No files were added or deleted
inside `model/` and `data_loader/`; six files are modified, all shown in full below.

## The changes

1. **`violent_mode` in the loader** (`data_loader/config.py`, `data_loader/cpp/training_data_loader_structs.h`,
   `data_loader/cpp/training_data_loader.cpp`). A new skip-config field: 0 = upstream behaviour; 1 = keep only
   violent positions and do not apply SF's "best move is a capture / side to move is in check" filter; 2 = keep only
   non-violent positions. Violent is the PlentyChess rule: side to move in check, or a good capture available
   (victim >= attacker by 1/3/3/5/9, or the target is undefended), or a promotion available (free push or capture).
   The same rule is in `../move_lines.py` and in the engine. The remaining skip rules (random, early-ply, piece-count,
   wld) are unchanged. The ctypes struct gets the new `int` field at the end, matching the C++ struct.
2. **Python 3.10 compatibility** (upstream needs 3.12): `data_loader/_native.py` replaces two `type X = ...`
   statements with plain assignments; `model/quantize.py` takes `NotRequired`/`TypedDict` from `typing_extensions`.
3. **No numba** (`model/utils/serialize.py`): if numba is missing, `njit` becomes a no-op and the LEB128 decoder
   used to read compressed `.nnue` arrays is replaced by a vectorized NumPy version with identical results (the
   un-jitted per-byte loop is very slow on SF19's 100 MB net).

## Full diff against aa2fff2

```diff
diff --git a/data_loader/_native.py b/data_loader/_native.py
index c818ce4..af1313d 100644
--- a/data_loader/_native.py
+++ b/data_loader/_native.py
@@ -247,8 +247,8 @@ class CDataLoaderAPI:
         ]
 
 
-type SparseBatchPtr = ctypes._Pointer[SparseBatch]
-type FenBatchPtr = ctypes._Pointer[FenBatch]
+SparseBatchPtr = ctypes.POINTER(SparseBatch)  # Python 3.10: no `type` statement
+FenBatchPtr = ctypes.POINTER(FenBatch)
 
 try:
     c_lib = CDataLoaderAPI()
diff --git a/data_loader/config.py b/data_loader/config.py
index dd39814..b776f50 100644
--- a/data_loader/config.py
+++ b/data_loader/config.py
@@ -44,6 +44,8 @@ class DataloaderSkipConfig:
     """Ply soft filter control point x4."""
     ply_y4: float = 0.75
     """Ply soft filter control point y4."""
+    violent_mode: int = 0
+    """sfvio: 0 upstream; 1 only violent positions (PlentyChess rule, capture/check filter off); 2 only non-violent."""
 
 
 @dataclass
@@ -73,6 +75,7 @@ class CDataloaderSkipConfig(ctypes.Structure):
         ("ply_y3", ctypes.c_double),
         ("ply_x4", ctypes.c_double),
         ("ply_y4", ctypes.c_double),
+        ("violent_mode", ctypes.c_int),
     ]
 
     def __init__(self, config: DataloaderSkipConfig):
@@ -97,6 +100,7 @@ class CDataloaderSkipConfig(ctypes.Structure):
             ply_y3=config.ply_y3,
             ply_x4=config.ply_x4,
             ply_y4=config.ply_y4,
+            violent_mode=config.violent_mode,
         )
 
 
diff --git a/data_loader/cpp/training_data_loader.cpp b/data_loader/cpp/training_data_loader.cpp
index 844578d..d75e449 100644
--- a/data_loader/cpp/training_data_loader.cpp
+++ b/data_loader/cpp/training_data_loader.cpp
@@ -769,8 +769,41 @@ FenBatch* FenBatchStream::next() {
     return nullptr;
 }
 
+
+// sfvio: the PlentyChess violent rule (dump_plenty.cpp): side to move in check, or a "good" capture available
+// (victim >= attacker by 1/3/3/5/9, or the target undefended), or a promotion available (free push or capture).
+static bool sfvio_violent(const Position& pos) {
+    static const int VAL[6] = {1, 3, 3, 5, 9, 100};
+    const Color stm = pos.sideToMove();
+    if (pos.isCheck()) return true;
+    for (Square sq : pos.piecesBB(!stm)) {
+        const Piece victim = pos.pieceAt(sq);
+        if (victim.type() == PieceType::King) continue;
+        const Bitboard att = pos.attackers(sq, stm);
+        if (!att.any()) continue;
+        const bool defended = pos.isSquareAttacked(sq, !stm);
+        for (Square a : att)
+            if (!defended || VAL[ordinal(victim.type())] >= VAL[ordinal(pos.pieceAt(a).type())]) return true;
+    }
+    const Piece pawn(PieceType::Pawn, stm);
+    const int r7 = stm == Color::White ? 6 : 1, dir = stm == Color::White ? 8 : -8;
+    for (Square sq : pos.piecesBB(pawn)) {
+        const int s = ordinal(sq);
+        if (s / 8 != r7) continue;
+        const int to = s + dir;
+        if (pos.pieceAt(Square(to)) == Piece::none()) return true;
+        for (int df : {-1, 1}) {
+            const int file = (s & 7) + df;
+            if (file < 0 || file > 7) continue;
+            const Piece t = pos.pieceAt(Square(to + df));
+            if (t != Piece::none() && t.color() != stm) return true;
+        }
+    }
+    return false;
+}
+
 std::function<bool(const TrainingDataEntry&)> make_skip_predicate(DataloaderSkipConfig config) {
-    if (!config.filtered && !config.wld_filtered && config.random_fen_skipping <= 0
+    if (!config.violent_mode && !config.filtered && !config.wld_filtered && config.random_fen_skipping <= 0
         && config.early_fen_skipping < 0 && config.soft_early_fen_skipping <= 0)
     {
         return nullptr;
@@ -914,7 +947,10 @@ std::function<bool(const TrainingDataEntry&)> make_skip_predicate(DataloaderSkip
 
         if (config.random_fen_skipping && (prng() < random_skip_threshold))
             return true;
-        if (config.filtered && (e.isCapturingMove() || e.isInCheck()))
+        if (config.violent_mode) {
+            if (sfvio_violent(e.pos) != (config.violent_mode == 1))
+                return true;
+        } else if (config.filtered && (e.isCapturingMove() || e.isInCheck()))
             return true;
 
         if (config.wld_filtered)
diff --git a/data_loader/cpp/training_data_loader_structs.h b/data_loader/cpp/training_data_loader_structs.h
index 1e12f2b..63af6ac 100644
--- a/data_loader/cpp/training_data_loader_structs.h
+++ b/data_loader/cpp/training_data_loader_structs.h
@@ -14,6 +14,8 @@ struct DataloaderSkipConfig {
     double pc_y0, pc_y1, pc_y2, pc_y3, pc_y4;
     double ply_x1, ply_y1, ply_x2, ply_y2,
            ply_x3, ply_y3, ply_x4, ply_y4;
+    int    violent_mode;   // sfvio: 0 as upstream; 1 keep only violent positions (in check, a good capture or a
+                           // promotion available; the capture/check filter is not applied); 2 keep only non-violent
 };
 
 struct DataloaderDDPConfig {
diff --git a/model/quantize.py b/model/quantize.py
index b5d0bca..f0d7b53 100644
--- a/model/quantize.py
+++ b/model/quantize.py
@@ -1,6 +1,8 @@
 from collections.abc import Callable
 from dataclasses import dataclass
-from typing import TYPE_CHECKING, NotRequired, TypedDict
+from typing import TYPE_CHECKING
+
+from typing_extensions import NotRequired, TypedDict  # Python 3.10
 
 import torch
 
diff --git a/model/utils/serialize.py b/model/utils/serialize.py
index 7a4d656..279e0c0 100644
--- a/model/utils/serialize.py
+++ b/model/utils/serialize.py
@@ -7,7 +7,15 @@ from typing import BinaryIO
 import numpy as np
 import numpy.typing as npt
 import torch
-from numba import njit
+try:
+    from numba import njit
+
+    HAVE_NUMBA = True
+except ImportError:  # Python 3.10 without numba: plain-Python encoder, vectorized NumPy decoder below
+    HAVE_NUMBA = False
+
+    def njit(f):
+        return f
 from torch import nn
 
 from ..config import ModelConfig
@@ -94,6 +102,25 @@ def decode_leb_128_array(arr: bytes, n: int) -> npt.NDArray:
     return ints
 
 
+if not HAVE_NUMBA:
+
+    def decode_leb_128_array(arr: bytes, n: int) -> npt.NDArray:  # noqa: F811
+        """Vectorized signed LEB128 decoding of the first n values (same result as the loop above)."""
+        b = np.frombuffer(arr, dtype=np.uint8).astype(np.int64)
+        ends = np.flatnonzero((b & 0x80) == 0)[:n]
+        assert len(ends) == n, "truncated LEB128 data"
+        b = b[: ends[-1] + 1]
+        starts = np.concatenate([[0], ends[:-1] + 1])
+        group = np.repeat(np.arange(n), ends - starts + 1)
+        pos = np.arange(len(b)) - starts[group]
+        values = np.zeros(n, dtype=np.int64)
+        np.add.at(values, group, (b & 0x7F) << (7 * pos))
+        shift = 7 * (ends - starts + 1)
+        negative = (b[ends] & 0x40) != 0
+        values[negative] -= np.left_shift(1, shift[negative])
+        return values.astype(np.float64)
+
+
 # hardcoded for now
 VERSION = 0x6A448AFA
 DEFAULT_DESCRIPTION = "Network trained with the https://github.com/official-stockfish/nnue-pytorch trainer."
```
