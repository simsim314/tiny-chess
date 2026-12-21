# 1. Chess on the GPU

File: [`engine/chess.cuh`](../engine/chess.cuh) (about 300 lines), test: [`tests/perft.cu`](../tests/perft.cu).

The search generates moves, makes moves and tests for check millions of times per second, all inside CUDA kernels.
That rules out the usual engine tricks that rely on large lookup tables (magic bitboards need ~800 KB of tables,
and table lookups from thousands of threads at once miss the caches). The rules here use **no tables at all**: every
attack set is computed with a few bit operations, the same code compiles for the CPU (`HD` = `__host__ __device__`),
and the CPU copy is what the tests check against.

## The board

```cpp
struct Board {
    u64 color[2];          // white pieces, black pieces
    u64 type[6];           // pawns, knights, bishops, rooks, queens, kings (both colours)
    u64 key;               // Zobrist key
    uint8_t stm, castle, ep, rule50;
};                         // 80 bytes
```

Eight bitboards and four bytes. A piece of colour `c` and type `t` is `color[c] & type[t]`. Squares are a1 = 0 …
h8 = 63. A move is 16 bits: `from | to << 6 | flag << 12` (flag: promotion piece, en passant, castling).

## Attacks without tables

* **Knights, kings, pawns**: shifts of the square's bit with file masks so nothing wraps around the board edge.
* **Sliders** use *hyperbola quintessence*: for one line (file, rank, diagonal or anti-diagonal) through the square,

  ```cpp
  fwd = occ & mask;   rev = brev(fwd);
  fwd -= bit(sq);     rev -= brev(bit(sq));
  attacks = (fwd ^ brev(rev)) & mask;
  ```

  Subtracting the slider's bit borrows through the empty squares up to the first blocker; doing the same on the
  bit-reversed board gives the other direction. On the GPU `brev` is one instruction (`__brevll`); on the CPU a
  few shifts. A bishop is two lines, a rook two lines, a queen four.

## Legal moves

`gen_pseudo` writes the pseudo-legal moves; `legal_after(b, m)` keeps a move if our king is not attacked
afterwards. It does not make the move: it builds the occupancy after the move (`occ ^ from | to`, minus the pawn
taken en passant, plus the castling rook) and the enemy pieces minus the captured one, then asks whether any enemy
piece attacks the king's square on that board. Castling checks its path and the squares the king crosses when it
is generated.

## Zobrist keys from a hash function

Keys for repetition detection usually come from a table of random numbers. Here every key is
`splitmix64(index)`, computed on the fly, identical on host and device. `make_move` updates the key incrementally;
the en-passant square counts only when a capture is actually possible, so transpositions get equal keys.

## GPU-specific lessons

Two things matter far more on the GPU than on the CPU:

1. **Never index a small array with a runtime value** inside a hot kernel. `b.type[t]` with a runtime `t` forces the
   whole array into *local memory* (which is DRAM, behind the cache), and NVCC sometimes does this even for code
   like `if (j == k) x = arr[j]`. `chess.cuh` therefore has `colr(b, c)`, `typr(b, t)`, `xor_color`, `xor_type`:
   unrolled loops of selects, which stay in registers. Check with `cuobjdump -sass build/search.o | grep LDL`.
2. **Never use -1 as an index**. `piece_on()` returns -1 for an empty square; an earlier version used it as an
   index and NVCC at -O3 miscompiled *unrelated* code. `type_on()` is branchless and always returns 0..5.

## Test

```
make build/perft && ./build/perft
```

Perft counts the leaf nodes of the legal-move tree to a fixed depth. The six standard positions from the Chess
Programming Wiki (start position, "Kiwipete", and four positions full of castling, en passant and promotion corner
cases) must give the published numbers, on the CPU and on the GPU (one thread per position two plies down). Every
node also checks that the incremental Zobrist key equals a key computed from scratch.
