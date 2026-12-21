"""Batched C move generation and short king-capture rollouts."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import NamedTuple

import numpy as np


NO_SQUARE = 64
MAX_MOVES = 4096
BATCH_SIZE = 16384


class Board(ct.Structure):
    _fields_ = [
        ("squares", ct.c_uint8 * 64),
        ("side", ct.c_uint8),
        ("castling", ct.c_uint8),
        ("ep", ct.c_uint8),
        ("king", ct.c_uint8 * 2),
        ("halfmove", ct.c_uint32),
        ("fullmove", ct.c_uint32),
    ]


class RolloutPosition(NamedTuple):
    fen: str
    moves: tuple[int, ...]
    ply: int
    played_move: int | None
    king_capture_available: bool
    missed_king_capture: bool
    kings_touching: bool


def compile_generator(target, source=None):
    source = source or Path(__file__).with_suffix(".c")
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O3", "-march=native",
                    "-fPIC", "-shared", str(source), "-o", str(target)], check=True)


def touching(first, second):
    return first < 64 and second < 64 and max(abs((first & 7) - (second & 7)),
                                             abs((first >> 3) - (second >> 3))) == 1


class KingCapture:
    def __init__(self, library):
        self.library = ct.CDLL(str(library))
        definitions = {
            "kc_parse": ([ct.c_char_p, ct.c_size_t, ct.POINTER(Board)], ct.c_int),
            "kc_moves": ([ct.POINTER(Board), ct.POINTER(ct.c_uint16)], ct.c_int),
            "kc_apply": ([ct.POINTER(Board), ct.c_uint16], None),
            "kc_format": ([ct.POINTER(Board), ct.POINTER(ct.c_char)], None),
            "kc_batch": ([ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p,
                          ct.c_void_p, ct.c_void_p, ct.c_size_t], ct.c_int64),
        }
        for name, (parameters, result) in definitions.items():
            function = getattr(self.library, name)
            function.argtypes = parameters
            function.restype = result

    def parse(self, fen):
        board = Board()
        encoded = fen.encode("ascii")
        if not self.library.kc_parse(encoded, len(encoded), ct.byref(board)):
            raise ValueError(f"Invalid standard-format FEN: {fen}")
        return board

    def format(self, board):
        buffer = ct.create_string_buffer(128)
        self.library.kc_format(ct.byref(board), buffer)
        return buffer.value.decode("ascii")

    def moves(self, board):
        buffer = (ct.c_uint16 * MAX_MOVES)()
        count = self.library.kc_moves(ct.byref(board), buffer)
        return tuple(buffer[:count])

    def play(self, board, move):
        if move not in self.moves(board):
            raise ValueError(f"Invalid move ID {move} for {self.format(board)}")
        result = Board.from_buffer_copy(board)
        self.library.kc_apply(ct.byref(result), move)
        return result

    def labels(self, fens):
        """Read the Arrow UTF-8 buffers directly and return offsets and packed move IDs."""
        import pyarrow as pa

        if fens.null_count:
            raise ValueError("The FEN column contains null values.")
        if not pa.types.is_string(fens.type):
            fens = fens.cast(pa.string())
        rows = len(fens)
        if not rows:
            return np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint8)
        _, source_offsets, data = fens.buffers()
        offsets = np.empty(rows + 1, dtype=np.int32)
        captures = np.empty(rows, dtype=np.uint8)
        moves = np.empty(rows * 64, dtype=np.uint16)

        def fill():
            return self.library.kc_batch(source_offsets.address + fens.offset * 4, data.address,
                                         rows, offsets.ctypes.data, moves.ctypes.data,
                                         captures.ctypes.data, len(moves))

        total = fill()
        if total < 0:
            raise ValueError(f"Invalid FEN at batch row {-total-1}: {fens[-total-1].as_py()}")
        if total > len(moves):
            moves = np.empty(total, dtype=np.uint16)
            if fill() != total:
                raise RuntimeError("Move-generation count changed.")
        return offsets, moves[:total], captures

    def rollout(self, fen, plies, rng, miss_rate=0.10, seek_contact=False):
        """Sample short continuations. Capture preference belongs to the sampler."""
        if not 1 <= plies <= 3 or not 0 <= miss_rate <= 1:
            raise ValueError("Use one to three plies and a miss rate between zero and one.")
        board = self.parse(fen)
        for ply in range(plies + 1):
            moves = self.moves(board)
            enemy_king = board.king[board.side ^ 1]
            captures = [move for move in moves if (move & 63) == enemy_king]
            played = None
            if moves and ply < plies:
                if captures and (len(captures) == len(moves) or rng.random() >= miss_rate):
                    played = rng.choice(captures)
                else:
                    ordinary = [move for move in moves if (move & 63) != enemy_king] if captures else moves
                    contacts = []
                    if seek_contact and not captures:
                        king = board.king[board.side]
                        contacts = [move for move in ordinary if (move >> 6) == king
                                    and touching(move & 63, enemy_king)]
                    played = rng.choice(contacts or ordinary)
            yield RolloutPosition(self.format(board), moves, ply, played, bool(captures),
                                  bool(captures and played is not None and (played & 63) != enemy_king),
                                  touching(*board.king))
            if played is None:
                break
            self.library.kc_apply(ct.byref(board), played)


_ENGINE = None


def initialize_worker(library):
    global _ENGINE
    _ENGINE = KingCapture(library)


def process_shard(path, limit, rollout_rate, miss_rate, seed, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    rows = min(limit, parquet.metadata.num_rows)
    rng = Random(seed)
    roots = iter(sorted(rng.sample(range(rows), round(rows * rollout_rate))))
    root = next(roots, None)
    schema = pa.schema([("fen", pa.string()), ("moves", pa.list_(pa.uint16())),
                        ("source_row", pa.int32()), ("ply", pa.uint8()), ("played_move", pa.uint16()),
                        ("king_capture_available", pa.bool_()), ("missed_king_capture", pa.bool_()),
                        ("kings_touching", pa.bool_())])
    stats = dict(source_rows=0, move_ids=0, relabelled_king_captures=0, generated_rows=0,
                 rollout_sources=0, capture_options=0, missed_captures=0, captures_played=0,
                 touching_kings=0, terminal_rows=0, native_seconds=0.0)
    partial = output.with_suffix(".parquet.part") if output else None
    with ExitStack() as stack:
        writer = stack.enter_context(pq.ParquetWriter(partial, schema, compression="zstd")) if output else None
        first = 0
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=["fen"], use_threads=False):
            fens = batch.column(0).slice(0, rows - first)
            if not pa.types.is_string(fens.type):
                fens = fens.cast(pa.string())
            started = time.perf_counter()
            offsets, moves, captures = _ENGINE.labels(fens)
            stats["native_seconds"] += time.perf_counter() - started
            stats["source_rows"] += len(fens)
            stats["move_ids"] += len(moves)
            stats["relabelled_king_captures"] += int(captures.sum())
            end = first + len(fens)
            if writer:
                lists = pa.ListArray.from_arrays(pa.array(offsets), pa.array(moves))
                false = pa.array(np.zeros(len(fens), dtype=np.bool_))
                writer.write_batch(pa.RecordBatch.from_arrays(
                    [fens, lists, pa.array(np.arange(first, end, dtype=np.int32)),
                     pa.array(np.zeros(len(fens), dtype=np.uint8)), pa.nulls(len(fens), type=pa.uint16()),
                     pa.array(captures.astype(np.bool_)), false, false],
                    schema=schema,
                ))
            augmented = []
            while root is not None and root < end:
                trajectory = list(_ENGINE.rollout(fens[root-first].as_py(), rng.randint(1, 3), rng,
                                                 miss_rate, seek_contact=rng.randrange(3) == 0))
                stats["rollout_sources"] += 1
                for position, following in zip(trajectory, trajectory[1:]):
                    if position.king_capture_available and not following.moves:
                        # Verify that the terminal transition was a king capture, rather than a stalemate.
                        board = _ENGINE.parse(position.fen)
                        if (position.played_move & 63) == board.king[board.side ^ 1]:
                            stats["captures_played"] += 1
                for position in trajectory[1:]:
                    stats["generated_rows"] += 1
                    stats["move_ids"] += len(position.moves)
                    stats["capture_options"] += position.king_capture_available
                    stats["missed_captures"] += position.missed_king_capture
                    stats["touching_kings"] += position.kings_touching
                    stats["terminal_rows"] += not position.moves
                    if writer:
                        augmented.append({**position._asdict(), "source_row": root})
                root = next(roots, None)
            if augmented:
                writer.write_table(pa.Table.from_pylist(augmented, schema=schema))
            first = end
            if first == rows:
                break
    if partial:
        partial.replace(output)
    return {**stats, "pid": os.getpid()}


def shard_sample(directory, count):
    shards = sorted(directory.glob("*.parquet"))
    if not shards:
        raise ValueError(f"No Parquet shards in {directory}.")
    indices = np.linspace(0, len(shards) - 1, num=min(count, len(shards)), dtype=int)
    return [shards[i] for i in indices], indices


def benchmark(args):
    if min(args.workers, args.shards, args.rows_per_shard) <= 0:
        raise ValueError("Worker, shard, and row counts must be positive.")
    if not 0 <= args.rollout_rate <= 1 or not 0 <= args.miss_rate <= 1:
        raise ValueError("Rollout and miss rates must be between zero and one.")
    paths, indices = shard_sample(args.data, args.shards)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        if any((args.output / path.name).exists() for path in paths):
            raise FileExistsError(f"Selected output shards already exist in {args.output}.")
    with TemporaryDirectory() as directory:
        library = Path(directory) / "king_capture.so"
        compile_generator(library)
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=initialize_worker, initargs=(library,)) as pool:
            jobs = [pool.submit(process_shard, path, args.rows_per_shard, args.rollout_rate, args.miss_rate,
                                args.seed + int(index), args.output / path.name if args.output else None)
                    for path, index in zip(paths, indices, strict=True)]
            reports = [job.result() for job in jobs]
        elapsed = time.perf_counter() - started
    totals = {key: sum(report[key] for report in reports) for key in reports[0] if key != "pid"}
    totals["worker_processes"] = len({report["pid"] for report in reports})
    totals["elapsed_seconds"] = round(elapsed, 3)
    totals["source_rows_per_second"] = round(totals["source_rows"] / elapsed)
    totals["output_rows_per_second"] = round((totals["source_rows"] + totals["generated_rows"]) / elapsed)
    totals["native_seconds"] = round(totals["native_seconds"], 3)
    return totals
