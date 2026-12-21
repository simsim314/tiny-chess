"""Generate the king-capture move lists with CUDA and benchmark the batched path."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from ..king_capture import shard_sample


@contextmanager
def cuda_generator():
    with TemporaryDirectory() as directory:
        source = Path(__file__).with_suffix(".cu")
        target = Path(directory) / "king_capture_cuda.so"
        subprocess.run([os.environ.get("NVCC", "nvcc"), "-std=c++17", "-O3", "-arch=native",
                        "-Xcompiler=-fPIC", "--shared", str(source), "-o", str(target)], check=True)
        library = ct.CDLL(str(target))
        library.kc_cuda_create.argtypes = [ct.POINTER(ct.c_void_p)]
        library.kc_cuda_destroy.argtypes = [ct.c_void_p]
        library.kc_cuda_destroy.restype = None
        library.kc_cuda_error.argtypes = [ct.c_int]
        library.kc_cuda_error.restype = ct.c_char_p
        library.kc_cuda_batch.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
                                           ct.c_void_p, ct.c_void_p, ct.c_int, ct.POINTER(ct.c_int),
                                           ct.POINTER(ct.c_int), ct.POINTER(ct.c_float)]

        def check(code):
            if code:
                raise RuntimeError(library.kc_cuda_error(code).decode())

        workspace = ct.c_void_p()
        try:
            check(library.kc_cuda_create(ct.byref(workspace)))

            def labels(fens):
                import pyarrow as pa

                if fens.null_count:
                    raise ValueError("The FEN column contains null values.")
                if not pa.types.is_string(fens.type):
                    fens = fens.cast(pa.string())
                rows = len(fens)
                result_offsets = np.zeros(rows + 1, dtype=np.int32)
                if not rows:
                    return result_offsets, np.empty(0, dtype=np.uint16), 0.0
                _, offset_buffer, data = fens.buffers()
                offsets = np.frombuffer(offset_buffer, dtype=np.int32, count=rows + 1, offset=4 * fens.offset)
                first = int(offsets[0])
                if first:
                    offsets = offsets - first
                # Empty FENs are invalid, with the same error as the native CPU generator.
                if not offsets[-1]:
                    raise ValueError("Invalid FEN at batch row 0: ''")
                result_moves = np.empty(128 * rows, dtype=np.uint16)
                total, invalid, elapsed = ct.c_int(), ct.c_int(), ct.c_float()
                while True:
                    check(library.kc_cuda_batch(workspace, offsets.ctypes.data, data.address + first,
                                                rows, int(offsets[-1]), result_offsets.ctypes.data,
                                                result_moves.ctypes.data, len(result_moves), ct.byref(total),
                                                ct.byref(invalid), ct.byref(elapsed)))
                    if invalid.value:
                        index = invalid.value - 1
                        raise ValueError(f"Invalid FEN at batch row {index}: {fens[index].as_py()}")
                    if total.value <= len(result_moves):
                        return result_offsets, result_moves[:total.value], elapsed.value / 1000
                    result_moves = np.empty(total.value, dtype=np.uint16)

            yield labels
        finally:
            library.kc_cuda_destroy(workspace)


def benchmark(args):
    import pyarrow.parquet as pq

    if min(args.shards, args.rows_per_shard, args.batch_size) <= 0 or args.readers < 0:
        raise ValueError("Shard, row and batch counts must be positive, and reader count nonnegative.")
    paths, _ = shard_sample(args.data, args.shards)

    def read_shard(path, verify):
        remaining = args.rows_per_shard
        columns = ["fen", "moves"] if verify else ["fen"]
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=args.batch_size, columns=columns, use_threads=False):
            batch = batch.slice(0, remaining)
            yield batch
            remaining -= batch.num_rows
            if not remaining:
                break

    def read_batches(verify):
        if not args.readers:
            for path in paths:
                yield from read_shard(path, verify)
            return

        def materialize(path):
            return list(read_shard(path, verify))

        with ThreadPoolExecutor(max_workers=args.readers) as pool:
            pending_paths = iter(paths)
            pending = deque(pool.submit(materialize, next(pending_paths)) for _ in range(min(args.readers, len(paths))))
            while pending:
                shard = pending.popleft().result()
                path = next(pending_paths, None)
                if path is not None:
                    pending.append(pool.submit(materialize, path))
                yield from shard

    def run(labels, verify=False):
        rows = move_ids = 0
        device_seconds = batch_seconds = 0.0
        started = time.perf_counter()
        for batch in read_batches(verify):
            call_started = time.perf_counter()
            offsets, moves, device_time = labels(batch.column("fen"))
            batch_seconds += time.perf_counter() - call_started
            device_seconds += device_time
            if verify:
                expected = batch.column("moves")
                expected_offsets = expected.offsets.to_numpy()
                first, end = int(expected_offsets[0]), int(expected_offsets[-1])
                np.testing.assert_array_equal(offsets, expected_offsets - first)
                np.testing.assert_array_equal(moves, expected.values.slice(first, end - first).to_numpy())
            rows += batch.num_rows
            move_ids += len(moves)
        return rows, move_ids, device_seconds, batch_seconds, time.perf_counter() - started

    with cuda_generator() as labels:
        warmup = next(read_shard(paths[0], verify=False))
        labels(warmup.column("fen"))
        rows, moves, device, batches, wall = run(labels)
        verified_rows = run(labels, verify=True)[0] if args.verify else 0
    return {"source_rows": rows, "move_ids": moves, "verified_rows": verified_rows, "readers": args.readers,
            "kernel_seconds": round(device, 6), "batch_seconds": round(batches, 6),
            "elapsed_seconds": round(wall, 6), "kernel_rows_per_second": round(rows / device),
            "batch_rows_per_second": round(rows / batches), "source_rows_per_second": round(rows / wall)}
