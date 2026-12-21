"""Build row-aligned king-capture labels and a separate set of variant positions."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import ctypes as ct
import fcntl
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from ..king_capture import BATCH_SIZE, MAX_MOVES, compile_generator


MAGIC = b"KCMOV12\x01"
HEADER = struct.Struct("<8sQ")
BLOCK = struct.Struct("<II")
FEN_WIDTH = 128
EXTRA_STATS = ("rows", "move_ids", "king_capture_available", "missed_captures",
               "adjacent_kings", "terminal_captures", "after_missed_capture")


class MoveCodec:
    def __init__(self, path):
        library = ct.CDLL(str(path))
        ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
        self.pack_fens = library.kc_pack_fens
        self.pack_fens.argtypes = [ptr, ptr, integer, ptr, size, ptr]
        self.pack_fens.restype = ct.c_int64
        self.pack_rollouts = library.kc_pack_rollouts
        self.pack_rollouts.argtypes = [ptr, ptr, ptr, integer, ct.c_uint64, ct.c_uint, ptr, ptr, size, ptr]
        self.pack_rollouts.restype = ct.c_int64
        self.unpack_moves = library.kc_unpack_moves
        self.unpack_moves.argtypes = [ct.c_char_p, size, integer, ptr, ptr, size]
        self.unpack_moves.restype = integer

    @staticmethod
    def arrow_buffer(fens):
        if fens.null_count:
            raise ValueError("The source shard contains a null FEN.")
        _, offsets, data = fens.buffers()
        if not data or not data.size:
            raise ValueError("The source shard contains an empty FEN column.")
        return offsets.address + fens.offset * 4, data.address

    def pack(self, fens):
        buffers = self.arrow_buffer(fens)
        output = np.empty(len(fens) * 96, dtype=np.uint8)
        stats = np.zeros(3, dtype=np.uint64)
        while True:
            size = self.pack_fens(*buffers, len(fens), output.ctypes.data, len(output), stats.ctypes.data)
            if size < 0:
                bad = -size - 1
                raise ValueError(f"Invalid FEN at batch row {bad}: {fens[bad].as_py()!r}")
            if size <= len(output):
                return memoryview(output[:size]), tuple(int(value) for value in stats)
            output = np.empty(size, dtype=np.uint8)

    def rollouts(self, fens, roots, seed, miss_per_mille, *, pack_moves=True):
        max_rows = len(roots) * 3
        generated_fens = np.zeros(max_rows, dtype=f"S{FEN_WIDTH}")
        capacity = (max_rows * (12 * MAX_MOVES + 18) + 7) // 8 if pack_moves else 0
        output = np.empty(capacity, dtype=np.uint8)
        stats = np.zeros(len(EXTRA_STATS), dtype=np.uint64)
        size = self.pack_rollouts(*self.arrow_buffer(fens), roots.ctypes.data, len(roots), seed,
                                  miss_per_mille, generated_fens.ctypes.data, output.ctypes.data if pack_moves else None,
                                  len(output), stats.ctypes.data)
        if size < 0 or size > len(output) or stats[0] > max_rows:
            raise RuntimeError("Could not encode variant rollout positions.")
        return (generated_fens[:int(stats[0])].tolist(), memoryview(output[:size]),
                dict(zip(EXTRA_STATS, map(int, stats), strict=True)))

    def unpack(self, rows, payload):
        offsets = np.empty(rows + 1, dtype=np.int32)
        moves = np.empty(len(payload) * 8 // 12, dtype=np.uint16)
        if not self.unpack_moves(payload, len(payload), rows, offsets.ctypes.data, moves.ctypes.data, len(moves)):
            raise ValueError("Invalid packed move-list block.")
        return offsets, moves[:offsets[-1]]


def build_codec(path):
    compile_generator(path, Path(__file__).with_suffix(".c"))


@contextmanager
def compressed(path, level):
    partial = path.with_suffix(path.suffix + ".part")
    with partial.open("wb") as output:
        with subprocess.Popen(["zstd", "-q", f"-{level}", "--single-thread", "--check", "-c"],
                              stdin=subprocess.PIPE, stdout=output) as process:
            try:
                with process.stdin as stream:
                    yield stream
            except BaseException:
                process.terminate()
                raise
            if process.wait():
                raise RuntimeError(f"zstd failed while writing {path}.")
    partial.replace(path)


def write_block(stream, rows, payload):
    stream.write(BLOCK.pack(rows, len(payload)))
    stream.write(payload)


def yield_move_lists(path, codec):
    """Yield (offsets, uint16 move IDs) by block, preserving original row order."""
    import pyarrow as pa

    with pa.CompressedInputStream(str(path), "zstd") as stream:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"Truncated move-list header in {path}.")
        magic, remaining = HEADER.unpack(header)
        if magic != MAGIC:
            raise ValueError(f"Unknown move-list format in {path}.")
        while remaining:
            record = stream.read(BLOCK.size)
            if len(record) != BLOCK.size:
                raise ValueError(f"Truncated block header in {path}.")
            rows, length = BLOCK.unpack(record)
            row_limit = min(remaining, 3 * BATCH_SIZE)
            if not 0 < rows <= row_limit or not (rows * 6 + 7) // 8 <= length <= (rows * (12 * MAX_MOVES + 18) + 7) // 8:
                raise ValueError(f"Invalid block dimensions in {path}.")
            payload = stream.read(length)
            if len(payload) != length:
                raise ValueError(f"Truncated move-list block in {path}.")
            yield codec.unpack(rows, payload)
            remaining -= rows
        if stream.read(1):
            raise ValueError(f"Extra records in {path}.")


def atomic_json(path, value):
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


_CODEC = None
_DISK_LOCK = None


def init_worker(library, disk_lock):
    global _CODEC, _DISK_LOCK
    _CODEC = MoveCodec(library)
    _DISK_LOCK = disk_lock


def build_source(source, destination, stage, level, rollout_rate, seed, miss_per_mille):
    import pyarrow.parquet as pq

    with _DISK_LOCK:
        source_size = source.stat().st_size
        with pq.ParquetFile(source, pre_buffer=True) as parquet:
            rows = parquet.metadata.num_rows
            fens = parquet.read(columns=["fen"], use_threads=False)
    fens = fens.combine_chunks()
    with TemporaryDirectory() as scratch:
        return encode_source(fens, rows, source, source_size, destination, stage, Path(scratch), level,
                             rollout_rate, seed, miss_per_mille)


def encode_source(table, rows, source, source_size, destination, stage, scratch, level,
                  rollout_rate, seed, miss_per_mille):
    import pyarrow as pa

    rng = Random(seed)
    roots = np.array(sorted(rng.sample(range(rows), round(rows * rollout_rate))), dtype=np.int32)
    root_start = 0
    first, move_ids, extended, longest = 0, 0, 0, 0
    stats = dict.fromkeys(EXTRA_STATS, 0)
    fen_path, move_path = scratch / f"{source.stem}.fens", scratch / f"{source.stem}.blocks"
    local_destination = scratch / destination.name
    with fen_path.open("wb") as variant_fens, move_path.open("wb") as variant_moves, compressed(local_destination, level) as out:
        out.write(HEADER.pack(MAGIC, rows))
        for batch in table.to_batches(max_chunksize=BATCH_SIZE):
            fens = batch.column(0)
            if not pa.types.is_string(fens.type):
                fens = fens.cast(pa.string())
            payload, (moves, escaped, maximum) = _CODEC.pack(fens)
            write_block(out, len(fens), payload)
            move_ids += moves
            extended += escaped
            longest = max(longest, maximum)
            end = first + len(fens)
            root_end = roots.searchsorted(end)
            if root_end > root_start:
                positions, bits, counts = _CODEC.rollouts(fens, roots[root_start:root_end] - first,
                                                         rng.getrandbits(64), miss_per_mille)
                if positions:
                    variant_fens.write(b"\n".join(positions) + b"\n")
                    write_block(variant_moves, len(positions), bits)
                    for key, value in counts.items():
                        stats[key] += value
            first, root_start = end, root_end
    if first != rows or source.stat().st_size != source_size:
        raise RuntimeError(f"Source row count or size changed for {source}.")
    result = {"source": source.name, "file": destination.name, "bytes": local_destination.stat().st_size,
              "rows": rows, "move_ids": move_ids, "extended_counts": extended, "max_moves": longest,
              "sampled_roots": len(roots), "variants": stats}
    # Read and write each HDD shard in bursts. CPU packing and compression overlap this I/O.
    with _DISK_LOCK:
        (stage / f"{source.stem}.json").unlink(missing_ok=True)
        for finished, target in ((local_destination, destination), (fen_path, stage / fen_path.name),
                                 (move_path, stage / move_path.name)):
            partial = target.with_suffix(target.suffix + ".part")
            shutil.copyfile(finished, partial)
            partial.replace(target)
        atomic_json(stage / f"{source.stem}.json", result)
    return result


def finalize_variants(destination, stage, sources, count, level):
    result = []
    count = min(count, len(sources))
    for number in range(count):
        first = number * len(sources) // count
        end = (number + 1) * len(sources) // count
        group = sources[first:end]
        stats = {key: sum(shard["variants"][key] for shard in group) for key in EXTRA_STATS}
        fens = destination / f"variant-{number:02d}.fens.txt.zst"
        moves = destination / f"variant-{number:02d}.moves.zst"
        with compressed(fens, level) as fen_out, compressed(moves, level) as move_out:
            move_out.write(HEADER.pack(MAGIC, stats["rows"]))
            for shard in group:
                stem = Path(shard["source"]).stem
                with (stage / f"{stem}.fens").open("rb") as src:
                    shutil.copyfileobj(src, fen_out)
                with (stage / f"{stem}.blocks").open("rb") as src:
                    shutil.copyfileobj(src, move_out)
        result.append({"fens": fens.name, "fen_bytes": fens.stat().st_size,
                       "moves": moves.name, "move_bytes": moves.stat().st_size, **stats})
    return result


def generate(args):
    if min(args.workers, args.extra_shards, args.level) <= 0 or args.level > 19:
        raise ValueError("Use positive worker and shard counts and a Zstandard level from 1 to 19.")
    if not 0 <= args.rollout_rate <= 1 or not 0 <= args.miss_rate <= 1:
        raise ValueError("Rollout and miss rates must be between zero and one.")
    if not shutil.which("zstd"):
        raise RuntimeError("The zstd CLI is required.")
    source_manifest = json.loads((args.data / "download-manifest.json").read_text())
    entries = [{key: item[key] for key in ("name", "bytes", "sha256")} for item in source_manifest["shards"]]
    if not entries or len({Path(item["name"]).stem for item in entries}) != len(entries):
        raise ValueError("Expected a manifest of distinct source shards.")
    sources = [args.data / item["name"] for item in entries]
    if any(path.stat().st_size != item["bytes"] for path, item in zip(sources, entries, strict=True)):
        raise ValueError("One or more source shards differ from the downloaded manifest.")
    plan = {"format": MAGIC.hex(), "dataset": source_manifest["dataset"], "split": source_manifest["split"],
            "source_shards": entries, "extra_shards": args.extra_shards, "level": args.level,
            "rollout_rate": args.rollout_rate, "miss_per_mille": round(args.miss_rate * 1000), "seed": args.seed}

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return generate_locked(args, sources, plan)


def generate_locked(args, sources, plan):
    plan_path, manifest_path = (args.output / name for name in ("plan.json", "manifest.json"))
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"Generation options or source manifest changed for {args.output}.")
    else:
        if any(path.name != ".generation.lock" for path in args.output.iterdir()):
            raise FileExistsError(f"Choose an empty output directory: {args.output}.")
        atomic_json(plan_path, plan)
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())["summary"]

    moves, variants, stage = (args.output / name for name in ("moves", "variants", ".staging"))
    for path in (moves, variants, stage):
        path.mkdir(exist_ok=True)
    reports = {}
    pending = []
    for index, source in enumerate(sources):
        target = moves / f"{source.stem}.moves.zst"
        record = stage / f"{source.stem}.json"
        if record.exists() and target.exists() and all((stage / f"{source.stem}.{suffix}").exists()
                                                        for suffix in ("fens", "blocks")):
            report = json.loads(record.read_text())
            if report["bytes"] == target.stat().st_size:
                reports[source.name] = report
                continue
        pending.append((index, source, target))

    started = time.monotonic()
    reused = len(reports)

    def publish(status, extra=()):
        values = list(reports.values())
        summary = {"status": status, "shards": len(values), "total_shards": len(sources),
                   "rows": sum(item["rows"] for item in values), "move_ids": sum(item["move_ids"] for item in values),
                   "move_bytes": sum(item["bytes"] for item in values),
                   "extended_counts": sum(item["extended_counts"] for item in values),
                   "max_moves": max((item["max_moves"] for item in values), default=0),
                   "variant_rows": sum(item["variants"]["rows"] for item in values),
                   "variant_shards": len(extra), "variant_bytes": sum(item["fen_bytes"] + item["move_bytes"] for item in extra),
                   "elapsed_seconds": round(time.monotonic() - started, 1), "reused_shards": reused}
        atomic_json(args.output / "progress.json", summary)
        return summary

    publish("generating")
    if pending:
        with TemporaryDirectory() as directory:
            library = Path(directory) / "king_capture_dataset.so"
            build_codec(library)
            context = get_context("spawn")
            pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                                       initializer=init_worker, initargs=(library, context.Lock()))
            try:
                jobs = [pool.submit(build_source, src, target, stage, args.level, args.rollout_rate,
                                    args.seed + index, plan["miss_per_mille"]) for index, src, target in pending]
                for job in as_completed(jobs):
                    report = job.result()
                    reports[report["source"]] = report
                    if len(reports) % 4 == 0 or len(reports) == len(sources):
                        publish("generating")
            finally:
                pool.shutdown(cancel_futures=True)

    publish("finalizing")
    ordered = [reports[source.name] for source in sources]
    extra = finalize_variants(variants, stage, ordered, args.extra_shards, args.level)
    summary = publish("completed", extra)
    atomic_json(manifest_path, {"plan": plan, "summary": summary, "moves": ordered, "variants": extra})
    shutil.rmtree(stage)
    return summary
