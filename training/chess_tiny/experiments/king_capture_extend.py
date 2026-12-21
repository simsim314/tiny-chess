"""Append two rollout shards to a completed king-capture dataset."""

from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from multiprocessing import get_context
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from . import king_capture_dataset as dataset
from ..king_capture import KingCapture


SHARDS_TO_ADD = 2
ROLLOUT_FRACTION = 0.50


def sample_source(path, index, plan, seed):
    import pyarrow.parquet as pq

    with dataset._DISK_LOCK, pq.ParquetFile(path, pre_buffer=True) as parquet:
        rows = parquet.metadata.num_rows
        fens = parquet.read(columns=["fen"], use_threads=False)
    fens = fens.combine_chunks()
    original = Random(plan["seed"] + index)
    used = set(original.sample(range(rows), round(rows * plan["rollout_rate"])))
    rng = Random(seed + index)
    roots = np.array(sorted(row for row in rng.sample(range(rows), round(rows * ROLLOUT_FRACTION))
                            if row not in used), dtype=np.int32)
    first_row = first_root = 0
    added = []
    for batch in fens.to_batches(max_chunksize=dataset.BATCH_SIZE):
        end = first_row + batch.num_rows
        last_root = roots.searchsorted(end)
        if last_root > first_root:
            positions, _, _ = dataset._CODEC.rollouts(batch.column(0), roots[first_root:last_root] - first_row,
                                                      rng.getrandbits(64), plan["miss_per_mille"], pack_moves=False)
            added.extend(positions)
        first_row, first_root = end, last_root
    return added


def read_fens(path):
    import pyarrow as pa

    with pa.CompressedInputStream(str(path), "zstd") as stream:
        return stream.read().splitlines()


def write_pair(staging, number, fens, library, level):
    import pyarrow as pa

    fen_path = staging / f"variant-{number:02d}.fens.txt.zst"
    moves_path = staging / f"variant-{number:02d}.moves.zst"
    codec = dataset.MoveCodec(library)
    with dataset.compressed(fen_path, level) as fen_out, dataset.compressed(moves_path, level) as move_out:
        move_out.write(dataset.HEADER.pack(dataset.MAGIC, len(fens)))
        for first in range(0, len(fens), dataset.BATCH_SIZE):
            lines = fens[first:first + dataset.BATCH_SIZE]
            fen_out.write(b"\n".join(lines) + b"\n")
            bits, _ = codec.pack(pa.array(lines, type=pa.string()))
            dataset.write_block(move_out, len(lines), bits)

    if read_fens(fen_path) != fens:
        raise ValueError(f"Saved FEN lines changed in {fen_path.name}.")
    generator = KingCapture(library)
    first = move_ids = capture_rows = terminal = 0
    for offsets, moves in dataset.yield_move_lists(moves_path, codec):
        end = first + len(offsets) - 1
        lines = fens[first:end]
        expected_offsets, expected_moves, captures = generator.labels(pa.array(lines, type=pa.string()))
        np.testing.assert_array_equal(offsets, expected_offsets)
        np.testing.assert_array_equal(moves, expected_moves)
        capture_rows += int(captures.sum())
        move_ids += len(moves)
        for fen, count in zip(lines, np.diff(offsets), strict=True):
            if count == 0:
                pieces = fen.partition(b" ")[0]
                terminal += b"k" not in pieces or b"K" not in pieces
        first = end
    if first != len(fens):
        raise ValueError(f"FEN and move row counts differ in shard {number}.")
    return {"fens": fen_path.name, "moves": moves_path.name,
            "fen_bytes": fen_path.stat().st_size, "move_bytes": moves_path.stat().st_size,
            "rows": first, "move_ids": move_ids, "king_capture_available": capture_rows,
            "terminal_captures": terminal}


def collect(args, manifest, library, seed, target):
    plan = manifest["plan"]
    entries = plan["source_shards"]
    indices = Random(seed).sample(range(len(entries)), len(entries))
    prior = args.output / "variants"
    seen = set()
    for shard in manifest["variants"]:
        fens = read_fens(prior / shard["fens"])
        if len(fens) != shard["rows"]:
            raise ValueError(f"Wrong row count in {shard['fens']}.")
        seen.update(fens)

    def publish(rows):
        summary = manifest["summary"]
        dataset.atomic_json(args.output / "progress.json", {
            **summary, "status": "extending", "extension_rows": rows, "extension_target": target,
            "variant_rows": summary["variant_rows"] + rows,
        })

    context = get_context("spawn")
    added, sources = [], []
    publish(0)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=dataset.init_worker,
                             initargs=(library, context.Lock())) as pool:
        for start in range(0, len(indices), args.workers):
            jobs = []
            for index in indices[start:start + args.workers]:
                entry = entries[index]
                path = args.data / entry["name"]
                if path.stat().st_size != entry["bytes"]:
                    raise ValueError(f"Source shard differs from the download manifest: {path}.")
                jobs.append((path.name, pool.submit(sample_source, path, index, plan, seed)))
            for name, job in jobs:
                sources.append(name)
                for fen in job.result():
                    if fen not in seen:
                        seen.add(fen)
                        added.append(fen)
                        if len(added) == target:
                            break
                publish(len(added))
                if len(added) == target:
                    return added, sources
    raise ValueError(f"Collected {len(added):,} distinct additional FENs, below {target:,} requested.")


def extend(args):
    if args.workers <= 0 or args.first_shard <= 0:
        raise ValueError("Use positive worker and starting shard counts.")
    path = args.output / "manifest.json"
    with (args.output / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads(path.read_text())
        batches = manifest.setdefault("variant_extensions", [])
        for batch in batches:
            if batch["first_shard"] == args.first_shard:
                dataset.atomic_json(args.output / "progress.json", manifest["summary"])
                return batch
        if len(manifest["variants"]) != args.first_shard:
            raise ValueError(f"Expected {args.first_shard} existing variant shards.")
        staging = args.output / f".extend-{args.first_shard:02d}"
        staging.mkdir(exist_ok=True)
        pending = staging / "pending.json"
        if pending.exists():
            batch = json.loads(pending.read_text())
        else:
            plan = manifest["plan"]
            per_shard = round(manifest["summary"]["variant_rows"] / args.first_shard)
            seed = plan["seed"] + 1_000_003 * args.first_shard
            try:
                with TemporaryDirectory() as directory:
                    library = Path(directory) / "king_capture_dataset.so"
                    dataset.build_codec(library)
                    fens, sources = collect(args, manifest, library, seed, per_shard * SHARDS_TO_ADD)
                    pairs = [write_pair(staging, args.first_shard + i, fens[i * per_shard:(i + 1) * per_shard],
                                        library, plan["level"]) for i in range(SHARDS_TO_ADD)]
                batch = {"first_shard": args.first_shard, "seed": seed, "rollout_fraction": ROLLOUT_FRACTION,
                         "sources": sources, "variants": pairs}
                dataset.atomic_json(pending, batch)
            except BaseException:
                dataset.atomic_json(args.output / "progress.json", manifest["summary"])
                raise

        extra = batch["variants"]
        for shard in extra:
            for field in ("fens", "moves"):
                source, target = staging / shard[field], args.output / "variants" / shard[field]
                if source.exists():
                    if target.exists():
                        raise FileExistsError(target)
                    source.rename(target)
                size_key = "fen_bytes" if field == "fens" else "move_bytes"
                if target.stat().st_size != shard[size_key]:
                    raise ValueError(f"Unexpected file size for {target}.")
        manifest["variants"].extend(extra)
        batches.append(batch)
        summary = manifest["summary"]
        summary["variant_shards"] = len(manifest["variants"])
        summary["variant_rows"] = sum(shard["rows"] for shard in manifest["variants"])
        summary["variant_bytes"] = sum(shard["fen_bytes"] + shard["move_bytes"] for shard in manifest["variants"])
        dataset.atomic_json(path, manifest)
        dataset.atomic_json(args.output / "progress.json", summary)
        pending.unlink()
        staging.rmdir()
        return batch
