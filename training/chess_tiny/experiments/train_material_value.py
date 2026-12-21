"""Train a material specialist on single-position win scores."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from ..king_capture import compile_generator
from ..dashboard import read_json
from ..monitor import Monitor, write_json
from ..permissive_policy import cosine_auxiliary_lr
from ..selfplay import stopping_signals
from ..train import atomic_checkpoint, trim_history
from ..value_delta import BinnedPieceValueEvaluator, CHECKPOINT_SECONDS
from ..value_play import (MATERIAL_FIELDS, MAX_RULE_TESTS, PIECE_BY_TOKEN, MaterialRules, cluster_name,
                         cluster_order)


# Shards read ahead, each on its own thread (Arrow decoding and the C encoder release the GIL).
PREFETCH_SHARDS = 4
READ_THREADS = PREFETCH_SHARDS
REPLAY_WINDOW = 32


def best_move_scores(moves, scores):
    offsets = moves.offsets.to_numpy()
    if moves.null_count or scores.null_count or not np.array_equal(np.diff(offsets), np.diff(scores.offsets.to_numpy())):
        raise ValueError("Expected one score for each move.")
    starts = offsets[:-1] - offsets[0]
    nonempty = np.diff(offsets) != 0
    moves = moves.flatten()
    values = scores.flatten().to_numpy()
    if moves.null_count or not np.all((0 <= values) & (values <= 1)):
        raise ValueError("Move scores must be between zero and one.")
    queen_only = pc.or_(pc.equal(pc.utf8_length(moves), 4), pc.ends_with(moves, "q")).to_numpy(zero_copy_only=False)
    result = np.full(len(starts), -1, dtype=np.float32)
    if nonempty.any():
        result[nonempty] = np.maximum.reduceat(np.where(queen_only, values, -1), starts[nonempty])
    return result


class MaterialInput:
    def __init__(self, library, rules, cluster, index_directory=None):
        tests = rules.rules[cluster]
        if not 1 <= len(tests) <= MAX_RULE_TESTS:
            raise ValueError(f"Expected one to {MAX_RULE_TESTS} tests in the material rule.")
        library = ct.CDLL(str(library))
        pointer = ct.c_void_p
        self.select = library.value_material_rows
        self.select.argtypes = [pointer, pointer, ct.c_int, pointer, pointer, pointer, ct.c_int, pointer]
        self.select.restype = ct.c_int
        self.encode = library.value_score_positions
        self.encode.argtypes = [pointer, pointer, ct.c_int, pointer, pointer]
        self.encode.restype = ct.c_int
        self.weights = np.zeros((len(tests), 256), dtype=np.int32)
        letters = list(b"PNBRQKpnbrqk")
        self.lower = np.empty(len(tests), dtype=np.int32)
        self.upper = np.empty_like(self.lower)
        self.index_directory = index_directory
        for i, (feature, low, high) in enumerate(tests):
            self.weights[i, letters] = rules.features[feature]
            self.lower[i] = np.iinfo(np.int32).min if low is None else low
            self.upper[i] = np.iinfo(np.int32).max if high is None else high

    @staticmethod
    def buffers(fens):
        if fens.null_count or not pa.types.is_string(fens.type):
            raise ValueError("The FEN column must contain non-null UTF-8 strings.")
        _, offsets, data = fens.buffers()
        return offsets.address + 4 * fens.offset, data.address

    def matching_rows(self, fens):
        selected = np.empty(len(fens), dtype=np.int32)
        if not len(fens):
            return selected
        count = self.select(*self.buffers(fens), len(fens), self.weights.ctypes.data, self.lower.ctypes.data,
                            self.upper.ctypes.data, len(self.lower), selected.ctypes.data)
        return selected[:count]

    def encode_scores(self, fens, scores):
        tokens = np.empty((len(fens), 65), dtype=np.uint8)
        if not len(fens):
            return tokens, scores
        result = self.encode(*self.buffers(fens), len(fens), tokens.ctypes.data, scores.ctypes.data)
        if result < 0:
            raise ValueError(f"Invalid training FEN: {fens[-result - 1].as_py()}")
        known = scores >= 0
        return tokens[known], scores[known]

    def shard_indices(self, path, fens):
        if self.index_directory is None:
            return self.matching_rows(fens)
        cache = self.index_directory / f"{path.name}.npz"
        stat = path.stat()
        revision = np.asarray([stat.st_size, stat.st_mtime_ns], dtype=np.int64)
        if cache.is_file():
            try:
                with np.load(cache, allow_pickle=False) as saved:
                    if np.array_equal(saved["revision"], revision):
                        return saved["indices"]
            except (OSError, ValueError, KeyError):
                pass
        indices = self.matching_rows(fens)
        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, revision=revision, indices=indices)
        temporary.replace(cache)
        return indices

    def shard(self, source):
        path, variant = source
        if not variant:
            with pq.ParquetFile(path) as parquet:
                fens = parquet.read(columns=["fen"])["fen"].combine_chunks()
                indices = self.shard_indices(path, fens)
                if not len(indices):
                    return np.empty((0, 65), dtype=np.uint8), np.empty(0, dtype=np.float32)
                sizes = np.array([parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)])
                starts = np.r_[0, sizes.cumsum()]
                groups = np.searchsorted(starts[1:], indices, side="right")
                labels = []
                # One row group at a time keeps several reader threads within a small memory budget.
                for group in np.unique(groups):
                    table = parquet.read_row_group(int(group), columns=["moves", "p_win"])
                    table = table.take(indices[groups == group] - starts[group])
                    labels.append(best_move_scores(table["moves"].combine_chunks(), table["p_win"].combine_chunks()))
            return self.encode_scores(fens.take(indices), np.concatenate(labels))

        batches = []
        carry = b""
        with pa.CompressedInputStream(str(path), "zstd") as stream:
            while block := stream.read(4 << 20):
                complete, _, carry = (carry + block).rpartition(b"\n")
                if complete:
                    batches.append(self.variant_scores(complete.splitlines()))
        if carry:
            batches.append(self.variant_scores([carry]))
        if not batches:
            return np.empty((0, 65), dtype=np.uint8), np.empty(0, dtype=np.float32)
        return tuple(np.concatenate(values) for values in zip(*batches, strict=True))

    def variant_scores(self, lines):
        fens = pa.array(lines, type=pa.string())
        matched = fens.take(self.matching_rows(fens))
        return self.encode_scores(matched, np.full(len(matched), -1, dtype=np.float32))


def rule_tests(rules, cluster):
    """A cluster's tests as (feature weights over MATERIAL_FIELDS, min, max)."""
    return [(rules.features[feature].tolist(), low, high) for feature, low, high in rules.rules[cluster]]


def extract_cluster_cache(args):
    """Write every scored position of one cluster to a reusable cache directory.

    tokens.u8 holds (positions, 65) encoded boards and scores.f32 their win
    scores, appended shard by shard so memory stays small. A cluster whose
    tests include all of the cache's tests (e.g. a split half) can then train
    from the cache instead of scanning every shard.
    """
    rules = MaterialRules(args.rules)
    if args.cluster not in rules.rules:
        raise ValueError(f"Unknown material cluster {args.cluster}.")
    sources = sources_for(args)
    args.output.mkdir(parents=True, exist_ok=True)
    meta_path = args.output / "meta.json"
    meta_path.unlink(missing_ok=True)  # Marks the cache incomplete until the last shard is written.
    monitor = Monitor(args.output)
    monitor.update({"status": "extracting", "pid": os.getpid(), "cluster": args.cluster, "sources_total": len(sources)})
    positions = 0
    started = time.monotonic()
    with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=READ_THREADS) as pool, \
            (args.output / "tokens.u8").open("wb") as tokens_file, (args.output / "scores.f32").open("wb") as scores_file:
        library = Path(folder) / "material.so"
        compile_generator(library, Path(__file__).parent.parent / "value_delta.c")
        decoder = MaterialInput(library, rules, args.cluster, args.index_directory)
        pending = deque(pool.submit(decoder.shard, source) for source in sources[:PREFETCH_SHARDS])
        for index in range(len(sources)):
            tokens, scores = pending.popleft().result()
            if index + PREFETCH_SHARDS < len(sources):
                pending.append(pool.submit(decoder.shard, sources[index + PREFETCH_SHARDS]))
            tokens_file.write(np.ascontiguousarray(tokens, dtype=np.uint8).tobytes())
            scores_file.write(np.ascontiguousarray(scores, dtype=np.float32).tobytes())
            positions += len(scores)
            monitor.update({"sources_done": index + 1, "positions": positions, "active_file": sources[index][0].name,
                            "sources_per_minute": 60 * (index + 1) / max(time.monotonic() - started, 1e-6)})
    meta = {"cluster": args.cluster, "rule": rules.descriptions[args.cluster], "tests": rule_tests(rules, args.cluster),
            "fields": list(MATERIAL_FIELDS), "positions": positions, "position_width": 65,
            "dataset": str(args.data.resolve()), "variants": str(args.variants.resolve()) if args.variants else None,
            "data_sources": len(sources), "rules": str(args.rules.resolve())}
    write_json(meta_path, meta)
    monitor.update({"status": "completed", "positions": positions})
    return meta


CACHE_PROCESSES = 4
_cache_worker = {}


def _variant_blocks(path):
    """FEN blocks of a king-capture variant file (a path or an in-memory buffer), with unknown (-1) scores."""
    carry = b""
    with pa.CompressedInputStream(path if isinstance(path, pa.NativeFile) else str(path), "zstd") as stream:
        while block := stream.read(4 << 20):
            complete, _, carry = (carry + block).rpartition(b"\n")
            if complete:
                lines = complete.splitlines()
                yield pa.array(lines, type=pa.string()), np.full(len(lines), -1, dtype=np.float32)
    if carry:
        yield pa.array([carry], type=pa.string()), np.full(1, -1, dtype=np.float32)


def _read_whole(path, lock):
    """The whole file in one sequential read, one process at a time.

    The data drive is a spinning USB disk: several processes reading small
    Parquet pieces of different files make the head seek constantly, so reads
    are serialized and the decoding happens afterwards, in parallel, from memory.
    """
    if lock is None:
        return path
    with lock:
        return pa.BufferReader(Path(path).read_bytes())


def _source_batches(source, lock=None):
    """(FENs, best-move scores) in small batches; variant files carry unknown (-1) scores."""
    path, variant = source
    data = _read_whole(path, lock)
    if variant:
        yield from _variant_blocks(data)
        return
    with pq.ParquetFile(data) as parquet:
        # Small batches keep each worker's memory small.
        for batch in parquet.iter_batches(batch_size=32768, columns=["fen", "moves", "p_win"]):
            yield batch["fen"], best_move_scores(batch["moves"], batch["p_win"])


_scan_worker = {}


def _ignore_stop_signals():
    """Leave SIGTERM/SIGINT to the trainer, which saves a checkpoint and then shuts the workers down."""
    import signal

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _start_scan_worker(library, rules_path, cluster, lock=None, cache_rules=None):
    _ignore_stop_signals()
    _scan_worker["decoder"] = MaterialInput(library, MaterialRules(Path(rules_path)), cluster)
    _scan_worker["lock"] = lock
    _scan_worker["cache"] = None
    if cache_rules is not None:
        rules = MaterialRules(Path(cache_rules))
        _scan_worker["cache"] = {key: MaterialInput(library, rules, key) for key in sorted(rules.rules, key=cluster_order)}


def _encode_rows(decoder, fens, scores, tokens_out, scores_out):
    rows = decoder.matching_rows(fens)
    if len(rows):
        encoded, known = decoder.encode_scores(fens.take(rows), scores[rows].copy())
        tokens_out.append(encoded)
        scores_out.append(known)


def _scan_source(source):
    """One source's positions for the training cluster, encoded in a read-ahead worker process.

    Identical to MaterialInput.shard: rows keep their order and the same scores.
    When caching, also returns the same source encoded for every cache cluster.
    """
    decoder, cache = _scan_worker["decoder"], _scan_worker["cache"]
    tokens, scores = [np.empty((0, 65), dtype=np.uint8)], [np.empty(0, dtype=np.float32)]
    parts = {key: ([], []) for key in cache} if cache else None
    for fens, best in _source_batches(source, _scan_worker["lock"]):
        _encode_rows(decoder, fens, best, tokens, scores)
        for key, cached in (cache or {}).items():
            _encode_rows(cached, fens, best, *parts[key])
    if parts is not None:
        parts = {key: (np.concatenate(t), np.concatenate(v)) for key, (t, v) in parts.items() if t}
    return np.concatenate(tokens), np.concatenate(scores), parts


class ClusterCacheWriter:
    """Writes per-cluster caches (tokens.u8, scores.f32, meta.json) source by source.

    meta.json, which makes a cache usable, is written only once every source
    has been added; an interrupted pass leaves the caches marked incomplete.
    """

    def __init__(self, output, rules_path, args, sources):
        self.output, self.rules_path, self.args, self.sources = Path(output), Path(rules_path), args, sources
        self.rules = MaterialRules(self.rules_path)
        self.keys = sorted(self.rules.rules, key=cluster_order)
        self.output.mkdir(parents=True, exist_ok=True)
        self.monitor = Monitor(self.output)
        self.monitor.update({"status": "writing", "pid": os.getpid(), "clusters": len(self.keys),
                             "sources_total": sources, "sources_done": 0})
        self.counts = dict.fromkeys(self.keys, 0)
        self.done = 0
        self.files = {}
        for key in self.keys:
            folder = self.output / cluster_name(key)
            folder.mkdir(exist_ok=True)
            (folder / "meta.json").unlink(missing_ok=True)
            self.files[key] = ((folder / "tokens.u8").open("wb"), (folder / "scores.f32").open("wb"))

    @staticmethod
    def complete(output):
        return read_json(Path(output) / "progress.json", {}).get("status") == "completed"

    def add(self, parts, name):
        for key, (tokens, scores) in parts.items():
            self.files[key][0].write(np.ascontiguousarray(tokens, dtype=np.uint8).tobytes())
            self.files[key][1].write(np.ascontiguousarray(scores, dtype=np.float32).tobytes())
            self.counts[key] += len(scores)
        self.done += 1
        self.monitor.update({"sources_done": self.done, "positions": sum(self.counts.values()), "active_file": name})

    def close(self):
        for handles in self.files.values():
            for handle in handles:
                handle.close()
        self.files = {}

    def finish(self):
        self.close()
        if self.done != self.sources:
            self.monitor.update({"status": "incomplete"})
            return False
        args = self.args
        for key in self.keys:
            write_json(self.output / cluster_name(key) / "meta.json", {
                "cluster": key, "rule": self.rules.descriptions[key], "tests": rule_tests(self.rules, key),
                "fields": list(MATERIAL_FIELDS), "positions": self.counts[key], "position_width": 65,
                "dataset": str(args.data.resolve()), "variants": str(args.variants.resolve()) if args.variants else None,
                "data_sources": self.sources, "rules": str(self.rules_path.resolve())})
        self.monitor.update({"status": "completed", "positions": sum(self.counts.values()),
                             "cluster_positions": {str(key): count for key, count in self.counts.items()}})
        return True


def read_ahead_pool(library, rules_path, cluster, cache_rules=None):
    """READ_THREADS worker processes started from a clean server process.

    The trainer has already initialized CUDA, which must not be forked; the
    forkserver's workers never inherit it.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["chess_tiny.experiments.forkserver_signals", "chess_tiny.experiments.train_material_value"])
    return ProcessPoolExecutor(READ_THREADS, mp_context=context, initializer=_start_scan_worker,
                               initargs=(str(library), str(rules_path), cluster, context.Lock(),
                                         None if cache_rules is None else str(cache_rules)))


def _start_cache_worker(library, rules_path, lock=None):
    _ignore_stop_signals()
    _cache_worker["lock"] = lock
    rules = MaterialRules(Path(rules_path))
    _cache_worker["decoders"] = {key: MaterialInput(library, rules, key)
                                 for key in sorted(rules.rules, key=cluster_order)}


def _cache_source(source):
    """Encoded positions of every cluster in one source, computed in a worker process."""
    parts = {key: ([], []) for key in _cache_worker["decoders"]}

    def add(fens, scores):
        for key, decoder in _cache_worker["decoders"].items():
            rows = decoder.matching_rows(fens)
            if len(rows):
                tokens, known = decoder.encode_scores(fens.take(rows), scores[rows].copy())
                parts[key][0].append(tokens)
                parts[key][1].append(known)

    for fens, scores in _source_batches(source, _cache_worker.get("lock")):
        add(fens, scores)
    return {key: (np.concatenate(tokens), np.concatenate(scores)) for key, (tokens, scores) in parts.items() if tokens}


def extract_all_cluster_caches(args):
    """One pass over every source, writing each cluster's positions to <output>/cluster-<id>.

    The disk reads each shard once whatever the number of clusters, so caching
    all of them costs about the same as caching one. CACHE_PROCESSES worker
    processes each read and encode a whole shard; the main process writes the
    results in source order. Each cluster directory has the same layout and
    meta.json as extract_cluster_cache, so any split half can then train from
    its parent's cache.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    rules = MaterialRules(args.rules)
    keys = sorted(rules.rules, key=cluster_order)
    sources = sources_for(args)
    args.output.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(args.output)
    monitor.update({"status": "extracting", "pid": os.getpid(), "clusters": len(keys), "sources_total": len(sources),
                    "processes": CACHE_PROCESSES})
    counts = dict.fromkeys(keys, 0)
    started = time.monotonic()
    with ExitStack() as stack:
        library = Path(stack.enter_context(TemporaryDirectory())) / "material.so"
        compile_generator(library, Path(__file__).parent.parent / "value_delta.c")
        files = {}
        for key in keys:
            folder = args.output / cluster_name(key)
            folder.mkdir(exist_ok=True)
            (folder / "meta.json").unlink(missing_ok=True)  # Incomplete until the pass ends.
            files[key] = (stack.enter_context((folder / "tokens.u8").open("wb")),
                          stack.enter_context((folder / "scores.f32").open("wb")))
        # Forked workers share the already-imported libraries instead of importing them again.
        context = multiprocessing.get_context("fork")
        pool = stack.enter_context(ProcessPoolExecutor(
            CACHE_PROCESSES, mp_context=context,
            initializer=_start_cache_worker, initargs=(str(library), str(args.rules), context.Lock())))
        pending = deque(pool.submit(_cache_source, source) for source in sources[:CACHE_PROCESSES])
        for index, source in enumerate(sources):
            result = pending.popleft().result()
            if index + CACHE_PROCESSES < len(sources):
                pending.append(pool.submit(_cache_source, sources[index + CACHE_PROCESSES]))
            for key, (tokens, scores) in result.items():
                files[key][0].write(np.ascontiguousarray(tokens, dtype=np.uint8).tobytes())
                files[key][1].write(np.ascontiguousarray(scores, dtype=np.float32).tobytes())
                counts[key] += len(scores)
            monitor.update({"sources_done": index + 1, "positions": sum(counts.values()), "active_file": source[0].name,
                            "sources_per_minute": 60 * (index + 1) / max(time.monotonic() - started, 1e-6)})
    for key in keys:
        write_json(args.output / cluster_name(key) / "meta.json", {
            "cluster": key, "rule": rules.descriptions[key], "tests": rule_tests(rules, key),
            "fields": list(MATERIAL_FIELDS), "positions": counts[key], "position_width": 65,
            "dataset": str(args.data.resolve()), "variants": str(args.variants.resolve()) if args.variants else None,
            "data_sources": len(sources), "rules": str(args.rules.resolve())})
    monitor.update({"status": "completed", "positions": sum(counts.values()), "cluster_positions": counts})
    return counts


def load_cluster_cache(cache, rules, cluster, chunk=500_000):
    """Positions of ``cluster`` from a parent cache, or None if the cache cannot serve it."""
    meta = read_json(cache / "meta.json", {})
    if not meta:
        return None
    tests = rule_tests(rules, cluster)
    # The cache serves a cluster whose rule contains every cached test (so its positions are a subset).
    if not all(list(test) in [list(own) for own in tests] for test in meta["tests"]):
        return None
    count = meta["positions"]
    tokens = np.memmap(cache / "tokens.u8", dtype=np.uint8, mode="r", shape=(count, meta["position_width"]))
    scores = np.memmap(cache / "scores.f32", dtype=np.float32, mode="r", shape=(count,))
    pieces = PIECE_BY_TOKEN.astype(np.uint8)
    weights = np.asarray([test[0] for test in tests], dtype=np.int64)
    keep_tokens, keep_scores = [], []
    for start in range(0, count, chunk):
        block = np.asarray(tokens[start:start + chunk])
        squares = pieces[block[:, :64]]
        inventory = np.stack([(squares == piece).sum(axis=1) for piece in range(1, 13)], axis=1)
        values = inventory @ weights.T
        member = np.ones(len(block), dtype=bool)
        for i, (_, low, high) in enumerate(tests):
            if low is not None:
                member &= values[:, i] >= low
            if high is not None:
                member &= values[:, i] <= high
        keep_tokens.append(block[member])
        keep_scores.append(np.asarray(scores[start:start + chunk])[member])
    return np.concatenate(keep_tokens), np.concatenate(keep_scores), meta


def sources_for(args):
    manifest = json.loads((args.data / "download-manifest.json").read_text())
    paths = [(args.data / shard["name"], False) for shard in manifest["shards"]]
    if args.variants:
        manifest = json.loads((args.variants / "manifest.json").read_text())
        paths.extend((args.variants / "variants" / shard["fens"], True) for shard in manifest["variants"])
    order = np.random.default_rng(args.seed).permutation(len(paths))
    return [paths[index] for index in order]


def train_remaining_material(args):
    rules = MaterialRules(args.rules)
    clusters = sorted(rules.rules, key=cluster_order)
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "material-cluster-series.json"
    with (args.output / ".material-training.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("A material-cluster queue already owns this output directory.") from error

        def directory(cluster):
            return args.output / cluster_name(cluster)

        def finished(cluster):
            folder = directory(cluster)
            progress = read_json(folder / "progress.json", {})
            return ((folder / "last.pt").is_file() and progress.get("status") == "completed"
                    and progress.get("positions_trained", 0) >= args.positions)

        completed = [cluster for cluster in clusters if finished(cluster)]
        pending = [cluster for cluster in clusters if cluster not in completed]
        restart_cluster = None
        if getattr(args, "restart_shard_scan", False):
            restart_cluster = read_json(marker, {}).get("cluster")
            if restart_cluster not in pending or not (directory(restart_cluster) / "last.pt").is_file():
                raise ValueError("Restarting the shard scan requires an unfinished active checkpoint.")
        for index, cluster in enumerate(pending):
            folder = directory(cluster)
            count = rules.position_counts[cluster]
            scan_replays = args.scan_replays
            if scan_replays is None and count:
                scan_replays = min(4, max(0, args.positions // count - 1))
            resume = (folder / "last.pt").is_file()
            stage = SimpleNamespace(**(vars(args) | {"cluster": cluster, "output": folder, "resume": resume,
                                                      "scan_replays": None if resume else scan_replays,
                                                      "restart_shard_scan": cluster == restart_cluster}))
            state = {"active": folder.name, "cluster": cluster, "total": len(clusters),
                     "completed": completed, "pending": pending[index + 1:], "status": "training"}
            write_json(marker, state)
            status = train_material_value(stage)
            if status == "interrupted":
                write_json(marker, state | {"status": status})
                return
            completed.append(cluster)
        active = directory(completed[-1]).name if completed else ""
        write_json(marker, {"active": active, "cluster": completed[-1] if completed else None,
                            "total": len(clusters), "completed": completed, "pending": [], "status": "completed"})


def train_material_value(args):
    if min(args.positions, args.batch_size) < 1 or not (0 < args.terminal_lr <= args.lr < math.inf):
        raise ValueError("Use positive batch and position counts and 0 < terminal LR ≤ initial LR.")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    rules = MaterialRules(args.rules)
    if args.cluster not in rules.rules:
        raise ValueError(f"Unknown material cluster {args.cluster}.")
    sources = sources_for(args)
    if not sources:
        raise ValueError("The dataset manifest lists no training shards.")

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "last.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Resume an existing checkpoint or choose a fresh output directory.")
    model = BinnedPieceValueEvaluator().to(device)
    init_from = None
    if getattr(args, "init_run", None) is not None and not args.resume:
        # Fine-tune: a split half (12.A) starts from its parent (cluster-12), another cluster from itself.
        text = str(args.cluster)
        parent = text.rsplit(".", 1)[0] if "." in text else text
        init_from = args.init_run / cluster_name(int(parent) if parent.isdigit() else parent) / "last.pt"
        initial = torch.load(init_from, weights_only=True, map_location="cpu")
        if initial["setup"]["architecture"] != model.architecture:
            raise ValueError(f"{init_from} is not a {model.architecture} checkpoint.")
        model.load_state_dict(initial["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=True)
    setup = {"architecture": model.architecture, "score_only": True, "material_cluster": args.cluster,
             "material_rule": rules.descriptions[args.cluster], "rule_sha256": hashlib.sha256(args.rules.read_bytes()).hexdigest(),
             "dataset": str(args.data.resolve()), "variants": str(args.variants.resolve()) if args.variants else None,
             "data_sources": len(sources), "seed": args.seed, "batch_size": args.batch_size, "position_budget": args.positions,
             "lr": args.lr, "terminal_lr": args.terminal_lr, "lr_schedule": "cosine", "device": str(device),
             "bins": model.value_bins, "parameters": sum(parameter.numel() for parameter in model.parameters()),
             "checkpoint_seconds": CHECKPOINT_SECONDS}
    if init_from is not None:
        setup["init_from"] = str(init_from)
    cursor = dict(shard=0, offset=0, positions=0, step=0, pass_index=0, window_pass=0, scan_replay_start=0)
    scan_replays = getattr(args, "scan_replays", None)
    restart_shard_scan = getattr(args, "restart_shard_scan", False)
    if restart_shard_scan and not args.resume:
        raise ValueError("Restarting the shard scan requires --resume.")
    if args.resume:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        for key in ("architecture", "score_only", "material_cluster", "rule_sha256", "dataset", "variants", "data_sources",
                    "seed", "batch_size", "position_budget", "lr", "terminal_lr", "lr_schedule"):
            if saved["setup"][key] != setup[key]:
                raise ValueError(f"Checkpoint {key} does not match this run.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        cursor.update(saved["cursor"])
        if "restarted_shard_scan_at" in saved["setup"]:
            setup["restarted_shard_scan_at"] = saved["setup"]["restarted_shard_scan_at"]
        if restart_shard_scan:
            if not cursor["pass_index"]:
                raise ValueError("Restarting the scan requires a checkpoint from full-cache replay.")
            setup["restarted_shard_scan_at"] = cursor["positions"]
            cursor.update(shard=0, offset=0, pass_index=0, window_pass=0, scan_replay_start=0)
        previous_replays = saved["setup"].get("scan_replays", 0)
        if scan_replays is None:
            scan_replays = previous_replays
        elif cursor["window_pass"] and scan_replays != previous_replays:
            raise ValueError("Finish the current replay window before changing its pass count.")
        elif scan_replays and not previous_replays:
            cursor["scan_replay_start"] = cursor["shard"]
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])

    scan_replays = scan_replays or 0
    cluster_rows = rules.position_counts[args.cluster]
    if scan_replays < 0 or (scan_replays and (cluster_rows is None or cluster_rows * (1 + scan_replays) > args.positions)):
        raise ValueError("Leave room in the budget for one full shard scan and the requested scan replays.")
    index_directory = args.output / "row-indices"
    index_directory.mkdir(exist_ok=True)
    setup.update(scan_replays=scan_replays, prefetch_shards=PREFETCH_SHARDS, replay_window=REPLAY_WINDOW)

    write_json(args.output / "config.json", setup)
    monitor = Monitor(args.output)
    monitor.update({"status": "loading", "pid": os.getpid(), "positions_trained": cursor["positions"]})
    totals = torch.zeros(3, device=device)
    measured = 0
    initial_positions = cursor["positions"]
    started = last_report = last_save = time.monotonic()
    rate_mark = (started, cursor["positions"])
    cached_positions = 0
    bins = model.value_bins - 1

    def report(status="training"):
        nonlocal measured, rate_mark
        now = time.monotonic()
        # Recent speed: the since-start average hides the fast RAM phase behind the disk scan.
        recent = (cursor["positions"] - rate_mark[1]) / max(now - rate_mark[0], 1e-6)
        rate_mark = (now, cursor["positions"])
        progress = {"status": status, "positions_trained": cursor["positions"], "global_step": cursor["step"],
                    "effective_lr": cosine_auxiliary_lr(args.lr, cursor["positions"], args.positions, args.terminal_lr),
                    "positions_per_second": (cursor["positions"] - initial_positions) / max(now - started, 1e-6),
                    "recent_positions_per_second": recent,
                    "cached_positions": cached_positions, "data_pass": cursor["pass_index"] + 1}
        if measured:
            loss, mae, accuracy = (totals / measured).tolist()
            progress.update(train_loss=loss, value_score_mae=mae, value_score_accuracy=accuracy)
            totals.zero_()
        monitor.update(progress, event=bool(measured))
        measured = 0

    def save():
        atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "cursor": cursor.copy(), "setup": setup})
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})

    def train_ordered(block, order, stopped):
        nonlocal measured, last_report, last_save
        for start in range(cursor["offset"], len(order), args.batch_size):
            count = min(args.batch_size, len(order) - start, args.positions - cursor["positions"])
            if not count or stopped.is_set():
                break
            selected = order[start:start + count]
            board, target = (torch.from_numpy(values[selected]).to(device) for values in block)
            optimizer.param_groups[0]["lr"] = cosine_auxiliary_lr(args.lr, cursor["positions"], args.positions, args.terminal_lr)
            optimizer.zero_grad(set_to_none=True)
            estimate = model(board)
            loss = F.mse_loss(estimate, target)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                correct = ((estimate * bins).round() == (target * bins).round()).sum()
                totals.add_(torch.stack((loss.detach() * count, (estimate - target).abs().sum(), correct)))
            measured += count
            cursor.update(offset=start + count, positions=cursor["positions"] + count, step=cursor["step"] + 1)
            now = time.monotonic()
            if cursor["step"] == 1 or now - last_report >= 3:
                report()
                last_report = now
            if cursor["step"] == 1 or now - last_save >= CHECKPOINT_SECONDS:
                save()
                last_save = now

    try:
        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            if restart_shard_scan:
                save()
            library = Path(stack.enter_context(TemporaryDirectory())) / "material.so"
            compile_generator(library, Path(__file__).parent.parent / "value_delta.c")
            decoder = MaterialInput(library, rules, args.cluster, index_directory)
            from_cache = None
            if getattr(args, "cache", None) is not None:
                from_cache = load_cluster_cache(args.cache, rules, args.cluster)
                if from_cache is None:
                    print(f"Cache {args.cache} cannot serve cluster {args.cluster}; scanning shards.", flush=True)
            if from_cache is not None:
                # Every position is already in RAM: go straight to shuffled replay passes.
                cached, cached_positions = from_cache[:2], len(from_cache[1])
                setup["cache"] = str(args.cache)
                monitor.update({"active_file": f"Cache · {args.cache.name}", "shards_loaded": len(sources),
                                "cached_positions": cached_positions})
            else:
                # Live read-ahead: READ_THREADS processes each read and encode a coming shard while training runs.
                writer = None
                if getattr(args, "write_cache", None) is not None and not ClusterCacheWriter.complete(args.write_cache):
                    # The scan reads every shard anyway: cache every cluster of --cache-rules as it goes.
                    writer = ClusterCacheWriter(args.write_cache, args.cache_rules, args, len(sources))
                    stack.callback(writer.close)
                pool = read_ahead_pool(library, args.rules, args.cluster, args.cache_rules if writer else None)
                stack.callback(pool.shutdown, wait=True, cancel_futures=True)
                blocks = [None] * len(sources)
                window = []
                # A resumed scan continues its current window first. Earlier shards
                # only need to be restored before the first full-cache replay.
                first_shard = 0
                if cursor["pass_index"] == 0 and cursor["shard"] < len(sources):
                    first_shard = max(cursor["shard"] // REPLAY_WINDOW * REPLAY_WINDOW, cursor["scan_replay_start"])
                order = [*range(first_shard, len(sources)), *range(first_shard)]
                pending = deque(pool.submit(_scan_source, sources[index]) for index in order[:PREFETCH_SHARDS])
                for slot, index in enumerate(order):
                    if stopped.is_set() or cursor["positions"] >= args.positions:
                        break
                    monitor.update({"active_file": sources[index][0].name, "shards_loaded": slot})
                    *block, parts = pending.popleft().result()
                    block = tuple(block)
                    if writer is not None:
                        writer.add(parts, sources[index][0].name)
                    if slot + PREFETCH_SHARDS < len(order):
                        pending.append(pool.submit(_scan_source, sources[order[slot + PREFETCH_SHARDS]]))
                    blocks[index] = block
                    window.append(block)
                    window_end = (index + 1) % REPLAY_WINDOW == 0 or index + 1 == len(sources)
                    cached_positions += len(block[1])
                    if cursor["pass_index"] == 0 and index >= cursor["shard"]:
                        if not cursor["window_pass"]:
                            batch_order = np.random.default_rng([args.seed, index]).permutation(len(block[1]))
                            train_ordered(block, batch_order, stopped)
                            if cursor["offset"] == len(batch_order) and window_end and scan_replays:
                                cursor.update(window_pass=1, offset=0)
                            elif cursor["offset"] == len(batch_order):
                                cursor.update(shard=index + 1, offset=0)

                        if cursor["window_pass"]:
                            cached_window = tuple(np.concatenate(values) for values in zip(*window, strict=True))
                            monitor.update({"active_file": f"Shuffled RAM replay · shards {index+2-len(window)}–{index+1}"})
                            while cursor["window_pass"] <= scan_replays and not stopped.is_set() and cursor["positions"] < args.positions:
                                batch_order = np.random.default_rng([args.seed, index, cursor["window_pass"]]).permutation(len(cached_window[1]))
                                train_ordered(cached_window, batch_order, stopped)
                                if cursor["offset"] == len(batch_order):
                                    cursor.update(window_pass=cursor["window_pass"] + 1, offset=0)
                            if cursor["window_pass"] > scan_replays:
                                cursor.update(shard=index + 1, window_pass=0, offset=0)
                    if window_end:
                        window.clear()
                if writer is not None and writer.finish():
                    print(f"Cached every cluster of {args.cache_rules} in {args.write_cache}.", flush=True)

            if not stopped.is_set() and cursor["positions"] < args.positions:
                if not cached_positions:
                    raise ValueError("No known position scores match this material cluster.")
                if from_cache is None:
                    cached = tuple(np.concatenate(values) for values in zip(*blocks, strict=True))
                    blocks.clear()
                if cursor["pass_index"] == 0:
                    cursor.update(pass_index=1, offset=0)
                monitor.update({"active_file": "Shuffled in-memory replay", "shards_loaded": len(sources)})
                while not stopped.is_set() and cursor["positions"] < args.positions:
                    order = np.random.default_rng([args.seed, len(sources), cursor["pass_index"]]).permutation(cached_positions)
                    train_ordered(cached, order, stopped)
                    if cursor["offset"] == cached_positions:
                        cursor.update(pass_index=cursor["pass_index"] + 1, offset=0)

            status = "interrupted" if stopped.is_set() else "completed"
            report(status)
            save()
            return status
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
