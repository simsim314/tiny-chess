"""Process-prefetched legality masks, packed on disk and reusable across epochs."""

from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
import fcntl
from hashlib import sha256
import json
import multiprocessing
import signal
from pathlib import Path
import threading

import chess
import numpy as np

from ..data import FEATURE_KEYS, decode_board


CACHE_VERSION = 1
_WORKER_POSITIONS = None


def _initialize_worker(directory):
    global _WORKER_POSITIONS
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    directory = Path(directory)
    _WORKER_POSITIONS = {key: np.load(directory / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                         for key in FEATURE_KEYS}


def _compute_masks(indices):
    """Runs in workers: NumPy/python-chess only, no PyTorch operations."""
    packed = np.empty((len(indices), 512), dtype=np.uint8)
    for row, index in enumerate(indices):
        board = decode_board({key: _WORKER_POSITIONS[key][index] for key in FEATURE_KEYS})
        if not board.is_valid() or board.chess960:
            raise ValueError(f"Invalid standard-chess position at dataset index {index}.")
        mask = np.zeros(4096, dtype=np.uint8)
        for move in board.legal_moves:
            if move.promotion in (None, chess.QUEEN):
                mask[move.from_square * 64 + move.to_square] = 1
        if not mask.any():
            raise ValueError(f"Training position {index} is terminal and has no legal action.")
        packed[row] = np.packbits(mask, bitorder="little")
    return packed


class PendingMasks:
    def __init__(self, cache, indices, dependencies):
        self.cache, self.indices, self.dependencies = cache, indices, dependencies

    def packed(self):
        for dependency in self.dependencies:
            dependency.result()
        with self.cache.lock:
            return self.cache.masks[self.indices].copy()

    def tensor(self, device="cpu"):
        import torch
        unpacked = np.unpackbits(self.packed(), axis=1, bitorder="little")
        # unpackbits yields bytes 0/1, which can be viewed as bool without a copy.
        return torch.from_numpy(unpacked.view(np.bool_)).reshape(-1, 64, 64).to(device)


class ProcessLegalityCache:
    def __init__(self, positions, directory, dataset_signature, workers=2, prefetch=8):
        if workers < 1 or prefetch < 1:
            raise ValueError("Legality workers and prefetch batches must be positive.")
        self.size = len(positions["turn"])
        if not self.size:
            raise ValueError("The position dataset is empty.")
        specification = {"version": CACHE_VERSION, "dataset_sha256": dataset_signature,
                         "positions": self.size, "chess_version": chess.__version__,
                         "promotion": "queen_only", "bitorder": "little"}
        key = sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
        self.directory = Path(directory) / key
        self.directory.mkdir(parents=True, exist_ok=True)
        self.workers, self.prefetch = workers, prefetch
        # Lock initialization across independent training/precomputation processes.
        with (self.directory / "initialize.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            metadata = self.directory / "metadata.json"
            if not metadata.exists():
                for feature in FEATURE_KEYS:
                    np.save(self.directory / f"{feature}.npy", np.asarray(positions[feature]), allow_pickle=False)
                masks = np.lib.format.open_memmap(self.directory / "masks.npy", mode="w+", dtype=np.uint8,
                                                  shape=(self.size, 512))
                ready = np.lib.format.open_memmap(self.directory / "ready.npy", mode="w+", dtype=np.uint8,
                                                  shape=(self.size,))
                ready[:] = 0
                masks.flush()
                ready.flush()
                temporary = self.directory / "metadata.json.tmp"
                temporary.write_text(json.dumps(specification, indent=2) + "\n")
                temporary.replace(metadata)
            elif json.loads(metadata.read_text()) != specification:
                raise ValueError("Legality cache metadata does not match this dataset.")
        self.masks = np.load(self.directory / "masks.npy", mmap_mode="r+", allow_pickle=False)
        self.disk_ready = np.load(self.directory / "ready.npy", mmap_mode="r+", allow_pickle=False)
        if self.masks.shape != (self.size, 512) or self.masks.dtype != np.uint8:
            raise ValueError("Invalid packed legality cache layout.")
        if self.disk_ready.shape != (self.size,) or self.disk_ready.dtype != np.uint8:
            raise ValueError("Invalid legality readiness cache layout.")
        if np.any(self.disk_ready > 1):
            raise ValueError("Invalid legality cache readiness markers.")
        self.ready = np.array(self.disk_ready, dtype=np.bool_)
        self.ready_count = int(self.ready.sum())
        self.computed_count, self.hit_count = 0, 0
        self.lock = threading.Lock()
        self.pending, self.dirty = {}, set()
        self.closed = False
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                        initializer=_initialize_worker, initargs=(str(self.directory),))

    def submit(self, indices):
        indices = np.asarray(indices, dtype=np.int64).reshape(-1).copy()
        if not len(indices) or indices.min() < 0 or indices.max() >= self.size:
            raise ValueError("Cache request contains no indices or an out-of-range index.")
        with self.lock:
            if self.closed:
                raise RuntimeError("Legality cache is closed.")
            unique = np.unique(indices)
            self.hit_count += int(self.ready[indices].sum())
            missing = np.array([index for index in unique if not self.ready[index] and index not in self.pending], dtype=np.int64)
            if len(missing):
                published = Future()
                for index in missing:
                    self.pending[index] = published
            dependencies = tuple({self.pending[index] for index in unique if not self.ready[index]})
        if len(missing):
            try:
                task = self.pool.submit(_compute_masks, missing)
            except BaseException as error:
                self._publish(missing, published, error=error)
            else:
                task.add_done_callback(lambda done: self._publish(missing, published, task=done))
        return PendingMasks(self, indices, dependencies)

    def _publish(self, indices, published, task=None, error=None):
        try:
            if error is not None:
                raise error
            packed = task.result()
            with self.lock:
                self.masks[indices] = packed
                self.ready[indices] = True
                self.ready_count += len(indices)
                self.computed_count += len(indices)
                self.dirty.update(indices.tolist())
                for index in indices:
                    self.pending.pop(index, None)
            published.set_result(None)
        except BaseException as error:
            with self.lock:
                for index in indices:
                    self.pending.pop(index, None)
            published.set_exception(error)

    def batch(self, indices, device="cpu"):
        return self.submit(indices).tensor(device)

    def batches(self, order, batch_size, device="cpu"):
        """Look ahead a bounded number of batches while the consumer trains."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        chunks = (order[start:start + batch_size] for start in range(0, len(order), batch_size))
        queue = deque()
        for _ in range(self.prefetch):
            chunk = next(chunks, None)
            if chunk is None:
                break
            queue.append((chunk, self.submit(chunk)))
        while queue:
            indices, pending = queue.popleft()
            legal = pending.tensor(device)
            chunk = next(chunks, None)
            if chunk is not None:
                queue.append((chunk, self.submit(chunk)))
            yield indices, legal

    def build_all(self, batch_size=2048, progress=None):
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        chunks = (np.arange(start, min(start + batch_size, self.size), dtype=np.int64)
                  for start in range(0, self.size, batch_size))
        queue = deque()
        for _ in range(self.prefetch):
            chunk = next(chunks, None)
            if chunk is None:
                break
            queue.append(self.submit(chunk))
        completed = 0
        while queue:
            queue.popleft().packed()
            completed += 1
            chunk = next(chunks, None)
            if chunk is not None:
                queue.append(self.submit(chunk))
            if completed % 50 == 0:
                self.flush()
                if progress:
                    progress(self.stats())
        self.flush()
        if progress:
            progress(self.stats())

    def stats(self):
        with self.lock:
            return {"cached_positions": self.ready_count, "total_positions": self.size,
                    "computed_positions": self.computed_count, "cache_hits": self.hit_count,
                    "workers": self.workers, "cache_directory": str(self.directory)}

    def flush(self):
        # Persist masks before publishing readiness, so interrupted builds resume safely.
        with self.lock:
            if self.dirty:
                self.masks.flush()
                indices = np.fromiter(self.dirty, dtype=np.int64)
                self.disk_ready[indices] = 1
                self.disk_ready.flush()
                self.dirty.clear()

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.flush()
            with self.lock:
                self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def prepare_legality_cache(args):
    from ..train import load_data
    positions, _ = load_data(args.data)
    digest = sha256()
    with args.data.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    directory = args.output or args.data.parent / "legality-cache"
    with ProcessLegalityCache(positions, directory, digest.hexdigest(), args.workers, args.prefetch) as cache:
        cache.build_all(args.batch_size, lambda stats: print(json.dumps(stats), flush=True))
        return cache.stats()
