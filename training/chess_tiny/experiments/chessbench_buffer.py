"""Prefetch ChessBench rows in processes and keep a rolling encoded replay buffer."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from queue import Empty, Full, Queue

import numpy as np

from ..chessbench_input import held_out, prepare_numpy


class ReplayLoader:
    def __init__(self, workers, capacity, batch_size, seed, stopped):
        self.workers = workers
        self.capacity = capacity
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.stopped = stopped
        self.size = 0
        self.offset = 0
        self.storage = None
        self.stack = ExitStack()

    def __enter__(self):
        self.pool = self.stack.enter_context(
            ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn")))
        self.reader = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
        return self

    def __exit__(self, *exception):
        self.stack.__exit__(*exception)

    def add(self, data):
        count = min(len(data["packed"]), self.capacity)
        if self.storage is None:
            self.storage = {key: np.empty((self.capacity, *array.shape[1:]), dtype=array.dtype)
                            for key, array in data.items()}
        indices = (self.offset + np.arange(count)) % self.capacity
        for key in data:
            self.storage[key][indices] = data[key][-count:]
        self.offset = (self.offset + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, size):
        indices = self.rng.integers(self.size, size=size)
        return {key: array[indices] for key, array in self.storage.items()}

    def _put(self, queue, item):
        while not self.stopped.is_set():
            try:
                queue.put(item, timeout=0.1)
                return
            except Full:
                pass

    def _produce(self, batches, ready):
        pending = deque()

        def publish():
            work, rows, end = pending.popleft()
            self._put(ready, (work.result() if work else None, rows, end))

        for batch, end in batches:
            if self.stopped.is_set():
                break
            start = end - len(batch)
            rows = []
            positions = []
            for index, row in enumerate(batch.to_pylist(), start=1):
                if not held_out(row["fen"]):
                    rows.append(row)
                    positions.append(start + index)
            pending.append((self.pool.submit(prepare_numpy, rows) if rows else None, positions, end))
            if len(pending) >= self.workers:
                publish()
        while pending and not self.stopped.is_set():
            publish()
        for work, _, _ in pending:
            if work:
                work.cancel()
        self._put(ready, None)

    def batches(self, source):
        ready = Queue(maxsize=4)
        future = self.reader.submit(self._produce, source, ready)
        while not self.stopped.is_set():
            try:
                result = ready.get(timeout=0.004 if self.size else 0.1)
            except Empty:
                if future.done():
                    future.result()
                    continue
                if self.size:
                    yield self.sample(self.batch_size), None, 0
                continue
            if result is None:
                future.result()
                return
            data, positions, end = result
            if data is None:
                yield None, end, 0
                continue
            replay_count = min(self.batch_size // 4, self.size)
            fresh_size = self.batch_size - replay_count
            for start in range(0, len(positions), fresh_size):
                stop = min(len(positions), start + fresh_size)
                batch = {key: array[start:stop] for key, array in data.items()}
                if replay_count:
                    replay = self.sample(replay_count)
                    batch = {key: np.concatenate((array, replay[key])) for key, array in batch.items()}
                yield batch, end if stop == len(positions) else positions[stop - 1], stop - start
            self.add(data)
