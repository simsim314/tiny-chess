import json

import chess
import numpy as np
import pytest
import torch

from chess_tiny.data import FEATURE_KEYS, encode_board
from chess_tiny.experiments.legality_cache import ProcessLegalityCache
from chess_tiny.experiments.legality_rl import legal_action_mask


def positions():
    boards = [chess.Board(),
              chess.Board("7k/8/8/1pP5/8/8/8/7K w - b6 0 41"),
              chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
              chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")]
    arrays = {key: torch.from_numpy(np.stack([encode_board(board)[key] for board in boards]))
              for key in FEATURE_KEYS}
    return boards, arrays


def test_process_cache_is_exact_deduplicated_and_persistent(tmp_path):
    boards, arrays = positions()
    with ProcessLegalityCache(arrays, tmp_path, "fixture", workers=2) as cache:
        first = cache.submit(torch.tensor([0, 1, 0]))
        second = cache.submit(torch.tensor([1, 2, 3]))
        torch.testing.assert_close(first.tensor(), torch.stack([legal_action_mask(boards[i]) for i in (0, 1, 0)]))
        torch.testing.assert_close(second.tensor(), torch.stack([legal_action_mask(boards[i]) for i in (1, 2, 3)]))
        assert cache.stats()["computed_positions"] == 4
        assert cache.stats()["cached_positions"] == 4
        directory = cache.directory
        # Readiness is not published on disk until packed masks have been flushed.
        assert not np.load(directory / "ready.npy").any()
        cache.flush()
        assert np.load(directory / "ready.npy").all()
    with ProcessLegalityCache(arrays, tmp_path, "fixture", workers=2) as cache:
        # A warm cache never needs to launch a process or submit a task.
        def unexpected(*_):
            raise AssertionError("Attempted to recompute a cached position")
        cache.pool.submit = unexpected
        torch.testing.assert_close(cache.batch(torch.tensor([3, 0])),
                                   torch.stack([legal_action_mask(boards[i]) for i in (3, 0)]))
        assert cache.stats()["computed_positions"] == 0
        assert cache.stats()["cache_hits"] == 2
        assert cache.directory == directory


def test_prefetch_preserves_order_and_partial_batches(tmp_path):
    boards, arrays = positions()
    order = torch.tensor([3, 0, 2, 1, 3])
    with ProcessLegalityCache(arrays, tmp_path, "fixture", workers=2, prefetch=2) as cache:
        batches = list(cache.batches(order, batch_size=2))
        assert [len(indices) for indices, _ in batches] == [2, 2, 1]
        assert torch.cat([indices for indices, _ in batches]).tolist() == order.tolist()
        for indices, legal in batches:
            torch.testing.assert_close(legal, torch.stack([legal_action_mask(boards[i]) for i in indices]))
        assert cache.stats()["computed_positions"] == 4


def test_precompute_all_and_dataset_version_isolation(tmp_path):
    _, arrays = positions()
    progress = []
    with ProcessLegalityCache(arrays, tmp_path, "one", workers=2) as cache:
        cache.build_all(batch_size=2, progress=progress.append)
        first = cache.directory
        assert progress[-1]["cached_positions"] == 4
    with ProcessLegalityCache(arrays, tmp_path, "two", workers=2) as cache:
        assert cache.directory != first
        assert cache.stats()["cached_positions"] == 0
    metadata = json.loads((first / "metadata.json").read_text())
    assert metadata["promotion"] == "queen_only" and metadata["bitorder"] == "little"


def test_worker_errors_propagate_and_are_not_cached(tmp_path):
    _, arrays = positions()
    board = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    terminal = {key: torch.as_tensor(np.asarray(value)).unsqueeze(0) for key, value in encode_board(board).items()}
    with ProcessLegalityCache(terminal, tmp_path, "terminal", workers=2) as cache:
        with pytest.raises(ValueError, match="terminal"):
            cache.batch(torch.tensor([0]))
        assert cache.stats()["cached_positions"] == 0
    with ProcessLegalityCache(arrays, tmp_path, "valid", workers=2) as cache:
        with pytest.raises(ValueError, match="out-of-range"):
            cache.submit(torch.tensor([4]))
