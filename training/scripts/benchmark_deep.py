"""Measure complete Deep36 optimizer updates on actual data, without saving weights.

Run from the repository root: .venv/bin/python scripts/benchmark_deep.py
Requires a completed persistent legality cache for meaningful warm-cache timings.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from chess_tiny.deep_model import DeepChess
from chess_tiny.experiments.deep_loss import deeply_supervised_loss, loss_metrics
from chess_tiny.experiments.legality_cache import ProcessLegalityCache
from chess_tiny.train import load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/simsim314.npz'))
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    data, _ = load_data(args.data)
    digest = sha256(args.data.read_bytes()).hexdigest()
    with ProcessLegalityCache(data, args.data.parent / 'legality-cache', digest) as cache:
        if cache.ready_count != cache.size:
            raise ValueError('Precompute the full cache with cache-legality first.')
        for threads, batch_size in ((2, 2048), (4, 2048), (4, 4096)):
            torch.set_num_threads(threads)
            torch.manual_seed(314)
            model = DeepChess()
            optimizer = torch.optim.Adam(model.parameters(), lr=.001, foreach=True)
            order = torch.randperm(len(data['turn']))[:batch_size * (args.steps + 4)]
            started = None
            for step, (indices, legal) in enumerate(cache.batches(order, batch_size)):
                batch = {key: value.index_select(0, indices) for key, value in data.items()}
                optimizer.zero_grad(set_to_none=True)
                loss, report = deeply_supervised_loss(model.forward_exits(batch), batch, legal)
                loss_metrics(report)
                loss.item()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                if step == 3:
                    started = time.perf_counter()
            elapsed = time.perf_counter() - started
            print(json.dumps({'architecture': model.architecture, 'blocks': len(model.blocks),
                              'threads': threads, 'batch_size': batch_size,
                              'positions_per_second': round(batch_size * args.steps / elapsed),
                              'seconds': round(elapsed, 3)}), flush=True)


if __name__ == '__main__':
    main()
