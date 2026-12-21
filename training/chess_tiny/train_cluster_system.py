"""Fine-tune all material-cluster value models jointly as one routed system.

Every scored move gives a (before, after) pair, built by the same C encoder
the piece-count series used (``value_delta_position``). Each board is routed
to the model of its own material cluster, so a capture can join two models
in one pair and both receive gradients.

Signs. V(x) is the side-to-move win score of board x and p(m) is the dataset
win probability of move m for the mover. After the move the opponent is to
move, so the mover's value of m is 1 - V(after). With best = max_m p(m):

    predicted delta  1 - V(after) - V(before)   target  p(m) - best   (<= 0)
    before score     V(before)                  target  best
    after score      V(after)                   target  1 - p(m)

A king capture counts as p = 1 and a move that leaves the mover's king
capturable as p = 0, as in the piece-count series. The loss is the same
0.5 * (delta_loss + score_loss) mixture used there.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cluster_engine import ClusterEnsemble
from .king_capture import compile_generator, touching
from .monitor import Monitor, write_json
from .permissive_policy import cosine_auxiliary_lr
from .selfplay import stopping_signals
from .train import atomic_checkpoint, trim_history
from .train_chessbench import ordered_batches
from .value_play import cluster_name
from .value_delta import (BinnedPieceValueEvaluator, CHECKPOINT_SECONDS, DELTA_STEPS, POSITIONS_PER_CHUNK,
                          PairEncoder, delta_loss, score_loss, variant_pool)


ARCHITECTURE = "move-value-cluster-system"
HOLDOUT_SHARDS = 8
# Native tokens 13–15 (en passant, castling rooks) add the empty / rook embedding.
BASE_TOKEN = torch.tensor([*range(13), 0, 4, 10])


class ClusterSystem(nn.Module):
    """All cluster models as stacked parameters with per-row routing."""

    def __init__(self, count, width=128, bins=10):
        super().__init__()
        self.embeddings = nn.Parameter(torch.zeros(count, 2, 64, 16, width))
        self.norm_weight = nn.Parameter(torch.ones(count, width))
        self.norm_bias = nn.Parameter(torch.zeros(count, width))
        self.weight = nn.Parameter(torch.zeros(count, bins, width))
        self.bias = nn.Parameter(torch.zeros(count, bins))
        self.register_buffer("value_centers", torch.linspace(0, 1, bins))
        self.register_buffer("base_token", BASE_TOKEN.clone(), persistent=False)
        self.register_buffer("square_offsets", 16 * torch.arange(64), persistent=False)
        self.eps = nn.LayerNorm(width).eps

    @torch.no_grad()
    def load_cluster(self, slot, state):
        self.embeddings[slot] = state["embeddings"]
        self.norm_weight[slot] = state["normalization.weight"]
        self.norm_bias[slot] = state["normalization.bias"]
        self.weight[slot] = state["network.weight"]
        self.bias[slot] = state["network.bias"]

    @torch.no_grad()
    def cluster_state(self, slot):
        """State dict of one cluster, loadable by BinnedPieceValueEvaluator."""
        return {"value_centers": self.value_centers.cpu().clone(),
                "embeddings": self.embeddings[slot].cpu().clone(),
                "normalization.weight": self.norm_weight[slot].cpu().clone(),
                "normalization.bias": self.norm_bias[slot].cpu().clone(),
                "network.weight": self.weight[slot].cpu().clone(),
                "network.bias": self.bias[slot].cpu().clone()}

    def forward(self, positions, slots):
        tokens = positions[:, :64].long()
        offsets = self.square_offsets + 1024 * positions[:, 64:].long() + 2048 * slots[:, None]
        table = self.embeddings.flatten(0, 3)
        hidden = F.embedding(tokens + offsets, table)
        special = tokens >= 13
        if special.any():
            hidden = hidden + F.embedding(self.base_token[tokens] + offsets, table) * special[..., None]
        hidden = F.layer_norm(hidden.sum(dim=1), hidden.shape[-1:], eps=self.eps)
        hidden = hidden * self.norm_weight[slots] + self.norm_bias[slots]
        logits = torch.einsum("nd,nkd->nk", hidden, self.weight[slots]) + self.bias[slots]
        return logits.softmax(dim=1) @ self.value_centers

    def values(self, positions, slots, fixed, fixed_values):
        """Network values, replaced by exact rule values where ``fixed`` is set."""
        return torch.where(fixed, fixed_values, self(positions, slots))


class Router:
    """Cluster slot per board, plus exact values for king-capture and bare-king boards."""

    def __init__(self, ensemble):
        self.ensemble = ensemble

    def __call__(self, positions):
        squares, inventories, keys = self.ensemble.clusters(torch.from_numpy(positions))
        slots = np.asarray([self.ensemble.slot[key] for key in keys], dtype=np.int64)
        terminal = inventories[:, 5] + inventories[:, 11] < 2  # Side to move has lost its king.
        bare = ~terminal & (inventories.sum(axis=1) == 2)
        values = np.zeros(len(positions), dtype=np.float32)
        for row in np.flatnonzero(bare):
            pair = np.flatnonzero((squares[row] == 6) | (squares[row] == 12))
            values[row] = 1 if touching(*map(int, pair)) else .5
        return slots, terminal | bare, values


@torch.no_grad()
def evaluate(system, data, device, rows=8192):
    """Loss and move selection over (before, after, labels, before routing, after routing).

    Pairs are grouped by their before board. The system selects the move with
    the highest 1 - V(after); it is correct when that move's target delta is 0
    (it is a best move), and its regret is the win probability it gives up.
    """
    before, after, labels, left, right = data
    if not len(labels):
        return {}
    values = []
    for boards, routing in ((before, left), (after, right)):
        parts = []
        for start in range(0, len(boards), rows):
            chunk = slice(start, start + rows)
            parts.append(system.values(*(torch.from_numpy(np.ascontiguousarray(array[chunk])).to(device)
                                         for array in (boards, *routing))).cpu())
        values.append(torch.cat(parts))
    before_score, after_score = values
    targets = torch.from_numpy(labels)
    loss = 0.5 * (delta_loss(1 - after_score - before_score, targets[:, 0]) +
                  score_loss(before_score, after_score, targets[:, 1], targets[:, 2]))
    keys = np.ascontiguousarray(before).view(np.dtype((np.void, before.shape[1]))).ravel()
    _, groups = np.unique(keys, return_inverse=True)
    order = np.lexsort((1 - after_score.numpy(), groups))
    picks = order[np.r_[np.flatnonzero(np.diff(groups[order])), len(order) - 1]]
    regret = -labels[picks, 0]
    return {"loss": loss.item(), "best_move": float((regret <= 1e-6).mean()),
            "regret": float(regret.mean()), "positions": len(picks)}


def sample_positions(data, count, rng):
    """Keep every pair of ``count`` random before boards."""
    before = data[0]
    keys = np.ascontiguousarray(before).view(np.dtype((np.void, before.shape[1]))).ravel()
    unique, groups = np.unique(keys, return_inverse=True)
    chosen = np.zeros(len(unique), dtype=bool)
    chosen[rng.choice(len(unique), size=min(count, len(unique)), replace=False)] = True
    rows = chosen[groups]
    before, after, labels, left, right = data
    return (before[rows], after[rows], labels[rows], tuple(x[rows] for x in left), tuple(x[rows] for x in right))


def holdout_set(paths, encoder, router, positions=500):
    """Stream the first ``positions`` rows of each held-out shard into scored pairs."""
    import pyarrow.parquet as pq

    parts = []
    for index, path in enumerate(paths):
        with pq.ParquetFile(path) as parquet:
            batch = next(parquet.iter_batches(batch_size=positions, columns=["fen", "moves", "p_win"]))
        parts.append(encoder.chunk(batch, [], [index]))
    before, after, labels = (np.concatenate(values) for values in zip(*parts, strict=True))
    return before, after, labels, router(before), router(after)


def load_system(ensemble, source):
    system = ClusterSystem(len(ensemble.keys))
    trained = {}
    for key in ensemble.keys:
        path = Path(source) / cluster_name(key) / "last.pt"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["setup"]["architecture"] != BinnedPieceValueEvaluator.architecture:
            raise ValueError(f"{path} is not a {BinnedPieceValueEvaluator.architecture} checkpoint.")
        if saved["setup"].get("material_cluster") != key:
            raise ValueError(f"{path} does not hold cluster {key}.")
        system.load_cluster(ensemble.slot[key], saved["model"])
        trained[key] = saved["cursor"].get("positions")
    return system, trained


def export_clusters(system, ensemble, output, setup, cursor):
    """Write each cluster as a normal checkpoint so the engine and demo can load it."""
    for key in ensemble.keys:
        folder = output / cluster_name(key)
        folder.mkdir(exist_ok=True)
        atomic_checkpoint(folder / "last.pt", {
            "model": system.cluster_state(ensemble.slot[key]),
            "setup": {"architecture": BinnedPieceValueEvaluator.architecture, "material_cluster": key,
                      "score_only": True, "system": str(output), "source": setup["source"]},
            "cursor": {"positions": cursor["pairs"]}})


def train_cluster_system(args):
    if min(args.lr, args.batch_size, args.pairs) <= 0 or not 0 < args.terminal_lr <= args.lr:
        raise ValueError("Use positive rates (terminal at most initial), batch size, and pair budget.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    manifest = json.loads((args.data / "download-manifest.json").read_text())
    paths = [args.data / shard["name"] for shard in manifest["shards"]]
    holdout, paths = paths[len(paths) - HOLDOUT_SHARDS:], paths[:len(paths) - HOLDOUT_SHARDS]
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "system.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Use --resume with an existing system checkpoint or choose a fresh output directory.")

    ensemble = ClusterEnsemble(args.source, args.rules)
    router = Router(ensemble)
    if args.resume:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        system = ClusterSystem(len(ensemble.keys))
        system.load_state_dict(saved["model"])
        setup, cursor = saved["setup"], saved["cursor"]
        for key in ("seed", "batch_size", "dataset"):
            if setup[key] != {"seed": args.seed, "batch_size": args.batch_size, "dataset": str(args.data)}[key]:
                raise ValueError(f"Checkpoint {key} does not match this run.")
        setup.update(pair_budget=args.pairs, lr=args.lr, terminal_lr=args.terminal_lr)
    else:
        system, trained = load_system(ensemble, args.source)
        setup = {"architecture": ARCHITECTURE, "source": str(Path(args.source).resolve()), "source_positions": trained,
                 "rules": str(Path(args.rules).resolve()), "dataset": str(args.data),
                 "variants": str(args.variants) if args.variants else None, "seed": args.seed,
                 "batch_size": args.batch_size, "lr": args.lr, "terminal_lr": args.terminal_lr,
                 "lr_schedule": "cosine", "pair_budget": args.pairs, "clusters": len(ensemble.keys),
                 "parameters": sum(p.numel() for p in system.parameters()), "delta_bins": DELTA_STEPS + 1,
                 "score_loss_weight": 0.5, "holdout_shards": [path.name for path in holdout]}
        cursor = dict(shard=0, chunk=0, offset=0, pairs=0, step=0, pass_index=0)
    system.to(device)
    # The frozen starting system is the baseline on every chart.
    base = load_system(ensemble, setup["source"])[0].to(device).requires_grad_(False)
    optimizer = torch.optim.Adam(system.parameters(), lr=args.lr, foreach=True)
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])
    setup["device"] = str(device)
    write_json(args.output / "config.json", setup)

    def shard_order():
        seed = [args.seed, cursor["pass_index"]] if cursor["pass_index"] else args.seed
        return np.random.default_rng(seed).permutation(len(paths))

    def update_lr():
        optimizer.param_groups[0]["lr"] = cosine_auxiliary_lr(args.lr, cursor["pairs"], args.pairs, args.terminal_lr)

    monitor = Monitor(args.output)
    monitor.update({"status": "loading", "pid": os.getpid(), "positions_trained": cursor["pairs"]})
    totals = torch.zeros(6, device=device)
    measured = 0
    initial_pairs = cursor["pairs"]
    started = last_report = last_save = last_eval = time.monotonic()
    sampler = np.random.default_rng([args.seed, cursor["step"]])

    def measure(prefix, data):
        current, starting = evaluate(system, data, device), evaluate(base, data, device)
        return {**{f"{prefix}_{key}": value for key, value in current.items()},
                **{f"base_{prefix}_{key}": value for key, value in starting.items()}}

    def report(status="training"):
        nonlocal measured
        info = {"status": status, "positions_trained": cursor["pairs"], "global_step": cursor["step"],
                "effective_lr": optimizer.param_groups[0]["lr"], "data_pass": cursor["pass_index"] + 1,
                "positions_per_second": (cursor["pairs"] - initial_pairs) / max(time.monotonic() - started, 1e-6)}
        if measured:
            loss, delta_mae, delta_accuracy, score, score_mae, cross = (totals / measured).tolist()
            info.update(train_loss=loss, value_delta_mae=delta_mae, value_delta_accuracy=delta_accuracy,
                        value_score_loss=score, value_score_mae=score_mae, cross_cluster_pairs=cross)
            totals.zero_()
        monitor.update(info, event=bool(measured))
        measured = 0

    def save():
        state = {"model": system.state_dict(), "optimizer": optimizer.state_dict(),
                 "cursor": cursor.copy(), "setup": setup}
        atomic_checkpoint(checkpoint, state)
        export_clusters(system, ensemble, args.output, setup, cursor)
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})

    def prepare(encoder, variants, batch, seed):
        before, after, labels = encoder.chunk(batch, variants, seed)
        return before, after, labels, router(before), router(after)

    order = shard_order()
    update_lr()
    try:
        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            library = Path(stack.enter_context(TemporaryDirectory())) / "value_delta.so"
            compile_generator(library, Path(__file__).with_name("value_delta.c"))
            encoder = PairEncoder(library)
            variants = variant_pool(args.variants)
            held_out = holdout_set(holdout[:2], encoder, router)
            monitor.update({"positions_trained": cursor["pairs"], **measure("holdout", held_out)}, event=True)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            while cursor["pairs"] < args.pairs and not stopped.is_set():
                if cursor["shard"] == len(order):
                    cursor.update(shard=0, chunk=0, offset=0, pass_index=cursor["pass_index"] + 1)
                    order = shard_order()
                shard = int(order[cursor["shard"]])
                monitor.update({"active_file": paths[shard].name})
                seed = [args.seed, shard, cursor["pass_index"]]
                with closing(ordered_batches(paths[shard], POSITIONS_PER_CHUNK, cursor["chunk"] * POSITIONS_PER_CHUNK,
                                             seed, columns=("fen", "moves", "p_win"))) as rows:
                    batches = enumerate(rows, start=cursor["chunk"])

                    def submit():
                        entry = next(batches, None)
                        if entry is None:
                            return None
                        index, (batch, _) = entry
                        return pool.submit(prepare, encoder, variants, batch, [*seed, index])

                    pending = submit()
                    exhausted = pending is None
                    while pending is not None and cursor["pairs"] < args.pairs and not stopped.is_set():
                        before, after, labels, (left_slot, left_fixed, left_value), \
                            (right_slot, right_fixed, right_value) = pending.result()
                        pending = submit()
                        if cursor["offset"] == 0:
                            # Fresh positions, scored before the system trains on them.
                            monitor.update(measure("chunk", sample_positions(
                                (before, after, labels, (left_slot, left_fixed, left_value),
                                 (right_slot, right_fixed, right_value)), 256, sampler)))
                        for start in range(cursor["offset"], len(labels), args.batch_size):
                            count = min(args.batch_size, len(labels) - start, args.pairs - cursor["pairs"])
                            if stopped.is_set() or not count:
                                break
                            rows_ = slice(start, start + count)
                            tensors = [torch.from_numpy(np.ascontiguousarray(array[rows_])).to(device)
                                       for array in (before, after, labels, left_slot, left_fixed, left_value,
                                                     right_slot, right_fixed, right_value)]
                            left, right, targets, *routing = tensors
                            target, before_target, after_target = targets.unbind(dim=1)
                            optimizer.zero_grad(set_to_none=True)
                            # One forward over both boards of every pair.
                            both = system.values(torch.cat((left, right)), torch.cat((routing[0], routing[3])),
                                                 torch.cat((routing[1], routing[4])), torch.cat((routing[2], routing[5])))
                            before_score, after_score = both.chunk(2)
                            predicted = 1 - after_score - before_score
                            change = delta_loss(predicted, target)
                            absolute = score_loss(before_score, after_score, before_target, after_target)
                            loss = 0.5 * (change + absolute)
                            loss.backward()
                            optimizer.step()
                            with torch.no_grad():
                                scale = DELTA_STEPS / 2
                                totals.add_(torch.stack((
                                    loss.detach() * count, (predicted - target).abs().sum(),
                                    ((predicted * scale).round() == (target * scale).round()).sum(),
                                    absolute.detach() * count,
                                    0.5 * ((before_score - before_target).abs().sum() +
                                           (after_score - after_target).abs().sum()),
                                    (routing[0] != routing[3]).sum())))
                            measured += count
                            cursor.update(pairs=cursor["pairs"] + count, offset=start + count, step=cursor["step"] + 1)
                            update_lr()
                            now = time.monotonic()
                            if cursor["step"] == 1 or now - last_report >= 3:
                                report()
                                last_report = now
                            if now - last_eval >= args.eval_seconds:
                                current = evaluate(system, held_out, device)
                                monitor.update({f"holdout_{key}": value for key, value in current.items()})
                                last_eval = now
                            if now - last_save >= CHECKPOINT_SECONDS:
                                save()
                                last_save = now
                        if cursor["offset"] == len(labels):
                            cursor.update(chunk=cursor["chunk"] + 1, offset=0)
                            exhausted = pending is None
                    if exhausted:
                        cursor.update(shard=cursor["shard"] + 1, chunk=0)
            status = "interrupted" if stopped.is_set() else "completed"
            report(status)
            save()
            return status
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
