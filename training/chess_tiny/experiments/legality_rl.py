"""Legality-only post-training: exact expected reward or on-policy RLOO.

This module never starts training on import. The new `rl` CLI command is the
only entry point. It does not interact with the running supervised process.
Source and destination choices have separate legality rewards. Invalid sources
receive no extra destination penalty. All promotions are to queens.
No game outcomes, recorded move labels, evaluations, or material scores are used.
"""

from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import threading
import time

import chess
import numpy as np
import torch
from torch.nn import functional as F

from ..data import FEATURE_KEYS, decode_board
from ..model import ModelConfig, TinyChess
from ..monitor import Monitor, write_json
from ..train import atomic_checkpoint, trim_history


def policy_log_probabilities(model: TinyChess, batch: dict):
    """Unmasked log P(from | position) and log P(to | position, from).

    Square order is rank * 8 + file. All 4,096 coordinate pairs participate in
    normalization, including empty/opponent source squares and illegal targets.
    Destination logits are conditioned on each candidate source separately.
    """
    hidden = model.encode(batch)
    size, width = hidden.shape
    from_file, from_rank = (F.log_softmax(value, dim=-1) for value in model.source_logits(hidden))
    source_logp = (from_rank[:, :, None] + from_file[:, None, :]).reshape(size, 64)
    sources = torch.arange(64, device=hidden.device).repeat(size)
    states = hidden[:, None, :].expand(size, 64, width).reshape(size * 64, width)
    to_file, to_rank = (F.log_softmax(value, dim=-1)
                        for value in model.destination_logits(states, sources))
    destination_logp = (to_rank[:, :, None] + to_file[:, None, :]).reshape(size, 64, 64)
    return source_logp, destination_logp


def joint_log_probabilities(model: TinyChess, batch: dict) -> torch.Tensor:
    source_logp, destination_logp = policy_log_probabilities(model, batch)
    return source_logp[:, :, None] + destination_logp


def legal_action_mask(board: chess.Board) -> torch.Tensor:
    """Rules oracle, including checks, castling, en passant, and queen promotion."""
    if type(board) is not chess.Board or board.chess960 or not board.is_valid():
        raise ValueError("The legality oracle requires a valid standard chess board.")
    mask = torch.zeros((64, 64), dtype=torch.bool)
    for move in board.legal_moves:
        if move.promotion in (None, chess.QUEEN):
            mask[move.from_square, move.to_square] = True
    return mask


class LegalityOracle:
    """A bounded cache of masks for positions in the existing training dataset."""
    def __init__(self, positions: dict, capacity: int = 4096):
        if capacity < 1:
            raise ValueError("Oracle cache capacity must be positive.")
        self.positions, self.capacity = positions, capacity
        self.cache = OrderedDict()

    def batch(self, indices: torch.Tensor, device) -> torch.Tensor:
        masks = []
        for index in indices.tolist():
            if index not in self.cache:
                board = decode_board({key: self.positions[key][index].numpy() for key in FEATURE_KEYS})
                mask = legal_action_mask(board)
                if not mask.any():
                    raise ValueError(f"Training position {index} is terminal and has no legal action.")
                self.cache[index] = mask
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(index)
            masks.append(self.cache[index])
        return torch.stack(masks).to(device)


def exact_legality_losses(source_logp, destination_logp, legal):
    """Separate invalid-source and invalid-destination probability losses.

    Each valid source gets equal destination training weight. Source probability
    does not weight this loss, so the from head cannot evade difficult to rows.
    Invalid sources receive no destination loss. Distributions stay unmasked.
    """
    valid_source = legal.any(dim=-1)
    from_legal = source_logp.exp().masked_fill(~valid_source, 0).sum(dim=-1)
    to_legal = destination_logp.exp().masked_fill(~legal, 0).sum(dim=-1)
    from_loss = (1 - from_legal).mean()
    to_loss = ((1 - to_legal).masked_fill(~valid_source, 0).sum(dim=-1)
               / valid_source.sum(dim=-1).clamp_min(1)).mean()
    return from_loss, to_loss


def rloo_legality_losses(source_logp, destination_logp, legal, samples: int = 8):
    """Independent source/destination RLOO groups and one fresh on-policy update.

    No reward standard-deviation normalization, clipping, reference model, or
    learned critic is needed for this single-update contextual-bandit variant.
    """
    if samples < 2:
        raise ValueError("RLOO needs at least two independent samples per position.")
    valid_source = legal.any(dim=-1)

    def group_loss(logp, reward_mask):
        with torch.no_grad():
            actions = torch.multinomial(logp.detach().exp(), samples, replacement=True)
            rewards = reward_mask.gather(1, actions).to(logp.dtype) * 2 - 1
            baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (samples - 1)
            advantages = rewards - baseline
            mixed = rewards.max(dim=1).values != rewards.min(dim=1).values
        return -(advantages * logp.gather(1, actions)).mean(dim=-1), mixed

    from_values, from_mixed = group_loss(source_logp, valid_source)
    rows, sources = valid_source.nonzero(as_tuple=True)
    to_by_position = source_logp.new_zeros(len(source_logp))
    if len(rows):
        # Each valid source has its own 64-destination policy and reward group.
        to_values, to_mixed = group_loss(destination_logp[rows, sources], legal[rows, sources])
        to_by_position = to_by_position.scatter_add(0, rows, to_values)
        to_by_position = to_by_position / valid_source.sum(dim=-1).clamp_min(1)
        to_mixed_fraction = to_mixed.float().mean().item()
    else:
        to_mixed_fraction = 0.0
    return from_values.mean(), to_by_position.mean(), {
        "from_mixed_group_fraction": from_mixed.float().mean().item(),
        "to_mixed_group_fraction": to_mixed_fraction}


@torch.no_grad()
def legality_metrics(source_logp, destination_logp, legal):
    valid_source = legal.any(dim=-1)
    from_legal = source_logp.exp().masked_fill(~valid_source, 0).sum(dim=-1)
    to_legal = destination_logp.exp().masked_fill(~legal, 0).sum(dim=-1)
    mean_to_legal = (to_legal.masked_fill(~valid_source, 0).sum(dim=-1)
                     / valid_source.sum(dim=-1).clamp_min(1))
    legal_probability = (source_logp.exp() * to_legal).sum(dim=-1)
    sources = source_logp.argmax(dim=-1)
    rows = torch.arange(len(sources), device=source_logp.device)
    targets = destination_logp[rows, sources].argmax(dim=-1)
    source_ok = valid_source[rows, sources]
    raw_ok = legal[rows, sources, targets]
    valid_count = source_ok.sum()
    return {"from_legal_probability": from_legal.mean().item(),
            "to_legal_probability": mean_to_legal.mean().item(),
            "expected_from_reward": (2 * from_legal - 1).mean().item(),
            "expected_to_reward": (2 * mean_to_legal - 1).mean().item(),
            "legal_probability": legal_probability.mean().item(),
            "expected_move_reward": (2 * legal_probability - 1).mean().item(),
            "raw_from_legal_rate": source_ok.float().mean().item(),
            "raw_legal_rate": raw_ok.float().mean().item(),
            "raw_illegal_rate": (~raw_ok).float().mean().item(),
            "raw_from_illegal_rate": (~source_ok).float().mean().item(),
            "raw_to_legal_rate_given_valid_from": (raw_ok.sum() / valid_count.clamp_min(1)).item(),
            "raw_to_illegal_rate_given_valid_from": ((source_ok & ~raw_ok).sum() / valid_count).item() if valid_count else None,
            "valid_raw_sources": int(valid_count.item())}


def _load_positions(path):
    # Deliberately never load from_square, to_square, promotion, or game outcome.
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata["format_version"] != 1:
            raise ValueError("Unsupported dataset format.")
        positions = {key: torch.from_numpy(archive[key].copy()) for key in FEATURE_KEYS}
    if not len(positions["turn"]):
        raise ValueError("The position dataset is empty.")
    return positions, metadata


def run_legality_rl(args):
    """Explicit launch only. This function is never called by SFT."""
    stopped = threading.Event()
    old_handlers = {sig: signal.signal(sig, lambda *_: stopped.set())
                    for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return _run(args, stopped)
    except BaseException as error:
        progress = args.output / "progress.json"
        if progress.exists():
            monitor = Monitor(args.output)
            monitor.state = json.loads(progress.read_text())
            if monitor.state.get("training_stage") == "legality_rl" and monitor.state.get("pid") == os.getpid():
                monitor.update({"status": "failed", "error": str(error)})
        raise
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def _run(args, stopped):
    learning_rate = args.lr if args.lr is not None else 0.0001
    if min(args.steps, args.batch_size, learning_rate, args.threads, args.log_every,
           args.checkpoint_seconds, args.cache_positions) <= 0:
        raise ValueError("RL numeric options must be positive.")
    if args.method not in ("exact", "rloo") or (args.method == "rloo" and args.samples < 2):
        raise ValueError("Choose exact or RLOO with at least two samples.")
    if args.from_weight < 0 or args.to_weight < 0 or args.from_weight + args.to_weight == 0:
        raise ValueError("Loss weights must be nonnegative and at least one must be positive.")
    if not args.resume and args.output.resolve() == args.checkpoint.resolve().parent:
        raise ValueError("Use a separate output directory to preserve the initial checkpoint.")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError("RL output is nonempty; use a new directory or explicitly resume.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    positions, metadata = _load_positions(args.data)
    digest = sha256()
    with args.data.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    dataset_hash = digest.hexdigest()
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    source_setup = saved["setup"]
    if source_setup.get("dataset_sha256") != dataset_hash:
        raise ValueError("Use the same dataset as the initialization/resume checkpoint.")
    if source_setup.get("player") != metadata["player"]:
        raise ValueError("Checkpoint player and position dataset do not match.")
    model = TinyChess(ModelConfig(**source_setup["config"])).to(device).train()
    model.load_state_dict(saved["model"])
    # New optimizer for the new objective, with zero weight decay: legality only.
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    first_step, processed = 1, 0
    if args.resume:
        if source_setup.get("training_stage") != "legality_rl" or source_setup.get("method") != args.method:
            raise ValueError("Resume requires an RL checkpoint using the same method.")
        if source_setup["batch_size"] != args.batch_size or source_setup["samples"] != args.samples:
            raise ValueError("Keep batch size and sample count unchanged on resume.")
        if source_setup["from_weight"] != args.from_weight or source_setup["to_weight"] != args.to_weight:
            raise ValueError("Keep source and destination weights unchanged on resume.")
        optimizer.load_state_dict(saved["optimizer"])
        # Keep Adam's moments and step counts while honoring an explicit LR change.
        if args.lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        first_step, processed = saved["step"] + 1, saved["positions_trained"]
        torch.set_rng_state(saved["rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in saved:
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng_state"]])
        if first_step > args.steps:
            raise ValueError("Increase --steps beyond the saved RL step.")
    size = len(positions["turn"])
    setup = {"training_stage": "legality_rl", "method": args.method,
             "config": model.config_dict(), "player": metadata["player"],
             "parameters": sum(parameter.numel() for parameter in model.parameters()),
             "dataset": str(args.data.resolve()), "dataset_sha256": dataset_hash,
             "initial_checkpoint": source_setup.get("initial_checkpoint", str(args.checkpoint.resolve())) if args.resume else str(args.checkpoint.resolve()),
             "train_samples": size, "steps": args.steps, "batch_size": args.batch_size,
             "samples": args.samples, "lr": optimizer.param_groups[0]["lr"], "seed": args.seed,
             "reward": {"legal_source": 1, "illegal_source": -1,
                        "legal_destination_given_valid_source": 1, "illegal_destination_given_valid_source": -1},
             "from_weight": args.from_weight, "to_weight": args.to_weight,
             "checkpoint_seconds": args.checkpoint_seconds,
             "device": str(device)}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        trim_history(args.output / "metrics.jsonl", "step", first_step - 1)
        trim_history(args.output / "events.jsonl", "step", first_step - 1)
    else:
        (args.output / "events.jsonl").write_text("")
    write_json(args.output / "config.json", setup)
    oracle = LegalityOracle(positions, args.cache_positions)
    monitor = Monitor(args.output)
    monitor.update({"status": "training", "training_stage": "legality_rl", "method": args.method,
                    "step": first_step - 1, "steps": args.steps, "positions_trained": processed,
                    "unique_positions": size, "lr": optimizer.param_groups[0]["lr"],
                    "checkpoint_seconds": args.checkpoint_seconds, "pid": os.getpid()})
    initial_processed = processed
    started = last_save = time.monotonic()
    print(json.dumps(setup), flush=True)

    def save(step, metrics):
        nonlocal last_save
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "setup": setup,
                      "step": step, "positions_trained": processed, "rng_state": torch.get_rng_state(),
                      "metrics": metrics}
        if device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        atomic_checkpoint(args.output / "last.pt", checkpoint)
        last_save = time.monotonic()
        monitor.update({"last_checkpoint": str((args.output / "last.pt").resolve()),
                        "checkpoint_at": datetime.now(timezone.utc).isoformat()})

    with (args.output / "metrics.jsonl").open("a" if args.resume else "w") as log:
        for step in range(first_step, args.steps + 1):
            # Uniformly sample existing player positions, with replacement.
            indices = torch.randint(size, (args.batch_size,))
            batch = {key: value.index_select(0, indices).to(device) for key, value in positions.items()}
            legal = oracle.batch(indices, device)
            optimizer.zero_grad(set_to_none=True)
            source_logp, destination_logp = policy_log_probabilities(model, batch)
            metrics = legality_metrics(source_logp, destination_logp, legal)
            if args.method == "exact":
                from_loss, to_loss = exact_legality_losses(source_logp, destination_logp, legal)
            else:
                from_loss, to_loss, sampled_metrics = rloo_legality_losses(source_logp, destination_logp, legal, args.samples)
                metrics.update(sampled_metrics)
            loss = args.from_weight * from_loss + args.to_weight * to_loss
            metrics.update({"from_loss": from_loss.item(), "to_loss": to_loss.item()})
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite legality RL loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            processed += args.batch_size
            record = {"step": step, "positions_trained": processed, "train_loss": loss.item(), **metrics}
            log.write(json.dumps(record) + "\n")
            if step % args.log_every == 0 or step == args.steps or stopped.is_set():
                log.flush()
                monitor.update({**record, "positions_per_second": (processed - initial_processed) / max(time.monotonic() - started, 0.001)}, event=True)
                print(json.dumps(record), flush=True)
            if time.monotonic() - last_save >= args.checkpoint_seconds or step == args.steps or stopped.is_set():
                save(step, record)
            if stopped.is_set():
                monitor.update({"status": "interrupted"})
                return setup
    monitor.update({"status": "completed"})
    return setup
