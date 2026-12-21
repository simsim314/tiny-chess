"""Train the position autoencoder on the downloaded ChessBench FEN column."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import islice
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from ..chessbench_input import board_features, held_out
from ..monitor import Monitor, write_json
from .reconstruction import LOSS_NAMES, METRICS, PositionReconstruction, reconstruction_counts, reconstruction_losses
from ..selfplay import stopping_signals
from ..train import atomic_checkpoint, trim_history
from ..train_chessbench import ordered_batches


SEED = 314
LOSS_WEIGHTS = (0.5, 1 / 6, 1 / 6, 1 / 6)
CHECKPOINT_SECONDS = 300
VALIDATION_SECONDS = 60


def shard_order(size, pass_index):
    seed = np.random.SeedSequence([SEED, pass_index]) if pass_index else SEED
    return np.random.default_rng(seed).permutation(size).tolist()


def position_batches(path, batch_size, offset, shard, pass_index, remaining):
    seed = np.random.SeedSequence([SEED, shard, pass_index] if pass_index else [SEED, shard])
    for batch, end in ordered_batches(path, batch_size, offset, seed, columns=("fen",)):
        raw = batch["fen"].to_pylist()
        fens = [fen for fen in raw if not held_out(fen)]
        if remaining is not None and len(fens) >= remaining:
            if len(fens) > remaining:
                rows = (i for i, fen in enumerate(raw, end - len(raw) + 1) if not held_out(fen))
                end = next(islice(rows, remaining - 1, None))
            yield board_features(fens[:remaining]), end
            return
        yield (board_features(fens) if fens else None), end
        if remaining is not None:
            remaining -= len(fens)


def validation_fens(paths):
    seen = set()
    result = []
    for path in paths[:4]:
        added = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["fen"]):
            for fen in batch.column(0).to_pylist():
                if held_out(fen) and fen not in seen:
                    result.append(fen)
                    seen.add(fen)
                    added += 1
                    if added == 1024:
                        break
            if added == 1024:
                break
    if not result:
        raise ValueError("No held-out FENs in the first ChessBench shards.")
    return result


def on_device(features, device):
    return {key: torch.from_numpy(value).to(device) for key, value in features.items()}


class Metrics:
    def __init__(self, device):
        self.numerator = torch.zeros(len(METRICS), dtype=torch.int64, device=device)
        self.denominator = torch.zeros_like(self.numerator)
        self.losses = torch.zeros(len(LOSS_NAMES), device=device)
        self.positions = 0

    @torch.no_grad()
    def add(self, logits, batch, losses):
        numerator, denominator = reconstruction_counts(logits, batch)
        self.numerator += numerator
        self.denominator += denominator
        count = len(batch["turn"])
        self.losses += losses.detach() * count
        self.positions += count

    def report(self):
        counts = self.denominator.tolist()
        accuracy = {name: hits / total if total else None
                    for name, hits, total in zip(METRICS, self.numerator.tolist(), counts, strict=True)}
        losses = [value / self.positions for value in self.losses.tolist()]
        return {"positions": self.positions, "ep_positions": counts[7], **accuracy,
                "loss": sum(weight * value for weight, value in zip(LOSS_WEIGHTS, losses, strict=True)),
                "losses": dict(zip(LOSS_NAMES, losses, strict=True))}


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    try:
        measured = Metrics(device)
        for batch in batches:
            logits = model(batch)
            measured.add(logits, batch, reconstruction_losses(logits, batch))
        return measured.report()
    finally:
        model.train()


def train_reconstruction(args):
    if args.batch_size <= 0 or args.lr <= 0:
        raise ValueError("Use a positive batch size and learning rate.")
    if args.additional_positions is not None and args.additional_positions <= 0:
        raise ValueError("The additional position count must be positive.")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    manifest = json.loads((args.data / "download-manifest.json").read_text())
    paths = [args.data / shard["name"] for shard in manifest["shards"]]
    if any(not path.is_file() for path in paths):
        raise ValueError("The verified ChessBench shards must be available.")
    if not paths:
        raise ValueError("The dataset must contain at least one shard.")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "last.pt"
    if checkpoint.exists() and not args.resume:
        raise FileExistsError(f"Use --resume to continue {checkpoint}.")
    model = PositionReconstruction().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=True)
    cursor = {"pass": 0, "shard": 0, "row": 0, "positions": 0, "step": 0}
    target = target_start = None
    if args.resume:
        saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
        if saved["setup"]["architecture"] != model.architecture or saved["setup"]["dataset"] != manifest["dataset"]:
            raise ValueError("The checkpoint does not belong to this position reconstruction run.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        optimizer.param_groups[0]["lr"] = args.lr
        cursor = saved["cursor"]
        target = saved["setup"].get("target_positions")
        target_start = saved["setup"].get("target_start_positions")
        encoder_init = saved["setup"]["encoder_init"]
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])
    else:
        encoder_init = str(args.encoder_init.resolve()) if args.encoder_init else None
        if args.encoder_init:
            source = torch.load(args.encoder_init, weights_only=True, mmap=True, map_location="cpu")
            model.initialize_encoder(source["model"])

    if args.additional_positions is not None:
        target_start = cursor["positions"]
        target = target_start + args.additional_positions
    cursor.setdefault("pass", 0)
    order = shard_order(len(paths), cursor["pass"])
    config = {"architecture": model.architecture, "dataset": manifest["dataset"], "device": str(device),
              "encoder_init": encoder_init, "encoder_blocks": 10, "lr": args.lr,
              "decoder_widths": list(model.decoder_widths), "total_shards": len(paths),
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "checkpoint_seconds": CHECKPOINT_SECONDS, "validation_seconds": VALIDATION_SECONDS,
              "target_positions": target, "target_start_positions": target_start,
              "loss_weights": dict(zip(LOSS_NAMES, LOSS_WEIGHTS, strict=True))}
    write_json(args.output / "config.json", config)
    monitor = Monitor(args.output)
    monitor.update({"status": "loading", "pid": os.getpid(), "positions_trained": cursor["positions"]})
    weights = torch.tensor(LOSS_WEIGHTS, device=device)

    try:
        fens = validation_fens(paths)
        validation = [on_device(board_features(fens[i:i + args.batch_size]), device)
                      for i in range(0, len(fens), args.batch_size)]
        monitor.update({"validation": evaluate(model, validation, device)})
        measured = Metrics(device)
        started = last_save = last_report = last_validation = time.monotonic()
        initial_positions = cursor["positions"]

        def publish(status="training"):
            nonlocal measured
            values = {"status": status, "positions_trained": cursor["positions"], "global_step": cursor["step"],
                      "pass": cursor["pass"] + 1,
                      "completed_shards": cursor["shard"], "shard_row": cursor["row"],
                      "active_file": paths[order[cursor["shard"]]].name if cursor["shard"] < len(order) else None,
                      "positions_per_second": (cursor["positions"] - initial_positions)
                      / max(time.monotonic() - started, 1e-6)}
            if measured.positions:
                result = measured.report()
                values.update(train_loss=result["loss"], reconstruction=result)
                measured = Metrics(device)
            monitor.update(values, event="train_loss" in values)

        def save():
            atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                           "cursor": cursor.copy(), "setup": config})
            monitor.update({"checkpoint_at": monitor.state["updated_at"]})

        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            pass_start = cursor["positions"] if cursor["shard"] == cursor["row"] == 0 else None
            if args.additional_positions is not None:
                save()
            while not stopped.is_set() and (target is None or cursor["positions"] < target):
                if cursor["shard"] == len(paths):
                    if target is None:
                        break
                    if cursor["positions"] == pass_start:
                        raise ValueError("The dataset has no positions eligible for training.")
                    pass_start = cursor["positions"]
                    cursor.update({"pass": cursor["pass"] + 1, "shard": 0, "row": 0})
                    order = shard_order(len(paths), cursor["pass"])
                shard = order[cursor["shard"]]
                remaining = None if target is None else target - cursor["positions"]
                batches = position_batches(paths[shard], args.batch_size, cursor["row"], shard, cursor["pass"], remaining)
                pending = pool.submit(next, batches, None)
                while not stopped.is_set() and (entry := pending.result()) is not None:
                    pending = pool.submit(next, batches, None)
                    prepared, row = entry
                    cursor["row"] = row
                    if prepared is None:
                        continue
                    batch = on_device(prepared, device)
                    logits = model(batch)
                    losses = reconstruction_losses(logits, batch)
                    loss = weights @ losses
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite reconstruction loss at {paths[shard].name}:{row}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    measured.add(logits, batch, losses)
                    cursor["positions"] += len(batch["turn"])
                    cursor["step"] += 1
                    now = time.monotonic()
                    if now - last_validation >= VALIDATION_SECONDS:
                        monitor.update({"validation": evaluate(model, validation, device)}, event=True)
                        last_validation = now
                    if now - last_report >= 3 or cursor["step"] == 1:
                        publish()
                        last_report = now
                    if now - last_save >= CHECKPOINT_SECONDS or cursor["step"] == 1:
                        save()
                        last_save = now
                if not stopped.is_set() and (target is None or cursor["positions"] < target):
                    cursor["shard"] += 1
                    cursor["row"] = 0
            if target is not None and cursor["positions"] == target:
                monitor.update({"validation": evaluate(model, validation, device)})
            publish("interrupted" if stopped.is_set() else "completed")
            save()
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
