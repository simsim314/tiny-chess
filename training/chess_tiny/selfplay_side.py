"""Update only the parallel source head with legality from Stockfish self-play."""

from contextlib import ExitStack, closing
import math
import os
import sqlite3
import time

import numpy as np
import torch

from .legal_list import square_choice_penalties
from .monitor import Monitor, write_json
from .selfplay import board_batch, checkpoint_digest, load_setting, source_model, stopping_signals
from .train import atomic_checkpoint


BATCH_SIZE = 4096
CHECKPOINT_SECONDS = 300


class RecentPositions:
    def __init__(self, window, device):
        self.window = window
        self.last_id = 0
        self.features = torch.empty((0, 32), device=device)
        self.allowed = torch.empty((0, 64), dtype=torch.bool, device=device)
        self.baseline = torch.empty(0, dtype=torch.bool, device=device)

    @torch.no_grad()
    def update(self, db, model, latest_id):
        device = self.features.device
        oldest_id = max(0, latest_id - self.window)
        first_new_id = max(self.last_id, oldest_id)
        added = latest_id - first_new_id
        if not added:
            return {}

        features = [self.features[-(first_new_id - oldest_id):]] if first_new_id > oldest_id else []
        allowed = [self.allowed[-(first_new_id - oldest_id):]] if features else []
        baseline = [self.baseline[-(first_new_id - oldest_id):]] if features else []
        new_errors = torch.zeros((), dtype=torch.int64, device=device)
        new_baseline_errors = 0
        rows_seen = 0
        cursor = db.execute(
            "SELECT features, legal_sources, baseline_side_illegal FROM positions "
            "WHERE id > ? AND id <= ? ORDER BY id", (first_new_id, latest_id),
        )
        while rows := cursor.fetchmany(BATCH_SIZE):
            packed_boards, packed_masks, baseline_errors = zip(*rows)
            batch = {key: value.to(device) for key, value in board_batch(packed_boards).items()}
            features.append(model.source.features(model.encode(batch), batch))
            mask_bytes = np.frombuffer(b"".join(packed_masks), dtype=np.uint8).reshape(-1, 8)
            mask = np.unpackbits(mask_bytes, axis=1, bitorder="little").astype(bool)
            allowed.append(torch.from_numpy(mask).to(device))
            baseline.append(torch.tensor(baseline_errors, dtype=torch.bool, device=device))
            new_errors += illegal_count(model.side(features[-1]), allowed[-1])
            new_baseline_errors += sum(baseline_errors)
            rows_seen += len(rows)
        if rows_seen != added:
            raise RuntimeError(f"Expected {added} committed positions, read {rows_seen}.")
        self.features = torch.cat(features)
        self.allowed = torch.cat(allowed)
        self.baseline = torch.cat(baseline)
        self.last_id = latest_id
        return {"fresh_positions": added, "fresh_baseline_illegal": new_baseline_errors,
                "fresh_parallel_illegal": int(new_errors)}


def illegal_count(logits, allowed):
    return (~allowed.gather(1, logits.argmax(dim=1, keepdim=True))).sum()


def train_stockfish_side(args):
    if args.window <= 0 or args.epochs < 0:
        raise ValueError("Use a positive window and a nonnegative epoch count.")
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    model, checkpoint = source_model(args.resume or args.checkpoint)
    baseline_sha = checkpoint_digest(args.checkpoint)
    if args.resume and checkpoint.get("stockfish_baseline_sha256") != baseline_sha:
        raise ValueError("The resume checkpoint came from a different source baseline.")

    model.requires_grad_(False).to(device).eval()
    model.side.requires_grad_(True)
    optimizer_state = checkpoint["optimizer"]
    group = next(group for group in optimizer_state["param_groups"] if group["name"] == "source_side")
    optimizer = torch.optim.Adam(model.side.parameters(), lr=group["lr"], foreach=True)
    side_state = {key: optimizer_state["state"][key] for key in group["params"]
                  if key in optimizer_state["state"]}
    optimizer.load_state_dict({"param_groups": [group], "state": side_state})
    params = list(model.side.parameters())

    args.output.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(args.output)
    start = checkpoint["stockfish_progress"] if args.resume else {}
    epoch = start.get("epoch", 0)
    positions_trained = start.get("positions_trained", 0)
    global_step = start.get("global_step", 0)
    latest_save = None
    data = RecentPositions(args.window, device)
    run_start = time.monotonic()

    with ExitStack() as stack:
        stopped = stopping_signals(stack)
        path = (args.data / "positions.sqlite3").resolve()
        db = stack.enter_context(closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)))
        config = load_setting(db, "config")
        if config["baseline_sha256"] != baseline_sha:
            raise ValueError("The frozen source checkpoint differs from the Stockfish audit baseline.")
        write_json(args.output / "config.json", {**config, "architecture": "stockfish-side-finetune",
                                                 "learning_rate": group["lr"], "window": args.window})
        monitor.update({**start, "status": "training", "pid": os.getpid(), "device": str(device),
                        "epochs": args.epochs})

        def save():
            atomic_checkpoint(args.output / "last.pt", {
                "model": model.state_dict(), "setup": checkpoint["setup"],
                "optimizer": optimizer.state_dict(), "learning_rates": {"source_side": group["lr"]},
                "verified_legal_list": checkpoint.get("verified_legal_list"),
                "training_stage": "stockfish_side_legality", "stockfish_baseline_sha256": baseline_sha,
                "stockfish_progress": monitor.state.copy(),
            })

        while not stopped.is_set() and (not args.epochs or epoch < args.epochs):
            stats = load_setting(db, "progress")
            latest = stats["positions"] if stats else 0
            if not latest:
                monitor.update({"positions_collected": 0})
                stopped.wait(2)
                continue

            fresh = data.update(db, model, latest)
            if not epoch and not args.resume:
                fresh = {}
            count = len(data.features)
            total_loss = torch.zeros((), device=device)
            generator = torch.Generator(device=device).manual_seed(config["seed"] + epoch)
            for indices in torch.randperm(count, generator=generator, device=device).split(BATCH_SIZE):
                logits = model.side(data.features[indices])
                _, illegal, penalties, _ = square_choice_penalties(logits, data.allowed[indices])
                if illegal.any():
                    optimizer.zero_grad(set_to_none=True)
                    loss = (penalties * illegal).mean() / math.log(64)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    total_loss += loss.detach() * len(indices)
                    global_step += 1

            with torch.no_grad():
                errors = sum(illegal_count(model.side(features), allowed)
                             for features, allowed in zip(data.features.split(BATCH_SIZE),
                                                          data.allowed.split(BATCH_SIZE), strict=True))
            epoch += 1
            positions_trained += count
            monitor.update({**fresh, "epoch": epoch, "global_step": global_step,
                            "positions": count, "positions_collected": latest, "positions_trained": positions_trained,
                            "baseline_side_illegal": int(data.baseline.sum()), "parallel_illegal": int(errors),
                            "train_loss": float(total_loss / count),
                            "positions_per_second": (positions_trained - start.get("positions_trained", 0))
                            / max(time.monotonic() - run_start, 1e-6)}, event=True)
            if latest_save is None or time.monotonic() - latest_save >= CHECKPOINT_SECONDS:
                save()
                latest_save = time.monotonic()
                monitor.update({"checkpoint_pass": epoch})
            if not int(errors) and not fresh and not args.epochs:
                stopped.wait(2)

        monitor.update({"status": "interrupted" if stopped.is_set() else "completed"})
        if latest_save is not None:
            save()
            monitor.update({"checkpoint_pass": epoch})
