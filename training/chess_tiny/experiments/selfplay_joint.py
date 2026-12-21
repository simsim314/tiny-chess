"""Train the encoder, 4,096 legal move decoder, and both source heads together."""

from contextlib import ExitStack, closing
import os
import sqlite3
import time

import torch

from ..data import FEATURE_KEYS
from ..legal_list import legal_list_loss, legal_list_quality_penalties, source_square_losses
from ..monitor import Monitor, write_json
from ..selfplay import board_batch, load_setting, move_masks, pack_move_masks, source_model, stopping_signals
from ..selfplay_side import CHECKPOINT_SECONDS
from .selfplay_validation import JointHoldout
from ..train import atomic_checkpoint


class LabelledPositions:
    def __init__(self, window, device):
        self.window = window
        self.device = device
        self.latest = 0
        self.columns = {}

    def update(self, db, latest, batch_size):
        if latest == self.latest:
            return 0
        oldest = max(0, latest - self.window)
        first_new = max(oldest, self.latest)
        keep = max(0, self.latest - oldest)
        parts = {key: [value[-keep:]] if keep else [] for key, value in self.columns.items()}
        cursor = db.execute(
            "SELECT p.features, m.moves, p.baseline_side_illegal "
            "FROM position_legal_moves m JOIN positions p ON p.id = m.position_id "
            "WHERE m.position_id > ? AND m.position_id <= ? ORDER BY m.position_id",
            (first_new, latest),
        )
        added = 0
        while rows := cursor.fetchmany(batch_size):
            boards, masks, side_errors = zip(*rows)
            columns = board_batch(boards)
            columns.update(packed=pack_move_masks(masks), baseline_side=torch.tensor(side_errors, dtype=torch.bool))
            for key, tensor in columns.items():
                parts.setdefault(key, []).append(tensor.to(self.device))
            added += len(rows)
        self.columns = {key: torch.cat(part) for key, part in parts.items()}
        self.latest = latest
        return added


def joint_optimizer(model, saved, learning_rates):
    params = dict(model.named_parameters())
    side = [name for name in params if name.startswith("side.")]
    main = [name for name in params if name.startswith("source.classifier.")]
    rest = [name for name in params if name not in side and name not in main]
    groups = {"source_side": side, "source_main": main, "rest": rest}
    optimizer = torch.optim.Adam([
        {"name": group, "params": [params[name] for name in names],
         "param_names": names, "lr": learning_rates[group]}
        for group, names in groups.items()
    ], foreach=True)

    # Older joint checkpoints included the main classifier in the rest group.
    legacy_names = {**groups, "rest": [name for name in params if name not in side]}
    state_by_name = {}
    for group in saved["param_groups"]:
        names = group.get("param_names", legacy_names[group["name"]])
        for name, key in zip(names, group["params"], strict=True):
            if key in saved["state"]:
                state_by_name[name] = saved["state"][key]
    new = optimizer.state_dict()
    for group in new["param_groups"]:
        for name, key in zip(group["param_names"], group["params"], strict=True):
            if name in state_by_name:
                new["state"][key] = state_by_name[name]
    optimizer.load_state_dict(new)
    return optimizer


def train_stockfish_joint(args):
    if min(args.batch_size, args.window, args.helper_lr, args.main_lr, args.rest_lr) <= 0 or args.epochs < 0:
        raise ValueError("Use positive batch size, window and learning rates, and a nonnegative pass limit.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    model, checkpoint = source_model(args.checkpoint)
    baseline_sha = checkpoint["stockfish_baseline_sha256"]
    progress = checkpoint["stockfish_progress"]
    model.requires_grad_(True).to(device).train()
    learning_rates = {"source_side": args.helper_lr, "source_main": args.main_lr, "rest": args.rest_lr}
    optimizer = joint_optimizer(model, checkpoint["optimizer"], learning_rates)
    setup = dict(checkpoint["setup"])
    setup["config"] = {**setup["config"], "frozen_encoder": False, "source_updates_shared_encoder": True}
    source_weight = setup["source_loss_weights"]["illegal_source"]
    helper_weight = source_weight * setup["source_head_weights"]["side"]
    list_weights = setup.get("list_loss_weights", {"balanced_bce": 1.0, "precision": 0.25, "exact_list": 0.25})
    setup.update(source_loss_weights={"illegal_source": source_weight, "recorded_source": 0.0},
                 list_loss_weights=list_weights)
    bits = torch.tensor([1 << bit for bit in range(8)], dtype=torch.uint8, device=device)
    data = LabelledPositions(args.window, device)
    step = progress["global_step"]
    epoch = progress["epoch"]
    processed = progress["positions_trained"]
    original_processed = processed
    start = time.monotonic()
    limit = epoch + args.epochs if args.epochs else None
    last_save = None

    args.output.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(args.output)
    with ExitStack() as stack:
        stopped = stopping_signals(stack)
        path = (args.data / "positions.sqlite3").resolve()
        db = stack.enter_context(closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)))
        config = load_setting(db, "config")
        if config["baseline_sha256"] != baseline_sha:
            raise ValueError("The tuned checkpoint differs from the dataset baseline.")
        write_json(args.output / "config.json", {**config, "architecture": "stockfish-side-finetune",
                                                 "stage": "joint_legality", "learning_rates": learning_rates,
                                                 "window": args.window, "source_weight": source_weight,
                                                 "helper_weight": helper_weight, "list_weights": list_weights})
        monitor.update({**progress, "status": "training", "device": str(device), "pid": os.getpid(),
                        "training_stage": "stockfish_joint_legality", "fresh_positions": 0,
                        "fresh_parallel_illegal": None})

        holdout = JointHoldout(db, args.baseline, baseline_sha, device, args.output)
        holdout.report(model, step, epoch, processed)
        next_validation = time.monotonic() + 60

        def save():
            atomic_checkpoint(args.output / "last.pt", {
                "model": model.state_dict(), "setup": setup, "optimizer": optimizer.state_dict(),
                "learning_rates": learning_rates, "training_stage": "stockfish_joint_legality",
                "stockfish_baseline_sha256": baseline_sha, "stockfish_progress": monitor.state.copy(),
            })
            monitor.update({"checkpoint_pass": epoch})

        while not stopped.is_set() and (limit is None or epoch < limit):
            latest = db.execute("SELECT max(position_id) FROM position_legal_moves").fetchone()[0] or 0
            if not latest:
                monitor.update({})
                stopped.wait(2)
                continue
            added = data.update(db, latest, args.batch_size)
            count = len(data.columns["packed"])
            if count < args.batch_size:
                monitor.update({"positions_collected": latest, "labelled_window": count})
                stopped.wait(2)
                continue
            totals = torch.zeros(8, device=device)
            generator = torch.Generator(device=device).manual_seed(config["seed"] + epoch)
            seen = 0
            for indices in torch.randperm(count, generator=generator, device=device).split(args.batch_size):
                if stopped.is_set():
                    break
                columns = data.columns
                batch = {key: columns[key][indices] for key in FEATURE_KEYS}
                legal = move_masks(columns["packed"][indices], bits)
                decoder, main, helper = model(batch)
                bce = legal_list_loss(decoder, legal)
                precision, exact = legal_list_quality_penalties(decoder, legal)
                decoder_loss = (list_weights["balanced_bce"] * bce + list_weights["precision"] * precision
                                + list_weights["exact_list"] * exact)
                _, main_loss, main_errors = source_square_losses(main, None, legal)
                _, helper_loss, helper_errors = source_square_losses(helper, None, legal)
                loss = decoder_loss + source_weight * main_loss + helper_weight * helper_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                with torch.no_grad():
                    exact_rate = ((decoder >= 0) == legal.flatten(1)).all(dim=1).float().mean()
                    totals += len(indices) * torch.stack((loss, decoder_loss, main_loss, helper_loss,
                                                          main_errors[0], helper_errors[0], exact_rate,
                                                          columns["baseline_side"][indices].float().mean()))
                seen += len(indices)
                step += 1
                if time.monotonic() >= next_validation:
                    holdout.report(model, step, epoch + 1, processed + seen)
                    next_validation += 60

            if not seen:
                break
            losses = totals.tolist()
            epoch += 1
            processed += seen
            monitor.update({"epoch": epoch, "global_step": step, "positions": seen, "positions_collected": latest,
                            "positions_trained": processed, "labelled_window": count, "new_labelled_positions": added,
                            "train_loss": losses[0] / seen, "decoder_loss": losses[1] / seen,
                            "main_source_loss": losses[2] / seen, "helper_loss": losses[3] / seen,
                            "main_illegal": round(losses[4]), "parallel_illegal": round(losses[5]),
                            "decoder_exact_rate": losses[6] / seen, "baseline_side_illegal": round(losses[7]),
                            "positions_per_second": (processed - original_processed)
                            / max(time.monotonic() - start, 1e-6)}, event=True)
            if last_save is None or time.monotonic() - last_save >= CHECKPOINT_SECONDS:
                save()
                last_save = time.monotonic()

        monitor.update({"status": "interrupted" if stopped.is_set() else "completed"})
        if last_save is not None:
            save()
