"""Train on all player moves, with live metrics and timed resumable checkpoints."""

from hashlib import sha256
import json
import os
from pathlib import Path
import random
import signal
import threading
import time

import numpy as np
import torch

from .data import DTYPES
from .model import ModelConfig, TinyChess, move_loss
from .monitor import Monitor, check_training_moves, write_json


def load_data(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata["format_version"] != 1:
            raise ValueError("Unsupported dataset format.")
        tensors = {key: torch.from_numpy(archive[key].copy()) for key in DTYPES}
    return tensors, metadata


def batches(data, indices, batch_size, device):
    for start in range(0, len(indices), batch_size):
        selection = indices[start:start + batch_size]
        yield {key: value.index_select(0, selection).to(device) for key, value in data.items()}


@torch.no_grad()
def correct_predictions(model, hidden, logits, batch):
    predicted_source = logits["from_file"].argmax(-1) + 8 * logits["from_rank"].argmax(-1)
    to_file, to_rank = model.destination_logits(hidden.detach(), predicted_source)
    predicted_target = to_file.argmax(-1) + 8 * to_rank.argmax(-1)
    teacher_target = logits["to_file"].argmax(-1) + 8 * logits["to_rank"].argmax(-1)
    source_ok = predicted_source == batch["from_square"]
    target_ok = predicted_target == batch["to_square"]
    return {"from_square_accuracy": source_ok.sum().item(),
            "to_square_teacher_accuracy": (teacher_target == batch["to_square"]).sum().item(),
            "to_square_accuracy": target_ok.sum().item(),
            "move_accuracy": (source_ok & target_ok).sum().item()}


def atomic_checkpoint(path, checkpoint):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def trim_history(path, key, maximum):
    if path.exists():
        records = []
        for line in path.read_text().splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if value.get(key, 0) <= maximum:
                records.append(line)
        path.write_text("\n".join(records) + ("\n" if records else ""))


def train(args):
    stopped = threading.Event()
    previous_handler = signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    try:
        return _train(args, stopped)
    except BaseException as error:
        progress = args.output / "progress.json"
        if progress.exists():
            monitor = Monitor(args.output)
            monitor.state = json.loads(progress.read_text())
            monitor.update({"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            "error": str(error) or type(error).__name__})
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def _train(args, stopped):
    if min(args.epochs, args.batch_size, args.lr, args.threads, args.log_every,
           args.legality_samples, args.checkpoint_seconds) <= 0 or args.max_batches < 0:
        raise ValueError("Training options must be positive; max batches must be nonnegative.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    data, metadata = load_data(args.data)
    size = len(data["turn"])
    epoch_size = min(size, args.max_batches * args.batch_size) if args.max_batches else size
    model = TinyChess(ModelConfig(encode_fullmove=not args.no_fullmove)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.output.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    with args.data.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    best_loss, first_epoch, positions_trained, global_step = float("inf"), 1, 0, 0
    epoch_state = None
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=True)
        if saved["setup"]["dataset_sha256"] != digest.hexdigest():
            raise ValueError("Resume checkpoint belongs to a different dataset.")
        if saved["setup"]["config"] != model.config_dict():
            raise ValueError("Resume model configuration does not match this run.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first_epoch = saved["epoch"] + 1
        best_loss = saved["best_training_loss"]
        old = saved["setup"]
        old_size = min(old["train_samples"], old["max_batches"] * old["batch_size"]) if old["max_batches"] else old["train_samples"]
        positions_trained = saved.get("positions_trained", saved["epoch"] * old_size)
        global_step = saved.get("global_step", saved["epoch"] * ((old_size + old["batch_size"] - 1) // old["batch_size"]))
        epoch_state = saved.get("epoch_state")
        if epoch_state and (old["batch_size"] != args.batch_size or old_size != epoch_size):
            raise ValueError("Keep batch size and epoch size unchanged when resuming within an epoch.")
        if "rng_state" in saved:
            torch.set_rng_state(saved["rng_state"].cpu())
        if "cuda_rng_state" in saved and device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng_state"]])
        if args.epochs < first_epoch:
            raise ValueError(f"Checkpoint completed {first_epoch - 1} epochs; increase --epochs.")
        trim_history(args.output / "metrics.jsonl", "epoch", first_epoch - 1)
        trim_history(args.output / "events.jsonl", "global_step", global_step)
    else:
        (args.output / "events.jsonl").write_text("")
    setup = {"config": model.config_dict(), "parameters": sum(p.numel() for p in model.parameters()),
             "player": metadata["player"], "device": str(device), "seed": args.seed,
             "dataset_sha256": digest.hexdigest(), "dataset": str(args.data.resolve()),
             "train_samples": size, "train_games": len(torch.unique(data["game_id"])),
             "max_batches": args.max_batches, "epochs": args.epochs, "batch_size": args.batch_size,
             "lr": optimizer.param_groups[0]["lr"], "weight_decay": optimizer.param_groups[0]["weight_decay"],
             "legality_samples": args.legality_samples, "checkpoint_seconds": args.checkpoint_seconds}
    write_json(args.output / "config.json", setup)
    print(json.dumps(setup), flush=True)
    sample_idx = torch.from_numpy(np.random.default_rng(args.seed).choice(size, min(args.legality_samples, size), replace=False))
    initial_positions = positions_trained
    run_start = last_save = time.monotonic()
    monitor = Monitor(args.output)
    monitor.update({"status": "training", "epoch": first_epoch, "epochs": args.epochs,
                    "epoch_positions": 0, "positions_per_epoch": epoch_size,
                    "unique_positions": size, "positions_trained": positions_trained,
                    "global_step": global_step, "device": str(device), "player": metadata["player"],
                    "checkpoint_seconds": args.checkpoint_seconds, "pid": os.getpid()})

    def save(completed_epoch, partial, loss, metrics=None):
        nonlocal best_loss, last_save
        improved = loss < best_loss
        best_loss = min(best_loss, loss)
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "epoch": completed_epoch, "epoch_state": partial,
                      "best_training_loss": best_loss, "setup": setup,
                      "positions_trained": positions_trained, "global_step": global_step,
                      "rng_state": torch.get_rng_state(), "metrics": metrics}
        if device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        atomic_checkpoint(args.output / "last.pt", checkpoint)
        if improved or not (args.output / "best.pt").exists():
            atomic_checkpoint(args.output / "best.pt", checkpoint)
        last_save = time.monotonic()
        monitor.update({"last_checkpoint": str((args.output / "last.pt").resolve()),
                        "checkpoint_at": monitor.state["updated_at"], "best_training_loss": best_loss})

    with (args.output / "metrics.jsonl").open("a" if args.resume else "w") as log:
        for epoch in range(first_epoch, args.epochs + 1):
            model.train()
            if epoch_state:
                order = epoch_state["order"].cpu()
                count, total_loss, correct = epoch_state["offset"], epoch_state["loss_sum"], epoch_state["correct"]
                start = time.monotonic() - epoch_state["seconds"]
                epoch_state = None
            else:
                order = torch.randperm(size)[:epoch_size]
                total_loss, count, correct, start = 0.0, 0, {}, time.monotonic()
            for batch in batches(data, order[count:], args.batch_size, device):
                optimizer.zero_grad(set_to_none=True)
                hidden = model.encode(batch)
                from_file, from_rank = model.source_logits(hidden)
                to_file, to_rank = model.destination_logits(hidden, batch["from_square"])
                logits = {"from_file": from_file, "from_rank": from_rank, "to_file": to_file, "to_rank": to_rank}
                loss = move_loss(logits, batch)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss.")
                for key, value in correct_predictions(model, hidden, logits, batch).items():
                    correct[key] = correct.get(key, 0) + value
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                batch_size = len(batch["turn"])
                total_loss += loss.item() * batch_size
                count += batch_size
                positions_trained += batch_size
                global_step += 1
                if global_step % args.log_every == 0 or count == epoch_size:
                    speed = (positions_trained - initial_positions) / max(time.monotonic() - run_start, 0.001)
                    monitor.update({"status": "training", "epoch": epoch, "epoch_positions": count,
                                    "positions_trained": positions_trained, "global_step": global_step,
                                    "positions_per_second": speed, "train_loss": total_loss / count,
                                    "training": {key: value / count for key, value in correct.items()}}, event=True)
                if stopped.is_set() or (count < epoch_size and time.monotonic() - last_save >= args.checkpoint_seconds):
                    save(epoch - 1, {"order": order, "offset": count, "loss_sum": total_loss,
                                     "correct": correct, "seconds": time.monotonic() - start}, total_loss / count)
                    if stopped.is_set():
                        monitor.update({"status": "interrupted", "error": "Training stopped; final checkpoint saved."})
                        return setup
            monitor.update({"status": "checking_moves"})
            legality = check_training_moves(model, data, sample_idx, device)
            record = {"epoch": epoch, "train_loss": total_loss / count, "train_samples": count,
                      "training": {key: value / count for key, value in correct.items()},
                      "positions_trained": positions_trained, "global_step": global_step,
                      "legality": legality, "seconds": round(time.monotonic() - start, 3)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps({key: value for key, value in record.items() if key != "legality"}
                             | {"raw_legal_rate": legality["raw_legal_rate"], "selected_legal_rate": legality["selected_legal_rate"]}), flush=True)
            if time.monotonic() - last_save >= args.checkpoint_seconds or epoch == args.epochs:
                save(epoch, None, record["train_loss"], record)
            monitor.update({"status": "training" if epoch < args.epochs else "completed", "legality": legality}, event=True)
    return setup
