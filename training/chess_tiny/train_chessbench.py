"""Train the legal-list backbone from published ChessBench Parquet shards."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from .dashboard import read_json
from .chessbench_input import held_out, prepare_numpy
from .data import FEATURE_KEYS
from .legal_list import LegalListWide, legal_list_loss, legal_list_quality_penalties
from .monitor import Monitor, write_json
from .selfplay import move_masks, stopping_signals
from .selfplay_side import CHECKPOINT_SECONDS
from .train import atomic_checkpoint, trim_history


LIST_WEIGHTS = {"balanced_bce": 1.0, "precision": 0.25, "exact_list": 0.25}
VALIDATION_INTERVAL = 60
VALIDATION_SIZE = 1024


def tensors(data):
    return {key: torch.from_numpy(data[key]) for key in FEATURE_KEYS}, torch.from_numpy(data["packed"])


def prepare_batch(rows):
    return tensors(prepare_numpy(rows))


def ordered_batches(path, batch_size, offset, shuffle_seed, columns=("fen", "moves"), *, filter_rows=None):
    parquet = pq.ParquetFile(path)
    columns = list(columns)
    if shuffle_seed is not None:
        table = parquet.read(columns=columns)
        if filter_rows is not None:
            table = filter_rows(table)
        table = table.combine_chunks()
        order = np.random.default_rng(shuffle_seed).permutation(len(table))
        for start in range(offset, len(order), batch_size):
            indices = order[start:start + batch_size]
            yield table.take(indices), start + len(indices)
        return
    index = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        start, index = index, index + len(batch)
        if index <= offset:
            continue
        if start < offset:
            batch = batch.slice(offset - start)
        yield batch, index


def shard_batches(path, batch_size, offset, shuffle_seed):
    for batch, index in ordered_batches(path, batch_size, offset, shuffle_seed):
        rows = [row for row in batch.to_pylist() if not held_out(row["fen"])]
        yield (prepare_batch(rows) if rows else None), index


def validation_examples(path):
    seen = set()
    rows = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["fen", "moves"]):
        fens, moves = batch.columns
        for index, fen in enumerate(fens.to_pylist()):
            if held_out(fen) and fen not in seen:
                seen.add(fen)
                rows.append({"fen": fen, "moves": moves[index].as_py()})
                if len(rows) == VALIDATION_SIZE:
                    return rows
    if not rows:
        raise ValueError("The first shard contains no positions reserved for validation.")
    return rows


def counts(logits, legal):
    target = legal.flatten(1)
    predicted = logits >= 0
    top = logits.argmax(-1, keepdim=True)
    return torch.stack(((predicted & target).sum(), predicted.sum(), target.sum(),
                        (predicted == target).all(-1).sum(), target.gather(1, top).sum()))


def metrics(values, positions):
    matched, predicted, legal, exact, top = values
    return {"precision": matched / max(1, predicted), "recall": matched / max(1, legal),
            "exact_match": exact / positions, "top_move_legal": top / positions}


def to_device(data, device, bits):
    features, packed = data
    return {key: value.to(device) for key, value in features.items()}, move_masks(packed.to(device), bits)


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    try:
        totals = sum(counts(model(features), legal) for features, legal in batches)
        positions = sum(len(legal) for _, legal in batches)
        return {"positions": positions, **metrics(totals.tolist(), positions)}
    finally:
        model.train()


def train_chessbench(args):
    if args.batch_size <= 0 or args.lr <= 0:
        raise ValueError("Use a positive batch size and learning rate.")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    manifest = json.loads((args.data / "download-manifest.json").read_text())
    paths = [args.data / shard["name"] for shard in manifest["shards"]]
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output / "last.pt"
    if checkpoint_path.exists() and not args.resume:
        raise FileExistsError(f"Use --resume to continue {checkpoint_path}.")
    if not args.resume and args.from_scratch == (args.checkpoint is not None):
        raise ValueError("Provide a pretrained checkpoint or use --from-scratch.")
    if args.resume and args.from_scratch:
        raise ValueError("Use either --resume or --from-scratch.")
    if args.decoder_mlp and (not args.from_scratch or min(args.decoder_mlp) <= 0):
        raise ValueError("Set positive decoder widths on a new from-scratch run.")
    checkpoint = checkpoint_path if args.resume else args.checkpoint
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True) if checkpoint else None
    if saved is not None and saved["setup"]["architecture"] != "legal-list-wide":
        raise ValueError("This trainer expects a standalone wide legal-list checkpoint.")
    if args.resume and saved["dataset"] != manifest["dataset"]:
        raise ValueError("Resume checkpoint belongs to a different dataset.")
    prior_setup = saved["setup"] if args.resume else {}
    shuffled = prior_setup.get("shuffle", False) if args.resume else args.shuffle
    if args.resume and args.shuffle and not shuffled:
        raise ValueError("Use a new run to shuffle a previously sequential dataset.")
    seed = prior_setup.get("seed", args.seed)
    from_scratch = prior_setup.get("from_scratch", args.from_scratch)
    source_checkpoint = prior_setup.get("source_checkpoint") if args.resume else (
        str(checkpoint.resolve()) if checkpoint else None)
    torch.manual_seed(seed)
    if saved is None:
        model = LegalListWide(decoder_hidden_widths=args.decoder_mlp).to(device)
    else:
        cfg = saved["setup"]["config"]
        model = LegalListWide(encode_fullmove=cfg["encode_fullmove"], encoder_width=cfg["width"],
                              encoder_bottleneck=cfg["bottleneck"], decoder_blocks=cfg["decoder_blocks"],
                              decoder_width=cfg["head_width"], decoder_bottleneck=cfg["decoder_bottleneck"],
                              decoder_hidden_widths=cfg.get("decoder_hidden_widths")).to(device)
        model.load_state_dict(saved["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=True)
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
        optimizer.param_groups[0]["lr"] = args.lr
    cursor = saved["cursor"] if args.resume else {"shard": None, "row": 0, "step": 0, "positions": 0}
    completed = set(cursor.get("completed_shards", range(cursor["shard"] or 0)))
    if cursor["shard"] == len(paths):
        cursor["shard"] = None
    shard_order = np.random.default_rng(seed).permutation(len(paths)).tolist() if shuffled else range(len(paths))
    start_positions = cursor["positions"]
    if args.resume:
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])
    del saved

    config = {"architecture": model.architecture, "training_stage": "chessbench_legal_list",
              "config": model.config_dict(), "parameters": sum(p.numel() for p in model.parameters()),
              "device": str(device), "lr": args.lr, "batch_size": args.batch_size,
              "dataset": manifest["dataset"], "source_checkpoint": source_checkpoint,
              "from_scratch": from_scratch, "shuffle": shuffled, "seed": seed,
              "list_loss_weights": LIST_WEIGHTS, "checkpoint_seconds": CHECKPOINT_SECONDS,
              "total_shards": len(paths)}
    write_json(args.output / "config.json", config)
    monitor = Monitor(args.output)
    monitor.update({"status": "training", "pid": os.getpid(), "device": str(device),
                    "positions_trained": start_positions, "global_step": cursor["step"]})
    bits = torch.tensor([1 << i for i in range(8)], dtype=torch.uint8, device=device)
    validation = validation_examples(paths[0])
    validation_batches = [to_device(prepare_batch(validation[i:i + args.batch_size]), device, bits)
                          for i in range(0, len(validation), args.batch_size)]
    report = evaluate(model, validation_batches)
    prior = read_json(args.output / "validation.json", {})
    baseline = prior.get("baseline", report)
    monitor.update({"validation": report, "validation_baseline": baseline})
    write_json(args.output / "validation.json", {"baseline": baseline, "latest": report,
                                                "global_step": cursor["step"]})
    started = time.monotonic()
    next_validation = started + VALIDATION_INTERVAL
    last_report = last_checkpoint = started
    interval_counts = torch.zeros(5, dtype=torch.int64, device=device)
    interval_losses = torch.zeros(4, device=device)
    interval_maxima = torch.zeros(2, device=device)
    interval_seen = 0

    def publish(status="training"):
        nonlocal interval_seen
        available = read_json(args.data / "download-progress.json", {})
        values = {"status": status, "positions_trained": cursor["positions"], "global_step": cursor["step"],
                  "shard": cursor["shard"], "shard_row": cursor["row"],
                  "completed_shards": len(completed),
                  "active_file": paths[cursor["shard"]].name if cursor["shard"] is not None else None,
                  "available_shards": available.get("verified_shards"), "available_rows": available.get("verified_rows"),
                  "positions_per_second": (cursor["positions"] - start_positions)
                  / max(1e-6, time.monotonic() - started)}
        if interval_seen:
            combined, bce, precision, exact = (interval_losses / interval_seen).tolist()
            max_logit, max_grad_norm = interval_maxima.tolist()
            values.update(train_loss=combined, label_loss=bce, precision_penalty=precision,
                          exact_list_penalty=exact, max_abs_logit=max_logit, max_grad_norm=max_grad_norm,
                          legal_list=metrics(interval_counts.tolist(), interval_seen))
            interval_counts.zero_()
            interval_losses.zero_()
            interval_maxima.zero_()
            interval_seen = 0
        monitor.update(values, event="train_loss" in values)

    def save():
        cursor["completed_shards"] = sorted(completed)
        atomic_checkpoint(checkpoint_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                            "setup": config, "dataset": manifest["dataset"], "cursor": cursor.copy()})
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})

    try:
        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            while len(completed) < len(paths) and not stopped.is_set():
                shard = cursor["shard"]
                if shard is None:
                    shard = next((i for i in shard_order if i not in completed and
                                  (not shuffled or paths[i].is_file())), None)
                    cursor["shard"] = shard
                if shard is None or not paths[shard].is_file():
                    publish("waiting_data")
                    stopped.wait(2)
                    continue
                shuffle_seed = np.random.SeedSequence([seed, shard]) if shuffled else None
                batches = shard_batches(paths[shard], args.batch_size, cursor["row"], shuffle_seed)
                pending = pool.submit(next, batches, None)
                while not stopped.is_set() and (entry := pending.result()) is not None:
                    pending = pool.submit(next, batches, None)
                    prepared, row = entry
                    cursor["row"] = row
                    if prepared is None:
                        continue
                    features, legal = to_device(prepared, device, bits)
                    logits = model(features)
                    precision, exact = legal_list_quality_penalties(logits, legal)
                    bce = legal_list_loss(logits, legal)
                    loss = LIST_WEIGHTS["balanced_bce"] * bce + LIST_WEIGHTS["precision"] * precision + LIST_WEIGHTS["exact_list"] * exact
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss in {paths[shard].name} at input row {row}.")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    with torch.no_grad():
                        interval_counts += counts(logits, legal)
                        interval_losses += torch.stack((loss, bce, precision, exact)) * len(legal)
                        interval_maxima = torch.maximum(interval_maxima, torch.stack((logits.abs().amax(), grad_norm)))
                    interval_seen += len(legal)
                    cursor["positions"] += len(legal)
                    cursor["step"] += 1
                    now = time.monotonic()
                    if now >= next_validation:
                        report = evaluate(model, validation_batches)
                        write_json(args.output / "validation.json", {"baseline": baseline, "latest": report,
                                                                    "global_step": cursor["step"]})
                        monitor.update({"validation": report})
                        next_validation = now + VALIDATION_INTERVAL
                    if now - last_report >= 3 or cursor["step"] == 1:
                        publish()
                        last_report = now
                    if now - last_checkpoint >= CHECKPOINT_SECONDS or cursor["step"] == 1:
                        save()
                        last_checkpoint = now
                if not stopped.is_set():
                    completed.add(shard)
                    cursor["shard"] = None
                    cursor["row"] = 0
            publish("interrupted" if stopped.is_set() else "completed")
            save()
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
