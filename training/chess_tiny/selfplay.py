"""Collect depth-two Stockfish positions and audit frozen source-square choices."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from hashlib import sha256
from multiprocessing import get_context
import json
import os
import shutil
import signal
import sqlite3
from threading import Event
import time

import chess.engine
import numpy as np
import torch

from .data import FEATURE_KEYS, packed_move_masks
from .legal_list import LegalListSourceSide32
from .monitor import Monitor, write_json
from .selfplay_worker import BOARD_DTYPE, DEPTH, MAX_PLIES, OPENING_PLIES, generate_game, start_worker


def stopping_signals(stack):
    stopped = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handler = signal.signal(sig, lambda *_: stopped.set())
        stack.callback(signal.signal, sig, old_handler)
    return stopped


def source_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    setup = checkpoint["setup"]
    if (setup["architecture"] != LegalListSourceSide32.architecture
            or setup.get("source_head_weights") != {"original": 1.0, "side": 0.1}):
        raise ValueError("A joint source checkpoint is required.")
    model = LegalListSourceSide32(encode_fullmove=setup["config"]["encode_fullmove"], train_source_tail=True)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def source_logits(model, batch):
    features = model.source.features(model.encode(batch), batch)
    return model.source.classifier(features), model.side(features)


def board_batch(blobs):
    boards = np.frombuffer(b"".join(blobs), dtype=BOARD_DTYPE)
    return {key: torch.from_numpy(boards[key].copy()) for key in FEATURE_KEYS}


def pack_move_masks(blobs):
    return torch.from_numpy(packed_move_masks(blobs))


def move_masks(packed, bits):
    return ((packed[:, :, None] & bits) != 0).reshape(-1, 64, 64)


def open_dataset(output):
    output.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(output / "positions.sqlite3", timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY, fen TEXT UNIQUE NOT NULL, game_id INTEGER NOT NULL, ply INTEGER NOT NULL,
            engine_move TEXT NOT NULL, features BLOB NOT NULL, legal_sources BLOB NOT NULL,
            baseline_from INTEGER NOT NULL, baseline_side_from INTEGER NOT NULL,
            baseline_illegal INTEGER NOT NULL, baseline_side_illegal INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS position_legal_moves (
            position_id INTEGER PRIMARY KEY REFERENCES positions(id), moves BLOB NOT NULL
        );
    """)
    return db


def load_setting(db, key):
    result = db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return json.loads(result[0]) if result else None


def store_setting(db, key, value):
    db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, json.dumps(value)))


def checkpoint_digest(path):
    checksum = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def collect_stockfish(args):
    if args.positions < 0 or args.workers <= 0:
        raise ValueError("Use a nonnegative position target and at least one worker.")
    torch.set_num_threads(1)
    model, _ = source_model(args.checkpoint)
    model.eval()
    monitor = Monitor(args.output)
    with ExitStack() as stack, torch.inference_mode():
        stopped = stopping_signals(stack)
        db = stack.enter_context(closing(open_dataset(args.output)))
        with chess.engine.SimpleEngine.popen_uci(args.stockfish) as probe:
            engine_name = probe.id["name"]
            probe.quit()
        config = {"engine": engine_name, "depth": DEPTH, "opening_plies": OPENING_PLIES,
                  "max_plies": MAX_PLIES, "seed": args.seed, "baseline_sha256": checkpoint_digest(args.checkpoint)}
        old_config = load_setting(db, "config")
        if old_config is not None and old_config != config:
            raise ValueError("The collection settings differ from the existing dataset.")
        stats = load_setting(db, "progress") or dict(games=0, checked=0, positions=0, baseline_illegal=0, baseline_side_illegal=0)
        with db:
            store_setting(db, "config", config)
        write_json(args.output / "config.json", {**config, "architecture": "stockfish-source-audit",
                                                 "target_positions": args.positions, "workers": args.workers})
        monitor.update({**config, **stats, "target_positions": args.positions, "status": "collecting", "pid": os.getpid()})
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                   initializer=start_worker, initargs=(args.stockfish,))
        stack.callback(pool.shutdown, cancel_futures=True)
        pending = deque()
        next_game = stats["games"]
        started, initial_positions = time.monotonic(), stats["positions"]
        status = "interrupted"
        while not stopped.is_set():
            if args.positions and stats["positions"] >= args.positions:
                status = "completed"
                break
            if not args.positions and shutil.disk_usage(args.output).free < 2 * 1024**3:
                status = "disk_limit"
                break
            # Commit in game-ID order so an interrupted run can resume at the next ID.
            while len(pending) < 2 * args.workers:
                pending.append(pool.submit(generate_game, args.seed, next_game))
                next_game += 1
            games = [pending.popleft().result()]
            while pending and pending[0].done() and len(games) < args.workers:
                games.append(pending.popleft().result())
            candidates = [(game_id, position) for game_id, positions in games for position in positions]
            with db:
                if candidates:
                    to_audit = [position for _, position in candidates]
                    inputs = board_batch([position.features for position in to_audit])
                    main, side = [logits.argmax(-1).tolist() for logits in source_logits(model, inputs)]
                    for (game_id, position), source, side_source in zip(candidates, main, side, strict=True):
                        legal = int.from_bytes(position.legal_sources, "little")
                        illegal = int(not (legal & (1 << source)))
                        side_illegal = int(not (legal & (1 << side_source)))
                        inserted = db.execute("INSERT OR IGNORE INTO positions VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                              (position.fen, game_id, position.ply, position.engine_move, position.features,
                                               position.legal_sources, source, side_source, illegal, side_illegal))
                        written = inserted.rowcount
                        if written:
                            db.execute("INSERT INTO position_legal_moves VALUES (?, ?)",
                                       (inserted.lastrowid, position.legal_moves))
                        stats["checked"] += 1
                        stats["positions"] += written
                        stats["baseline_illegal"] += written * illegal
                        stats["baseline_side_illegal"] += written * side_illegal
                        if args.positions and stats["positions"] >= args.positions:
                            break
                stats["games"] += len(games)
                store_setting(db, "progress", stats)
            speed = (stats["positions"] - initial_positions) / max(time.monotonic() - started, 1e-6)
            monitor.update({**stats, "positions_per_second": speed}, event=True)
        monitor.update({**stats, "status": status})
