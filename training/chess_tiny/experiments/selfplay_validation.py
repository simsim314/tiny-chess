"""Reserve unseen self-play positions and compare source-head checkpoints."""

from contextlib import ExitStack, closing
from datetime import datetime, timezone
import json
import sqlite3

import chess
import numpy as np
import torch

from ..dashboard import read_json
from ..monitor import write_json
from ..selfplay import board_batch, checkpoint_digest, load_setting, move_masks, pack_move_masks, source_model, stopping_signals
from ..selfplay_side import BATCH_SIZE
from ..selfplay_worker import encode_legal_moves


HOLDOUT_SCHEMA = """
    BEGIN IMMEDIATE;
    CREATE TABLE IF NOT EXISTS source_validation_positions (
        fen TEXT PRIMARY KEY, features BLOB NOT NULL, legal_sources BLOB NOT NULL, game_id INTEGER NOT NULL
    ) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS source_validation_split (
        id INTEGER PRIMARY KEY CHECK(id = 1), first_game INTEGER NOT NULL, target INTEGER NOT NULL,
        positions INTEGER NOT NULL DEFAULT 0, last_game INTEGER NOT NULL DEFAULT -1
    );
    CREATE TRIGGER IF NOT EXISTS exclude_source_validation BEFORE INSERT ON positions
    WHEN EXISTS (SELECT 1 FROM source_validation_positions WHERE fen = NEW.fen)
    BEGIN
        SELECT RAISE(IGNORE);
    END;
    CREATE TRIGGER IF NOT EXISTS reserve_source_validation BEFORE INSERT ON positions
    WHEN NEW.game_id % 5 = 0 AND EXISTS (
        SELECT 1 FROM source_validation_split
        WHERE NEW.game_id >= first_game AND (positions < target OR NEW.game_id = last_game)
    )
    BEGIN
        INSERT OR IGNORE INTO source_validation_positions
        SELECT NEW.fen, NEW.features, NEW.legal_sources, NEW.game_id
        WHERE NOT EXISTS (SELECT 1 FROM positions WHERE fen = NEW.fen);
        UPDATE source_validation_split
        SET positions = positions + 1, last_game = NEW.game_id
        WHERE changes() = 1;
        SELECT RAISE(IGNORE);
    END;
"""


def prepare_holdout(db, target):
    if target <= 0:
        raise ValueError("At least one validation position is required.")
    # The collector is the only position writer. Install the split between
    # its transactions so all selected games start after this reservation.
    with db:
        db.executescript(HOLDOUT_SCHEMA)
        stats = load_setting(db, "progress")
        db.execute("INSERT OR IGNORE INTO source_validation_split (id, first_game, target) VALUES (1, ?, ?)",
                   (stats["games"], target))
        saved_target = db.execute("SELECT target FROM source_validation_split WHERE id = 1").fetchone()[0]
        if saved_target != target:
            raise ValueError(f"The existing holdout target is {saved_target:,} positions.")


@torch.inference_mode()
def cache_holdout(db, model, device, expected):
    cursor = db.execute("SELECT features, legal_sources FROM source_validation_positions ORDER BY fen")
    batches = []
    count = 0
    while rows := cursor.fetchmany(BATCH_SIZE):
        packed_boards, packed_masks = zip(*rows)
        batch = {key: value.to(device) for key, value in board_batch(packed_boards).items()}
        features = model.source.features(model.encode(batch), batch)
        masks = np.frombuffer(b"".join(packed_masks), dtype=np.uint8).reshape(-1, 8)
        allowed = torch.from_numpy(np.unpackbits(masks, axis=1, bitorder="little").astype(bool)).to(device)
        baseline_illegal = illegal_choices(model.side, features, allowed)
        batches.append((features, allowed, baseline_illegal))
        count += len(rows)
    if count != expected:
        raise RuntimeError(f"Expected {expected:,} held-out positions, read {count:,}.")
    return batches


def illegal_choices(head, features, allowed):
    return ~allowed.gather(1, head(features).argmax(dim=1, keepdim=True)).squeeze(1)


@torch.inference_mode()
def evaluate_checkpoint(head, batches):
    baseline_illegal = illegal = fixed = regressed = 0
    for features, allowed, old in batches:
        new = illegal_choices(head, features, allowed)
        baseline_illegal += int(old.sum())
        illegal += int(new.sum())
        fixed += int((old & ~new).sum())
        regressed += int((~old & new).sum())
    return {"baseline_illegal": baseline_illegal, "parallel_illegal": illegal,
            "fixed": fixed, "regressed": regressed}


def validate_stockfish_side(args):
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    progress_path = args.run / "validation.json"
    with ExitStack() as stack:
        stopped = stopping_signals(stack)
        path = (args.data / "positions.sqlite3").resolve()
        db = stack.enter_context(closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=30)))
        baseline_sha = checkpoint_digest(args.checkpoint)
        if load_setting(db, "config")["baseline_sha256"] != baseline_sha:
            raise ValueError("The original checkpoint differs from the dataset baseline.")
        prepare_holdout(db, args.positions)

        while not stopped.is_set():
            positions, target = db.execute(
                "SELECT positions, target FROM source_validation_split WHERE id = 1"
            ).fetchone()
            if positions >= target:
                break
            write_json(progress_path, {"status": "collecting", "positions": positions, "target": target})
            stopped.wait(2)
        else:
            return

        overlap = db.execute("SELECT 1 FROM source_validation_positions v JOIN positions p USING (fen) LIMIT 1").fetchone()
        if overlap:
            raise RuntimeError("Training and validation contain a shared position.")
        baseline, _ = source_model(args.checkpoint)
        batches = cache_holdout(db, baseline.to(device).eval(), device, positions)
        baseline.cpu()
        last_epoch = read_json(progress_path, {}).get("checkpoint_pass")
        identity = None
        checkpoint_path = args.run / "last.pt"

        while not stopped.is_set():
            stat = checkpoint_path.stat()
            current = (stat.st_ino, stat.st_mtime_ns)
            if current != identity:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
                if checkpoint.get("stockfish_baseline_sha256") != baseline_sha:
                    raise ValueError("The tuned checkpoint came from a different source baseline.")
                progress = checkpoint["stockfish_progress"]
                if progress["epoch"] != last_epoch:
                    side = {key.removeprefix("side."): value for key, value in checkpoint["model"].items()
                            if key.startswith("side.")}
                    baseline.side.load_state_dict(side)
                    result = evaluate_checkpoint(baseline.side.to(device), batches)
                    last_epoch = progress["epoch"]
                    report = {"status": "ready", "positions": positions, "checkpoint_pass": last_epoch,
                              "positions_trained": progress["positions_trained"], **result,
                              "updated_at": datetime.now(timezone.utc).isoformat()}
                    with (args.run / "validation.jsonl").open("a") as handle:
                        handle.write(json.dumps(report) + "\n")
                    write_json(progress_path, report)
                    print(json.dumps(report), flush=True)
                identity = current
            if not args.watch:
                break
            stopped.wait(5)


class JointHoldout:
    def __init__(self, db, baseline_path, baseline_sha, device, run):
        positions, target = db.execute("SELECT positions, target FROM source_validation_split WHERE id = 1").fetchone()
        if positions < target:
            raise RuntimeError("The fixed validation set is still being collected.")
        if checkpoint_digest(baseline_path) != baseline_sha:
            raise ValueError("The original checkpoint differs from the dataset baseline.")
        self.run = run
        self.positions = positions
        self.bits = torch.tensor([1 << bit for bit in range(8)], dtype=torch.uint8, device=device)
        self.batches = []
        cursor = db.execute("SELECT fen, features FROM source_validation_positions ORDER BY fen")
        while rows := cursor.fetchmany(BATCH_SIZE):
            fens, features = zip(*rows)
            packed = pack_move_masks([self.legal_moves(fen) for fen in fens]).to(device)
            boards = {key: value.to(device) for key, value in board_batch(features).items()}
            self.batches.append((boards, packed))
        if sum(len(packed) for _, packed in self.batches) != positions:
            raise RuntimeError("Validation set size changed after reservation.")
        baseline, _ = source_model(baseline_path)
        self.baseline, self.baseline_flags = self.score(baseline.to(device).eval())

    @staticmethod
    def legal_moves(fen):
        board = chess.Board(fen)
        return encode_legal_moves(move for move in board.legal_moves if move.promotion in (None, chess.QUEEN))

    @torch.inference_mode()
    def score(self, model):
        counts = torch.zeros(6, dtype=torch.int64, device=self.bits.device)
        errors = []
        precision = torch.get_float32_matmul_precision()
        was_training = model.training
        model.eval()
        torch.set_float32_matmul_precision("highest")
        try:
            for batch, packed in self.batches:
                legal = move_masks(packed, self.bits)
                allowed = legal.any(-1)
                target = legal.flatten(1)
                decoder, main, side = model(batch)
                predicted = decoder >= 0
                main_wrong = ~allowed.gather(1, main.argmax(dim=1, keepdim=True)).squeeze(1)
                side_wrong = ~allowed.gather(1, side.argmax(dim=1, keepdim=True)).squeeze(1)
                errors.append(side_wrong)
                counts += torch.stack((main_wrong.sum(), side_wrong.sum(), (predicted & target).sum(),
                                       predicted.sum(), target.sum(), (predicted == target).all(dim=1).sum()))
        finally:
            model.train(was_training)
            torch.set_float32_matmul_precision(precision)
        main, side, correct, predictions, targets, exact = counts.tolist()
        return {"main_illegal": main, "parallel_illegal": side, "decoder_exact": exact,
                "decoder_precision": correct / max(1, predictions), "decoder_recall": correct / max(1, targets)}, torch.cat(errors)

    def report(self, model, step, epoch, processed):
        counts, errors = self.score(model)
        report = {"status": "ready", "positions": self.positions, "evaluated_live": True,
                  "checkpoint_pass": epoch, "global_step": step, "positions_trained": processed, **counts,
                  "baseline_illegal": self.baseline["parallel_illegal"],
                  "baseline_main_illegal": self.baseline["main_illegal"],
                  "baseline_decoder_exact": self.baseline["decoder_exact"],
                  "fixed": int((self.baseline_flags & ~errors).sum()),
                  "regressed": int((~self.baseline_flags & errors).sum()),
                  "updated_at": datetime.now(timezone.utc).isoformat()}
        with (self.run / "validation.jsonl").open("a") as handle:
            handle.write(json.dumps(report) + "\n")
        write_json(self.run / "validation.json", report)
