"""Live progress and move-legality checks on existing training positions."""

from datetime import datetime, timezone
import json
from pathlib import Path

import chess
import numpy as np
import torch

from .data import FEATURE_KEYS, decode_board
from .predict import rank_legal_moves


def write_json(path: Path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False) + "\n")
    temporary.replace(path)


class Monitor:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.state = {}

    def update(self, values, event=False):
        self.state.update(values)
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_json(self.directory / "progress.json", self.state)
        if event:
            with (self.directory / "events.jsonl").open("a") as handle:
                handle.write(json.dumps(self.state, allow_nan=False) + "\n")


@torch.no_grad()
def check_training_moves(model, data, indices, device):
    """Check both raw coordinates and the actual legal move picker on training data."""
    was_training = model.training
    model.eval()
    batch = {key: value.index_select(0, indices).to(device) for key, value in data.items()}
    logits = model(batch)
    sources = (logits["from_file"].argmax(-1) + 8 * logits["from_rank"].argmax(-1)).tolist()
    targets = (logits["to_file"].argmax(-1) + 8 * logits["to_rank"].argmax(-1)).tolist()
    raw_legal = selected_legal = recorded_legal = selected_correct = 0
    examples = []
    for i, (source, target) in enumerate(zip(sources, targets)):
        board = decode_board({key: batch[key][i].cpu().numpy() for key in FEATURE_KEYS})
        piece = board.piece_at(source)
        promotion = chess.QUEEN if piece and piece.piece_type == chess.PAWN and target // 8 in (0, 7) else None
        raw = chess.Move(source, target, promotion=promotion)
        raw_ok = raw in board.legal_moves
        recorded = chess.Move(int(batch["from_square"][i]), int(batch["to_square"][i]),
                              promotion=int(batch["promotion"][i]) or None)
        recorded_ok = recorded in board.legal_moves
        ranked = rank_legal_moves(model, board, top_k=1)
        selected = chess.Move.from_uci(ranked[0]["uci"]) if ranked else None
        selected_ok = selected is not None and selected in board.legal_moves
        raw_legal += int(raw_ok)
        selected_legal += int(selected_ok)
        recorded_legal += int(recorded_ok)
        selected_correct += int(selected == recorded)
        if not selected_ok or not recorded_ok:
            raise RuntimeError(f"Illegal move in training-position check: {board.fen()}, {selected}, {recorded}")
        if len(examples) < 8:
            examples.append({"position_index": int(indices[i]), "fen": board.fen(en_passant="fen"),
                             "recorded_move": recorded.uci(),
                             "raw_move": chess.square_name(source) + chess.square_name(target) + ("q" if promotion else ""),
                             "raw_legal": raw_ok, "selected_move": selected.uci(), "selected_legal": selected_ok})
    model.train(was_training)
    count = len(indices)
    return {"positions_checked": count, "raw_legal_count": raw_legal,
            "selected_legal_count": selected_legal, "recorded_legal_count": recorded_legal,
            "raw_legal_rate": raw_legal / count, "selected_legal_rate": selected_legal / count,
            "selected_move_accuracy": selected_correct / count, "examples": examples}
