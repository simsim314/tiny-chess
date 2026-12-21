"""Score legal moves using each architecture's final-output probabilities."""

import chess
import numpy as np
import torch
from torch.nn import functional as F

from .data import encode_board
from .model import ModelConfig, TinyChess


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    architecture = checkpoint["setup"].get("architecture")
    if architecture in ("deep36", "deep68", "deep68-wide"):
        from .deep_model import DeepChess, DeepModelConfig
        config = dict(checkpoint["setup"]["config"])
        config.setdefault("feedback", "bin")
        model = DeepChess(DeepModelConfig(**config)).to(device)
    elif architecture is None:
        model = TinyChess(ModelConfig(**checkpoint["setup"]["config"])).to(device)
    else:
        raise ValueError(f"Unknown checkpoint architecture: {architecture}")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


@torch.no_grad()
def rank_legal_moves(model: torch.nn.Module, board: chess.Board, top_k: int = 5):
    if not board.is_valid() or board.chess960 or type(board) is not chess.Board:
        raise ValueError("Prediction requires a valid standard chess position.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    model.eval()
    moves = [move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)]
    if not moves:
        return []
    device = next(model.parameters()).device
    batch = {key: torch.as_tensor(np.asarray(value), device=device).unsqueeze(0)
             for key, value in encode_board(board).items()}
    if getattr(model, "architecture", None) in ("deep36", "deep68", "deep68-wide"):
        # Preserve soft source feedback, matching the trained final output pair.
        logits = model(batch)
        ff, fr, tf, tr = (F.log_softmax(logits[key], -1)[0]
                          for key in ("from_file", "from_rank", "to_file", "to_rank"))
        scores = torch.stack([ff[move.from_square % 8] + fr[move.from_square // 8]
                              + tf[move.to_square % 8] + tr[move.to_square // 8]
                              for move in moves])
        probabilities = scores.softmax(0)
        indices = scores.argsort(descending=True)[:top_k].tolist()
        return [{"uci": moves[i].uci(), "san": board.san(moves[i]),
                 "probability_among_legal_moves": probabilities[i].item(), "log_score": scores[i].item()}
                for i in indices]
    hidden = model.encode(batch)
    source_file, source_rank = (F.log_softmax(x, dim=-1)[0] for x in model.source_logits(hidden))
    sources = sorted({move.from_square for move in moves})
    source_indices = {square: index for index, square in enumerate(sources)}
    to_file, to_rank = (F.log_softmax(x, dim=-1) for x in model.destination_logits(
        hidden.expand(len(sources), -1), torch.tensor(sources, device=device)))
    scores = torch.stack([
        source_file[move.from_square % 8] + source_rank[move.from_square // 8]
        + to_file[source_indices[move.from_square], move.to_square % 8]
        + to_rank[source_indices[move.from_square], move.to_square // 8]
        for move in moves
    ])
    probabilities = scores.softmax(dim=0)
    indices = scores.argsort(descending=True)[:top_k].tolist()
    return [{"uci": moves[i].uci(), "san": board.san(moves[i]),
             "probability_among_legal_moves": probabilities[i].item(), "log_score": scores[i].item()}
            for i in indices]
