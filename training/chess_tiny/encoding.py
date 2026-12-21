"""Shared averaged position encoding, with configurable embedding width."""

import torch
from torch import nn


def piece_square_tokens(module, batch):
    pieces, turn = batch["pieces"].long(), batch["turn"].long()
    occupied = pieces != 0
    tokens = (turn[:, None] * 12 + pieces - 1) * 64 + module.squares + 1
    tokens = torch.where(occupied, tokens, 0)
    return tokens


def piece_square_features(module, batch):
    return module.piece_square_turn(piece_square_tokens(module, batch))


def position_feature_terms(module, batch, dtype):
    """Return the shared non-piece features and full-position averaging count."""
    pieces, turn = batch["pieces"].long(), batch["turn"].long()
    occupied = pieces != 0
    castles = batch["castling"].to(dtype)
    ep = batch["ep_file"].long()
    ep_token = torch.where(ep != 0, turn * 8 + ep, 0)
    features = [module.turn_embedding(turn), castles @ module.castling_vectors, module.ep_embedding(ep_token),
                (batch["halfmove"].to(dtype) / 50)[:, None] * module.halfmove_vector]
    count = occupied.sum(dim=1).to(dtype) + 2 + castles.sum(dim=1) + (ep != 0)
    if module.fullmove_vector is not None:
        features.append((batch["fullmove"].to(dtype) / 100)[:, None] * module.fullmove_vector)
        count = count + 1
    return features, count[:, None]


def mean_position_features(module, batch, piece_features=None):
    cells = piece_square_features(module, batch) if piece_features is None else piece_features
    features, count = position_feature_terms(module, batch, cells.dtype)
    return sum(features, cells.sum(dim=1)) / count


class PositionEncoder(nn.Module):
    def __init__(self, width=16, encode_fullmove=True):
        super().__init__()
        self.piece_square_turn = nn.Embedding(1537, width, padding_idx=0)
        self.turn_embedding = nn.Embedding(2, width)
        self.castling_vectors = nn.Parameter(torch.randn(4, width) * 0.1)
        self.ep_embedding = nn.Embedding(17, width, padding_idx=0)
        self.halfmove_vector = nn.Parameter(torch.randn(width) * 0.1)
        self.fullmove_vector = nn.Parameter(torch.randn(width) * 0.1) if encode_fullmove else None
        self.register_buffer("squares", torch.arange(64), persistent=False)
        for embedding in (self.piece_square_turn, self.turn_embedding, self.ep_embedding):
            nn.init.normal_(embedding.weight, std=0.1)
            if embedding.padding_idx is not None:
                with torch.no_grad():
                    embedding.weight[embedding.padding_idx].zero_()

    def forward(self, batch):
        return mean_position_features(self, batch)

    def forward_with_cells(self, batch):
        """Reuse the exact same cell embeddings for position averaging and attention.

        Squares are a1..h8. Empty cells use the existing zero padding vector.
        Side/castling/clock/EP features remain in the global position encoding.
        """
        cells = piece_square_features(self, batch)
        return mean_position_features(self, batch, cells), cells
