"""Residual chess networks with differentiable source/destination board attention."""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .encoding import PositionEncoder, piece_square_tokens, position_feature_terms
from .model import ResidualBlock


@dataclass
class DeepModelConfig:
    width: int = 16
    bottleneck: int = 4
    blocks: int = 36
    encode_fullmove: bool = True
    feedback: str = "board"
    board_pool_weight: float = 0.0


TRAINABLE_ARCHITECTURES = ("deep36", "deep68-wide")


def training_model_config(architecture, encode_fullmove=True):
    if architecture == "deep68-wide":
        return DeepModelConfig(width=64, bottleneck=16, blocks=68, encode_fullmove=encode_fullmove, board_pool_weight=0.5)
    if architecture == "deep36":
        return DeepModelConfig(encode_fullmove=encode_fullmove)
    raise ValueError(f"Unknown training architecture: {architecture}")


class CoordinateHead(nn.Module):
    def __init__(self, width, feedback=True):
        super().__init__()
        self.file = nn.Linear(width, 8)
        self.rank = nn.Linear(width, 8)
        self.file_vectors = nn.Parameter(torch.randn(8, width) * 0.1) if feedback else None
        self.rank_vectors = nn.Parameter(torch.randn(8, width) * 0.1) if feedback else None

    def forward(self, hidden):
        return self.file(hidden), self.rank(hidden)

    def embed(self, file_logits, rank_logits):
        if self.file_vectors is None:
            raise ValueError("The final destination has no downstream feedback.")
        return file_logits.softmax(-1) @ self.file_vectors + rank_logits.softmax(-1) @ self.rank_vectors


def attend_board(file_logits, rank_logits, cells):
    """Read the board with p(square) = p(rank) * p(file), in a1..h8 order."""
    weights = (rank_logits.softmax(-1)[:, :, None] * file_logits.softmax(-1)[:, None, :]).flatten(1)
    return torch.bmm(weights[:, None, :], cells).squeeze(1)


class DeepChess(nn.Module):

    def __init__(self, config: DeepModelConfig | None = None):
        super().__init__()
        self.config = config or DeepModelConfig()
        c = self.config
        shape = (c.width, c.bottleneck, c.blocks)
        if shape == (64, 16, 68) and c.feedback == "board":
            self.architecture = "deep68-wide"
        elif shape == (16, 4, 36) and c.feedback in ("board", "bin"):
            self.architecture = "deep36"
        elif shape == (16, 4, 68) and c.feedback == "bin":
            self.architecture = "deep68"
        else:
            raise ValueError("Expected 36 residual blocks of 16 -> 4 -> 16, 68 blocks of 64 -> 16 -> 64, or a legacy bin model.")
        if c.board_pool_weight and c.feedback != "board":
            raise ValueError("Pooled board feedback requires board embedding tables.")
        self.from_layers = tuple(range(8, c.blocks, 8))
        self.to_layers = tuple(depth + 4 for depth in self.from_layers)
        self.schedule = tuple(zip(self.from_layers, self.to_layers))
        self.position = PositionEncoder(c.width, c.encode_fullmove)
        self.blocks = nn.ModuleList(ResidualBlock(c.width, c.bottleneck) for _ in range(c.blocks))
        self.from_heads = nn.ModuleList(CoordinateHead(c.width, feedback=c.feedback == "bin") for _ in self.from_layers)
        self.to_heads = nn.ModuleList(CoordinateHead(c.width, feedback=c.feedback == "bin" and i < len(self.schedule) - 1)
                                      for i in range(len(self.schedule)))
        self.board_feedbacks = nn.ModuleDict()
        if c.feedback == "board":
            for depth in sorted((*self.from_layers, *self.to_layers[:-1])):
                table = nn.Embedding(1537, c.width, padding_idx=0)
                nn.init.normal_(table.weight, std=0.1)
                with torch.no_grad():
                    table.weight[0].zero_()
                self.board_feedbacks[str(depth)] = table

    def forward_exits(self, batch, *, return_board_embeddings=False):
        hidden = self.position(batch)
        tokens = piece_square_tokens(self.position, batch) if self.config.feedback == "board" else None
        embeddings = None
        if return_board_embeddings:
            if tokens is None:
                raise ValueError("Board embeddings require board feedback.")
            embeddings = [hidden]
        use_board_pool = return_board_embeddings or self.config.board_pool_weight != 0
        if use_board_pool:
            features, count = position_feature_terms(self.position, batch, hidden.dtype)
            shared_features = sum(features[1:], features[0])

        def feedback(head, file_logits, rank_logits, depth):
            if tokens is not None:
                cells = self.board_feedbacks[str(depth)](tokens)
                selected = attend_board(file_logits, rank_logits, cells)
                if use_board_pool:
                    pooled = (cells.sum(dim=1) + shared_features) / count
                if embeddings is not None:
                    embeddings.append(pooled)
                if self.config.board_pool_weight:
                    selected = selected + self.config.board_pool_weight * pooled
                return selected
            return head.embed(file_logits, rank_logits)

        exits = [{} for _ in self.schedule]
        for depth, block in enumerate(self.blocks, start=1):
            hidden = block(hidden)
            if depth in self.from_layers:
                stage = self.from_layers.index(depth)
                file_logits, rank_logits = self.from_heads[stage](hidden)
                exits[stage].update(from_file=file_logits, from_rank=rank_logits)
                hidden = hidden + feedback(self.from_heads[stage], file_logits, rank_logits, depth)
            if depth in self.to_layers:
                stage = self.to_layers.index(depth)
                file_logits, rank_logits = self.to_heads[stage](hidden)
                exits[stage].update(to_file=file_logits, to_rank=rank_logits)
                if stage < len(self.schedule) - 1:
                    hidden = hidden + feedback(self.to_heads[stage], file_logits, rank_logits, depth)
        if embeddings is not None:
            return exits, embeddings
        return exits

    def forward(self, batch):
        return self.forward_exits(batch)[-1]

    def config_dict(self):
        return asdict(self.config)
