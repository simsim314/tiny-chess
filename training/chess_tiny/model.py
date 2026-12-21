"""The requested averaged 12D embedding and conditional 12 -> 2 -> 12 ResNet."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import mean_position_features


@dataclass
class ModelConfig:
    width: int = 12
    bottleneck: int = 2
    blocks: int = 30
    destination_blocks: int = 2
    encode_fullmove: bool = True


class ResidualBlock(nn.Module):
    def __init__(self, width: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(width, bottleneck)
        self.up = nn.Linear(bottleneck, width)
        # Start near the identity so thirty narrow blocks train stably.
        nn.init.normal_(self.up.weight, std=0.01)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.silu(self.down(x)))


class TinyChess(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        # 12 colored piece types x 64 squares x 2 sides to move (+ padding).
        self.piece_square_turn = nn.Embedding(12 * 64 * 2 + 1, c.width, padding_idx=0)
        self.turn_embedding = nn.Embedding(2, c.width)
        self.castling_vectors = nn.Parameter(torch.randn(4, c.width) * 0.1)
        self.ep_embedding = nn.Embedding(8 * 2 + 1, c.width, padding_idx=0)
        self.halfmove_vector = nn.Parameter(torch.randn(c.width) * 0.1)
        self.fullmove_vector = nn.Parameter(torch.randn(c.width) * 0.1) if c.encode_fullmove else None
        self.trunk = nn.Sequential(*(ResidualBlock(c.width, c.bottleneck) for _ in range(c.blocks)))
        self.from_file = nn.Linear(c.width, 8)
        self.from_rank = nn.Linear(c.width, 8)
        self.source_file_embedding = nn.Embedding(8, c.width)
        self.source_rank_embedding = nn.Embedding(8, c.width)
        self.destination_trunk = nn.Sequential(*(
            ResidualBlock(c.width, c.bottleneck) for _ in range(c.destination_blocks)))
        self.to_file = nn.Linear(c.width, 8)
        self.to_rank = nn.Linear(c.width, 8)
        self.register_buffer("squares", torch.arange(64), persistent=False)
        for embedding in (self.piece_square_turn, self.turn_embedding, self.ep_embedding,
                          self.source_file_embedding, self.source_rank_embedding):
            nn.init.normal_(embedding.weight, std=0.1)
            if embedding.padding_idx is not None:
                with torch.no_grad():
                    embedding.weight[embedding.padding_idx].zero_()

    def position_embedding(self, batch: dict[str, torch.Tensor]):
        return mean_position_features(self, batch)

    def encode(self, batch):
        return self.trunk(self.position_embedding(batch))

    def source_logits(self, hidden):
        return self.from_file(hidden), self.from_rank(hidden)

    def destination_logits(self, hidden, source_squares):
        source_squares = source_squares.long()
        source = (self.source_file_embedding(source_squares % 8)
                  + self.source_rank_embedding(source_squares // 8)) / 2
        conditioned = self.destination_trunk(hidden + source)
        return self.to_file(conditioned), self.to_rank(conditioned)

    def forward(self, batch, source_squares=None):
        hidden = self.encode(batch)
        from_file, from_rank = self.source_logits(hidden)
        if source_squares is None:
            source_squares = from_file.argmax(-1) + 8 * from_rank.argmax(-1)
        to_file, to_rank = self.destination_logits(hidden, source_squares)
        return {"from_file": from_file, "from_rank": from_rank,
                "to_file": to_file, "to_rank": to_rank}

    def config_dict(self):
        return asdict(self.config)


def move_loss(logits, batch):
    """Four eight-class cross entropies, summed, with integer coordinate targets."""
    source, target = batch["from_square"].long(), batch["to_square"].long()
    return (F.cross_entropy(logits["from_file"], source % 8)
            + F.cross_entropy(logits["from_rank"], source // 8)
            + F.cross_entropy(logits["to_file"], target % 8)
            + F.cross_entropy(logits["to_rank"], target // 8))
