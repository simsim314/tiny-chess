"""Encode a position in 32 dimensions and reconstruct its board and rule state."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..encoding import PositionEncoder
from ..model import ResidualBlock


METRICS = ("square_accuracy", "occupied_accuracy", "board_exact", "turn_accuracy",
           "castling_accuracy", "castling_bit_accuracy", "ep_accuracy",
           "ep_present_accuracy", "position_exact")
LOSS_NAMES = ("pieces", "turn", "castling", "en_passant")


class PositionReconstruction(nn.Module):
    architecture = "position-reconstruction32"
    decoder_widths = (32, 128, 512, 2048, 64 * 12 + 13)

    def __init__(self):
        super().__init__()
        self.position = PositionEncoder(32)
        self.blocks = nn.Sequential(*(ResidualBlock(32, 8) for _ in range(10)))
        self.decoder = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 512), nn.SiLU(),
                                     nn.Linear(512, 2048), nn.SiLU(), nn.Linear(2048, 64 * 12 + 13))

    def encode(self, batch):
        return self.blocks(self.position(batch))

    def decode_logits(self, descriptor):
        packed = self.decoder(descriptor)
        pieces, turn, castling, ep = packed.split((64 * 12, 1, 4, 8), dim=-1)
        return {"pieces": F.pad(pieces.reshape(-1, 64, 12), (1, 0)),
                "turn": turn.squeeze(-1), "castling": castling, "ep_file": F.pad(ep, (1, 0))}

    def forward(self, batch):
        return self.decode_logits(self.encode(batch))

    def decode(self, descriptor):
        return choices(self.decode_logits(descriptor))

    def initialize_encoder(self, state):
        for name, module in (("position", self.position), ("blocks", self.blocks)):
            prefix = name + "."
            module.load_state_dict({key.removeprefix(prefix): value for key, value in state.items()
                                    if key.startswith(prefix)})


def choices(logits):
    return {"pieces": logits["pieces"].argmax(dim=-1),
            "turn": logits["turn"] >= 0, "castling": logits["castling"] >= 0,
            "ep_file": logits["ep_file"].argmax(dim=-1)}


def balanced_mean(loss, positive):
    positive_count = positive.sum()
    negative_count = positive.numel() - positive_count
    positive_loss = (loss * positive).sum() / positive_count.clamp_min(1)
    negative_loss = (loss * ~positive).sum() / negative_count.clamp_min(1)
    groups = (positive_count > 0).int() + (negative_count > 0).int()
    return (positive_loss + negative_loss) / groups.clamp_min(1)


def reconstruction_losses(logits, target):
    pieces = target["pieces"].long()
    ep = target["ep_file"].long()
    return torch.stack((
        balanced_mean(F.cross_entropy(logits["pieces"].transpose(1, 2), pieces, reduction="none"),
                      pieces != 0) / math.log(13),
        F.binary_cross_entropy_with_logits(logits["turn"], target["turn"].float()) / math.log(2),
        F.binary_cross_entropy_with_logits(logits["castling"], target["castling"].float()) / math.log(2),
        balanced_mean(F.cross_entropy(logits["ep_file"], ep, reduction="none"), ep != 0) / math.log(9),
    ))


@torch.no_grad()
def reconstruction_counts(logits, target):
    predicted = choices(logits)
    square = predicted["pieces"] == target["pieces"]
    occupied = target["pieces"] != 0
    board = square.all(dim=-1)
    turn = predicted["turn"] == target["turn"]
    castling = predicted["castling"] == target["castling"]
    castle_exact = castling.all(dim=-1)
    ep = predicted["ep_file"] == target["ep_file"]
    ep_present = target["ep_file"] != 0
    num = torch.stack((square.sum(), (square & occupied).sum(), board.sum(), turn.sum(),
                       castle_exact.sum(), castling.sum(), ep.sum(), (ep & ep_present).sum(),
                       (board & turn & castle_exact & ep).sum()))
    count = torch.full_like(num, len(board))
    count[0] *= 64
    count[1] = occupied.sum()
    count[5] *= 4
    count[7] = ep_present.sum()
    return num, count
