"""Train a position encoder to predict the complete legal move mask."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .auxiliary_legality import balanced_legal_targets
from .encoding import PositionEncoder
from .model import ResidualBlock


class LegalListChess(nn.Module):
    architecture = "legal-list10"
    encoder_width = 64
    encoder_bottleneck = 16

    def __init__(self, encode_fullmove=True):
        super().__init__()
        self.encode_fullmove = encode_fullmove
        self.position = PositionEncoder(width=self.encoder_width, encode_fullmove=encode_fullmove)
        self.blocks = nn.Sequential(*(ResidualBlock(self.encoder_width, self.encoder_bottleneck) for _ in range(10)))
        self.head = self.make_head()

    def make_head(self):
        return nn.Sequential(nn.Linear(self.encoder_width, 256), nn.SiLU(), nn.Linear(256, 4096))

    def encode(self, batch):
        return self.blocks(self.position(batch))

    def forward(self, batch):
        return self.head(self.encode(batch))

    def config_dict(self):
        return {"width": self.encoder_width, "bottleneck": self.encoder_bottleneck, "blocks": 10, "head_width": 256,
                "outputs": 4096, "encode_fullmove": self.encode_fullmove}


class LegalListWide(LegalListChess):
    """Decode a compact position representation with wider residual blocks."""

    architecture = "legal-list-wide"
    encoder_width = 32
    encoder_bottleneck = 8
    decoder_blocks = 12
    decoder_width = 1024
    decoder_bottleneck = 256

    def __init__(self, encode_fullmove=True, *, encoder_width=None, encoder_bottleneck=None,
                 decoder_blocks=None, decoder_width=None, decoder_bottleneck=None, decoder_hidden_widths=None):
        if encoder_width is not None:
            self.encoder_width = encoder_width
        if encoder_bottleneck is not None:
            self.encoder_bottleneck = encoder_bottleneck
        if decoder_blocks is not None:
            self.decoder_blocks = decoder_blocks
        if decoder_width is not None:
            self.decoder_width = decoder_width
        if decoder_bottleneck is not None:
            self.decoder_bottleneck = decoder_bottleneck
        self.decoder_hidden_widths = tuple(decoder_hidden_widths or ())
        super().__init__(encode_fullmove)

    def make_head(self):
        if self.decoder_hidden_widths:
            layers = []
            width = self.encoder_width
            for hidden in self.decoder_hidden_widths:
                layers.extend((nn.Linear(width, hidden), nn.SiLU()))
                width = hidden
            return nn.Sequential(*layers, nn.Linear(width, 4096))
        width = self.decoder_width
        return nn.Sequential(nn.Linear(self.encoder_width, width),
                             *(ResidualBlock(width, self.decoder_bottleneck) for _ in range(self.decoder_blocks)),
                             nn.Linear(width, 4096))

    def config_dict(self):
        config = {**super().config_dict(), "head_width": self.decoder_width, "decoder_blocks": self.decoder_blocks,
                  "decoder_bottleneck": self.decoder_bottleneck, "frozen_encoder": False}
        if self.decoder_hidden_widths:
            config.update(head_width=self.decoder_hidden_widths[-1], decoder_blocks=0,
                          decoder_hidden_widths=list(self.decoder_hidden_widths))
        return config


class LegalListProbe(LegalListWide):
    """Train the wider decoder on the existing, frozen 64D representation."""

    architecture = "legal-list-probe"
    encoder_width = LegalListChess.encoder_width
    encoder_bottleneck = LegalListChess.encoder_bottleneck
    decoder_blocks = 4
    decoder_width = 512
    decoder_bottleneck = 128

    def __init__(self, encode_fullmove=True):
        super().__init__(encode_fullmove)
        self.position.requires_grad_(False)
        self.blocks.requires_grad_(False)

    def load_encoder(self, state_dict):
        for name, module in (("position", self.position), ("blocks", self.blocks)):
            prefix = name + "."
            module.load_state_dict({key[len(prefix):]: value for key, value in state_dict.items()
                                    if key.startswith(prefix)})

    def config_dict(self):
        return {**super().config_dict(), "frozen_encoder": True}


class SourceSquareHead(nn.Module):
    def __init__(self, width, bottleneck, encode_fullmove):
        super().__init__()
        self.layers = nn.Sequential(*(ResidualBlock(width, bottleneck) for _ in range(14)))
        self.position = PositionEncoder(width, encode_fullmove)
        self.own_squares = nn.Embedding(64, width)
        nn.init.normal_(self.own_squares.weight, std=0.1)
        self.finish = nn.Sequential(*(ResidualBlock(width, bottleneck) for _ in range(2)))
        self.classifier = nn.Linear(width, 64)

    def own_square_features(self, batch):
        color_offset = 6 * batch["turn"].long()[:, None]
        pieces = batch["pieces"]
        own = ((pieces > color_offset) & (pieces <= color_offset + 6)).to(self.own_squares.weight.dtype)
        return (own @ self.own_squares.weight) / own.sum(-1, keepdim=True).clamp_min(1)

    def features(self, shared, batch):
        x = self.layers(shared)
        x = x + self.position(batch) + self.own_square_features(batch)
        return self.finish(x)

    def forward(self, shared, batch):
        return self.classifier(self.features(shared, batch))

    def tail_parameters(self):
        yield from self.layers[1:].parameters()
        yield from self.finish.parameters()
        yield from self.classifier.parameters()


class LegalListSource32(LegalListWide):
    architecture = "legal-list-source32"

    def __init__(self, encode_fullmove=True):
        super().__init__(encode_fullmove)
        self.source = SourceSquareHead(self.encoder_width, self.encoder_bottleneck, encode_fullmove)

    def config_dict(self):
        return {**super().config_dict(), "source_blocks_before_fusion": len(self.source.layers),
                "source_blocks_after_fusion": len(self.source.finish), "source_outputs": 64,
                "source_updates_shared_encoder": False}

    def forward(self, batch):
        shared = self.encode(batch)
        return self.head(shared), self.source(shared.detach(), batch)

    def source_probabilities(self, batch):
        return self.source(self.encode(batch).detach(), batch).softmax(dim=-1)


class LegalListSourceSide32(LegalListSource32):
    architecture = "legal-list-source32-side"
    side_widths = (32, 256, 1024, 256, 64)

    def __init__(self, encode_fullmove=True, *, train_source_tail=False):
        super().__init__(encode_fullmove)
        self.requires_grad_(False)
        self.train_source_tail = train_source_tail
        if train_source_tail:
            for parameter in self.source.tail_parameters():
                parameter.requires_grad_(True)
        self.side = wide_square_head()

    def config_dict(self):
        return {**super().config_dict(), "frozen_encoder": True, "source_side_widths": list(self.side_widths)}

    def forward(self, batch):
        shared = self.encode(batch)
        features = self.source.features(shared, batch)
        legal, side = self.head(shared), self.side(features)
        if self.train_source_tail:
            return legal, self.source.classifier(features), side
        return legal, side

    def source_probabilities(self, batch):
        features = self.source.features(self.encode(batch), batch)
        head = self.source.classifier if self.train_source_tail else self.side
        return head(features).softmax(dim=-1)


def wide_square_head():
    return nn.Sequential(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, 1024), nn.SiLU(),
                         nn.Linear(1024, 256), nn.SiLU(), nn.Linear(256, 64))


class LegalListDestination32(LegalListSourceSide32):
    architecture = "legal-list-destination32"

    def __init__(self, encode_fullmove=True, *, hard_source=False):
        super().__init__(encode_fullmove)
        self.requires_grad_(False)
        self.hard_source = hard_source
        self.destination_position = PositionEncoder(32, encode_fullmove)
        if hard_source:
            self.destination_sources = nn.Embedding(64, 32)
            nn.init.normal_(self.destination_sources.weight, std=0.1)
        self.destination_blocks = nn.Sequential(ResidualBlock(32, 8), ResidualBlock(32, 8))
        self.destination_classifier = nn.Linear(32, 64)
        self.destination_side = wide_square_head()

    def config_dict(self):
        conditioning = "softmax_weighted_board_and_selected_square" if self.hard_source else "softmax_weighted_board"
        return {**super().config_dict(), "destination_blocks": len(self.destination_blocks),
                "destination_outputs": 64, "destination_side_widths": list(self.side_widths),
                "destination_source_conditioning": conditioning}

    def destination_features(self, source_features, source_logits, batch, from_square):
        position, cells = self.destination_position.forward_with_cells(batch)
        probabilities = source_logits.softmax(dim=-1)
        focused_board = torch.bmm(probabilities[:, None], cells).squeeze(1)
        features = source_features + position + focused_board
        if self.hard_source:
            features = features + self.destination_sources(from_square)
        return self.destination_blocks(features)

    def forward(self, batch):
        shared = self.encode(batch)
        source_features = self.source.features(shared, batch)
        source_logits = self.source.classifier(source_features)
        from_square = source_logits.argmax(dim=-1)
        destination = self.destination_features(source_features, source_logits, batch, from_square)
        return (self.head(shared), source_logits, self.side(source_features),
                self.destination_classifier(destination), self.destination_side(destination), from_square)

    def source_probabilities(self, batch):
        return self.source(self.encode(batch), batch).softmax(dim=-1)


class GivenSourceDestination32(nn.Module):
    architecture = "destination-resnet32"

    def __init__(self, encode_fullmove=True):
        super().__init__()
        self.encode_fullmove = encode_fullmove
        self.destination_position = PositionEncoder(32, encode_fullmove)
        self.destination_sources = nn.Embedding(64, 32)
        nn.init.normal_(self.destination_sources.weight, std=0.1)
        self.destination_prefix = nn.Sequential(*(ResidualBlock(32, 8) for _ in range(3)))
        self.destination_tail = nn.Sequential(*(ResidualBlock(32, 8) for _ in range(5)))
        self.destination_classifier = nn.Linear(32, 64)
        self.destination_side = wide_square_head()

    def config_dict(self):
        return {"width": 32, "bottleneck": 8, "encode_fullmove": self.encode_fullmove,
                "destination_blocks": len(self.destination_prefix) + len(self.destination_tail),
                "destination_side_block": len(self.destination_prefix), "destination_outputs": 64,
                "destination_side_widths": [32, 256, 1024, 256, 64], "destination_source_conditioning": "provided_square"}

    def forward(self, batch):
        position = self.destination_position(batch)
        source = self.destination_sources(batch["from_square"].long())
        intermediate = self.destination_prefix(position + source)
        return self.destination_classifier(self.destination_tail(intermediate)), self.destination_side(intermediate)


def square_choice_penalties(logits, allowed):
    choices = logits.detach().argmax(dim=-1)
    illegal = ~allowed.gather(1, choices[:, None]).squeeze(1)
    has_legal = allowed.any(dim=-1)
    # A position with no legal move cannot supply a legal-alternatives loss.
    possible = allowed | ~has_legal[:, None]
    allowed_logits = logits.masked_fill(~possible, -torch.inf)
    penalty = logits.logsumexp(-1) - allowed_logits.logsumexp(-1)
    return choices, illegal, penalty, has_legal


def source_square_losses(logits, targets, legal):
    """Train one softmax over 64 squares and penalize an illegal raw choice."""
    choices, illegal, penalty, _ = square_choice_penalties(logits, legal.any(dim=-1))
    legality = (penalty * illegal).mean() / math.log(64)
    illegal_rate = illegal.float().mean()
    if targets is None:
        return None, legality, illegal_rate[None]
    classification = F.cross_entropy(logits, targets) / math.log(64)
    metrics = torch.stack(((choices == targets).float().mean(), illegal_rate))
    return classification, legality, metrics


def destination_square_loss(logits, allowed):
    """Penalize an illegal destination only for a source that has legal moves."""
    _, illegal, penalty, has_legal = square_choice_penalties(logits, allowed)
    wrong = illegal & has_legal
    eligible = has_legal.sum()
    loss = (penalty * wrong).sum() / (eligible.clamp_min(1) * math.log(64))
    return loss, wrong.sum(), eligible


def recorded_destination_loss(logits, targets, source_matches):
    """Normalized cross-entropy on destinations whose selected source matches."""
    targets = targets.masked_fill(~source_matches, -100)
    return F.cross_entropy(logits, targets, reduction="sum") / (source_matches.sum().clamp_min(1) * math.log(64))


def given_source_destination_loss(logits, allowed, targets, weights):
    """Mix losses per position and use the full legality weight for unlabelled positions."""
    chosen, illegal, penalty, has_legal = square_choice_penalties(logits, allowed)
    labelled = ((targets >= 0) & (targets < 64)
                & allowed.gather(1, targets.clamp(0, 63)[:, None]).squeeze(1))
    recorded = F.cross_entropy(logits, targets.masked_fill(~labelled, -100), reduction="none")
    wrong = illegal & has_legal
    legality = penalty * wrong
    weighted_legality = torch.where(labelled, weights["legality"] * legality, legality)
    denominator = has_legal.sum().clamp_min(1) * math.log(64)
    recorded_loss = recorded.sum() / denominator
    legality_loss = legality.sum() / denominator
    loss = weights["recorded"] * recorded_loss + weighted_legality.sum() / denominator
    return loss, wrong.sum(), has_legal.sum(), labelled.sum(), (labelled & (chosen == targets)).sum(), recorded_loss, legality_loss


def legal_list_loss(logits, legal):
    target, weights = balanced_legal_targets(legal, logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, weights, reduction="sum")


def legal_list_quality_penalties(logits, legal):
    """Smooth precision and worst-label penalties around the zero-logit cutoff."""
    target = legal.flatten(1)
    selected = torch.sigmoid(logits * 2)
    true_positives = (selected * target).sum()
    precision_penalty = 1 - true_positives / selected.sum().clamp_min(1e-8)

    # An exact list requires every label to be on the right side of the cutoff.
    worst_error = torch.where(target, -logits, logits).amax(-1)
    exact_penalty = F.softplus(worst_error).mean() / math.log(2)
    return precision_penalty, exact_penalty


@torch.no_grad()
def legal_list_counts(logits, legal):
    # The mask contains independent labels, with flat index from * 64 + to.
    target = legal.flatten(1)
    predicted = logits >= 0
    true_positive = (predicted & target).sum()
    exact = (predicted == target).all(-1).sum()
    return torch.stack((true_positive, predicted.sum(), target.sum(), exact)).tolist()
