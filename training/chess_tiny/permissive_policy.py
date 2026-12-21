"""Signed square embeddings and a destination policy conditioned on a legal source."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import ctypes as ct
from functools import partial
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from .king_capture import compile_generator
from .monitor import Monitor, write_json
from .selfplay import stopping_signals
from .train import atomic_checkpoint, trim_history
from .weight_average import CumulativeWeightAverage, FixedPolicyLegalityTest, RecentTrainingPositions, pull_toward_average


ARCHITECTURE = "permissive-policy64-14"
LEGACY_ARCHITECTURE = "permissive-policy64"
AUX_ARCHITECTURE = "permissive-policy64-aux8-11"
EXTENDED_ARCHITECTURE = "permissive-policy64-22"
ONE_HOT_ARCHITECTURE = "permissive-policy64-16"
DEEP_ONE_HOT_ARCHITECTURE = "permissive-policy64-32"
SOURCE_BLOCKS = 10
DESTINATION_BLOCKS = 4
AUX_SOURCE_BLOCK = 8
AUX_DESTINATION_BLOCK = 11
EXT_SOURCE_BLOCK = 18
EXT_DESTINATION_BLOCK = 22
EXT_AUX_SOURCE_BLOCK = 16
EXT_AUX_DESTINATION_BLOCK = 19
PREVIOUS_POLICY_WEIGHT = 0.1
EXT_WARMUP_POSITIONS = 10_000_000
REPLACEMENT_WIDTHS = (64, 128, 256, 512, 1024, 512, 256, 64)
REPLACEMENT_POSITIONS = 20_000_000
ONE_HOT_STAGE_BLOCKS = 8
ONE_HOT_AUX_SOURCE_BLOCK = 5
ONE_HOT_AUX_DESTINATION_BLOCK = 12
ONE_HOT_AUX_WIDTHS = (64, 256, 512, 1024, 512, 256, 64)
ONE_HOT_AUX_WEIGHT = 1.0
ONE_HOT_AUX_TAPER_START = 100_000_000
ONE_HOT_AUX_TAPER_END = 200_000_000
ONE_HOT_AUX_TERMINAL_WEIGHT = 0.1
ONE_HOT_POSITIONS = 400_000_000
ONE_HOT_IMITATION_POSITIONS = 100_000_000
ONE_HOT_TERMINAL_LR = 1e-5
DEEP_ONE_HOT_STAGE_BLOCKS = 16
DEEP_ONE_HOT_SOURCE_BRANCH_BLOCKS = 12
UNIFORM_SOURCE_INITIAL_PROBABILITY = 0.05
UNIFORM_SOURCE_TAPER_START = 100_000_000
UNIFORM_SOURCE_TAPER_END = 200_000_000
SOURCE_SIDE_BLOCKS = 6
SOURCE_SIDE_POSITIONS = 250_000_000
SOURCE_SIDE_IMITATION_POSITIONS = 50_000_000
SOURCE_SIDE_IMITATION_WEIGHT = 0.1
SOURCE_SIDE_DECAY_POSITIONS = 50_000_000
SOURCE_SIDE_TRANSITION_LR = 1e-4
EMA_PROBE_POSITIONS = 131_072
EMA_PROBE_UPDATES = 25
EMA_PROBE_SAMPLE = 10_000
EMA_PROBE_WINDOW = 13
WEIGHT_AVERAGE_TEST_EVERY = 250
WEIGHT_AVERAGE_TEST_POSITIONS = 10_000
WEIGHT_AVERAGE_HOLDOUT_SHARDS = 4
WEIGHT_AVERAGE_HOLDOUT_BATCH = 8192
WEIGHT_AVERAGE_HOLDOUT_RULES = "king-capture-opponent-only"
DESTINATION_LR_FACTORS = (1.0, 1.1, 1.2, 1.3, 0.9, 0.8, 0.7, 0.2)
DESTINATION_MEAN_PULL = 0.001
REPLACED_HEAD = "extension.destination_auxiliary."
SOURCE_TEMPERATURE = 1.0
CHECKPOINT_SECONDS = 300
IMITATION_FRACTION = 0.05
GENERATED_FRACTION = 0.05


class PositionInput:
    def __init__(self, path):
        library = ct.CDLL(str(path))
        pointer = ct.c_void_p
        self.from_fens = library.policy_fens
        self.from_fens.argtypes = [pointer, pointer, ct.c_int, pointer, pointer, pointer]
        self.from_fens.restype = ct.c_int
        self.from_arrays = library.policy_arrays
        self.from_arrays.argtypes = [pointer, pointer, pointer, pointer, ct.c_int, pointer, pointer]
        self.from_arrays.restype = None

    def fens(self, fens):
        if fens.null_count:
            raise ValueError("Position FEN is missing.")
        if not pa.types.is_string(fens.type):
            fens = fens.cast(pa.string())
        count = len(fens)
        tokens = np.empty((count, 64), dtype=np.uint8)
        masks = np.empty((count, 64), dtype=np.int64)
        turns = np.empty(count, dtype=np.uint8)
        if count:
            _, offsets, data = fens.buffers()
            result = self.from_fens(offsets.address + 4 * fens.offset, data.address, count,
                                    tokens.ctypes.data, turns.ctypes.data, masks.ctypes.data)
            if result < 0:
                raise ValueError(f"Invalid FEN: {fens[-result - 1].as_py()!r}")
        eligible = (masks != 0).any(axis=1)
        return tokens[eligible], turns[eligible], masks[eligible]

    def personal(self, data, indices):
        pieces, turns, castling, ep = (np.ascontiguousarray(data[key][indices], dtype=np.uint8)
                                       for key in ("pieces", "turn", "castling", "ep_file"))
        count = len(indices)
        tokens = np.empty((count, 64), dtype=np.uint8)
        masks = np.empty((count, 64), dtype=np.int64)
        self.from_arrays(pieces.ctypes.data, turns.ctypes.data, castling.ctypes.data, ep.ctypes.data,
                         count, tokens.ctypes.data, masks.ctypes.data)
        source, target = (data[key][indices].astype(np.int64) for key in ("from_square", "to_square"))
        if not np.all((masks[np.arange(count), source] >> target) & 1):
            raise ValueError("A recorded move is absent from the permissive move generator.")
        return (tokens, turns, masks), source, target


class BoardBlock(nn.Module):
    def __init__(self, *, identity_init=False):
        super().__init__()
        self.compress = nn.Linear(64, 16)
        self.expand = nn.Linear(16, 64)
        self.alpha = nn.Parameter(torch.tensor(0.0 if identity_init else 0.1))
        if identity_init:
            nn.init.zeros_(self.expand.weight)
            nn.init.zeros_(self.expand.bias)

    def forward(self, hidden, board):
        return hidden + self.expand(F.silu(self.compress(hidden))) + self.alpha * board


class PolicyBoard(nn.Module):
    def __init__(self, *, learn_encoding=True):
        super().__init__()
        if learn_encoding:
            self.token_logits = nn.Parameter(torch.logit(torch.arange(1, 16, dtype=torch.float32) / 16))
        self.register_buffer("square_bits", torch.arange(64), persistent=False)

    def board_input(self, tokens, turn):
        magnitudes = torch.cat((self.token_logits.new_zeros(1), self.token_logits.sigmoid()))
        return magnitudes[tokens.long()] * (1 - 2 * turn.float())[:, None]

    @staticmethod
    def own_squares(tokens, turn):
        white = ((tokens >= 1) & (tokens <= 6)) | (tokens == 14)
        black = ((tokens >= 7) & (tokens <= 12)) | (tokens == 15)
        return torch.where(turn[:, None].bool(), black, white)

    def targets(self, masks, source):
        selected = masks.gather(1, source[:, None])
        return ((selected >> self.square_bits) & 1).bool()


class PermissivePolicy(PolicyBoard):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(BoardBlock() for _ in range(SOURCE_BLOCKS))
        self.source_head = nn.Linear(64, 64)
        self.source_embedding = nn.Embedding(64, 64)
        self.destination_hidden = nn.Linear(64, 64)
        self.destination_head = nn.Linear(64, 64)
        self.destination_blocks = nn.ModuleList(BoardBlock(identity_init=True) for _ in range(DESTINATION_BLOCKS))

    def source_features(self, tokens, turn):
        board = self.board_input(tokens, turn)
        hidden = board
        for depth, block in enumerate(self.blocks, start=1):
            hidden = block(hidden, board)
            if depth == AUX_SOURCE_BLOCK:
                intermediate = hidden
        return intermediate, hidden, board

    def forward(self, tokens, turn):
        _, hidden, board = self.source_features(tokens, turn)
        return hidden, board, self.source_head(hidden).masked_fill(~self.own_squares(tokens, turn), -torch.inf)

    def condition_destination(self, hidden, source_choice):
        return hidden + source_choice @ self.source_embedding.weight

    def destination(self, hidden, board, source_choice):
        hidden = self.condition_destination(hidden, source_choice)
        return self.destination_logits(hidden, board)

    def destination_logits(self, hidden, board, start=0):
        hidden = self.destination_features(hidden, board, start)
        return self.destination_head(F.silu(self.destination_hidden(hidden)))

    def destination_features(self, hidden, board, start=0):
        for index in range(start, len(self.destination_blocks)):
            hidden = self.destination_blocks[index](hidden, board)
        return hidden

def sample_legal_source(legal_logits, *, generator=None, uniform_probability=0.0):
    # The hard sample chooses the move mask. The soft sample supplies its gradient.
    noise = -torch.empty_like(legal_logits).exponential_(generator=generator).log()
    scores = legal_logits + noise
    source = scores.argmax(1)
    soft = (scores / SOURCE_TEMPERATURE).softmax(1)
    if uniform_probability > 0:
        explore = torch.rand(len(source), device=source.device, generator=generator) < uniform_probability
        uniform = noise.masked_fill(~legal_logits.isfinite(), -torch.inf).argmax(1)
        source = torch.where(explore, uniform, source)
        # Exploration is independent of the policy logits.
        soft = soft.masked_fill(explore[:, None], 0)
    hard = F.one_hot(source, num_classes=legal_logits.shape[1]).to(soft.dtype)
    return source, hard + (soft - soft.detach())


class AuxiliaryPolicy(nn.Module):
    def __init__(self, backbone, *, train_backbone=False):
        super().__init__()
        self.backbone = backbone
        self.set_backbone_trainable(train_backbone)
        self.source_head = auxiliary_head()
        self.destination_head = auxiliary_head()

    def set_backbone_trainable(self, enabled):
        self.train_backbone = enabled
        self.backbone.requires_grad_(enabled).train(enabled)

    def features(self, tokens, turn, moves):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.train_backbone):
            early, hidden, board = self.backbone.source_features(tokens, turn)
            own = self.backbone.own_squares(tokens, turn)
            legal_sources = moves != 0
            main_sources = self.backbone.source_head(hidden).masked_fill(~own, -torch.inf)
            source, source_choice = sample_legal_source(main_sources.masked_fill(~legal_sources, -torch.inf))
            destination_input = self.backbone.condition_destination(hidden, source_choice)
            for block in self.backbone.destination_blocks[:AUX_DESTINATION_BLOCK - SOURCE_BLOCKS]:
                destination_input = block(destination_input, board)
        return early, destination_input, own, legal_sources, self.backbone.targets(moves, source), main_sources, board


def auxiliary_head():
    return nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 1024),
                         nn.SiLU(), nn.Linear(1024, 64))


class PolicyExtension(nn.Module):
    def __init__(self):
        super().__init__()
        self.source_blocks = nn.ModuleList(BoardBlock(identity_init=True) for _ in range(4))
        self.destination_blocks = nn.ModuleList(BoardBlock(identity_init=True) for _ in range(4))
        self.source_head = nn.Linear(64, 64)
        self.source_embedding = nn.Embedding(64, 64)
        self.destination_hidden = nn.Linear(64, 64)
        self.destination_head = nn.Linear(64, 64)
        self.source_auxiliary = auxiliary_head()
        self.destination_auxiliary = auxiliary_head()

    def source_features(self, hidden, board):
        for depth, block in enumerate(self.source_blocks, start=SOURCE_BLOCKS + DESTINATION_BLOCKS + 1):
            hidden = block(hidden, board)
            if depth == EXT_AUX_SOURCE_BLOCK:
                early = hidden
        return early, hidden

    def forward(self, hidden, board, own, legal_sources, moves, backbone, *, train_auxiliary=True):
        auxiliary_grad = torch.is_grad_enabled() and train_auxiliary
        early_source, hidden = self.source_features(hidden, board)
        with torch.set_grad_enabled(auxiliary_grad):
            auxiliary_source = self.source_auxiliary(early_source).masked_fill(~own, -torch.inf)
        source_logits = self.source_head(hidden).masked_fill(~own, -torch.inf)
        source, choice = sample_legal_source(source_logits.masked_fill(~legal_sources, -torch.inf))
        early, final = self.destination_features(hidden, board, choice)
        with torch.set_grad_enabled(auxiliary_grad):
            auxiliary_destination = self.auxiliary_destination_logits(early, board, choice)
        return (source_logits, self.destination_logits(final), auxiliary_source, auxiliary_destination,
                backbone.targets(moves, source), hidden)

    def destination_features(self, hidden, board, choice):
        hidden = hidden + choice @ self.source_embedding.weight
        for depth, block in enumerate(self.destination_blocks, start=EXT_SOURCE_BLOCK + 1):
            hidden = block(hidden, board)
            if depth == EXT_AUX_DESTINATION_BLOCK:
                early = hidden
        return early, hidden

    def destination_logits(self, hidden):
        return self.destination_head(F.silu(self.destination_hidden(hidden)))

    def auxiliary_destination_logits(self, hidden, board, source_choice):
        head = self.destination_auxiliary
        return head(hidden, board, source_choice) if isinstance(head, ReplacementHead) else head(hidden)


class ExtendedPolicy(AuxiliaryPolicy):
    def __init__(self, backbone):
        super().__init__(backbone)
        self.extension = PolicyExtension()

    def optimizer_groups(self, auxiliary_lr, backbone_lr, extension_lr):
        new_auxiliary = list(self.extension.source_auxiliary.parameters()) + list(self.extension.destination_auxiliary.parameters())
        auxiliary = list(self.source_head.parameters()) + list(self.destination_head.parameters()) + new_auxiliary
        auxiliary_ids = {id(parameter) for parameter in new_auxiliary}
        new_main = [p for p in self.extension.parameters() if id(p) not in auxiliary_ids]
        return [{"params": auxiliary, "lr": auxiliary_lr}, {"params": list(self.backbone.parameters()), "lr": backbone_lr},
                {"params": new_main, "lr": extension_lr}]


def legal_mass_loss(logits, legal):
    return (logits.logsumexp(1) - logits.masked_fill(~legal, -torch.inf).logsumexp(1)).mean()


def illegal_top_count(logits, legal):
    return (~legal.gather(1, logits.argmax(1, keepdim=True))).sum()


class ReplacementHead(nn.Sequential):
    def __init__(self, *layers, board_skip=False, source_skip=False):
        super().__init__(*layers)
        hidden_layers = sum(isinstance(layer, nn.SiLU) for layer in self)
        self.board_gains = nn.Parameter(torch.zeros(hidden_layers + 2)) if board_skip or source_skip else None
        self.source_gains = nn.Parameter(torch.zeros(hidden_layers)) if source_skip else None

    def forward(self, hidden, board=None, source_choice=None):
        if self.board_gains is None:
            return super().forward(hidden)
        hidden = hidden + self.board_gains[0] * board
        for index, layer in enumerate(self):
            hidden = layer(hidden)
            if isinstance(layer, nn.SiLU):
                stage = index // 2
                squares = hidden[:, :64] + self.board_gains[stage + 1] * board
                if self.source_gains is None:
                    hidden = torch.cat((squares, hidden[:, 64:]), dim=1)
                else:
                    source = hidden[:, 64:128] + self.source_gains[stage] * source_choice
                    hidden = torch.cat((squares, source, hidden[:, 128:]), dim=1)
        return hidden + self.board_gains[-1] * board


def replacement_head(*, board_skip=False, source_skip=False, widths=REPLACEMENT_WIDTHS):
    layers = []
    for before, after in zip(widths, widths[1:]):
        layers.extend((nn.Linear(before, after), nn.SiLU()))
    return ReplacementHead(*layers[:-1], board_skip=board_skip, source_skip=source_skip)


class SourceConditionedBlock(BoardBlock):
    def __init__(self):
        super().__init__()
        self.source_gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, hidden, board, source_choice):
        return super().forward(hidden, board) + self.source_gain * source_choice


class PolicyBranch(nn.Module):
    def __init__(self, block, head):
        super().__init__()
        self.block = deepcopy(block)
        self.head = deepcopy(head)

    def forward(self, hidden, board, *condition):
        return self.head(self.block(hidden, board, *condition))


class OneHotPolicy(PolicyBoard):
    def __init__(self, *, deep=False):
        super().__init__()
        self.stage_blocks = DEEP_ONE_HOT_STAGE_BLOCKS if deep else ONE_HOT_STAGE_BLOCKS
        self.auxiliary_logit_inputs = deep
        self.aux_source_block = self.stage_blocks + DEEP_ONE_HOT_SOURCE_BRANCH_BLOCKS if deep else ONE_HOT_AUX_SOURCE_BLOCK
        self.aux_destination_block = 2 * self.stage_blocks if deep else ONE_HOT_AUX_DESTINATION_BLOCK
        self.source_blocks = nn.ModuleList(BoardBlock() for _ in range(self.stage_blocks))
        self.destination_blocks = nn.ModuleList(SourceConditionedBlock() for _ in range(self.stage_blocks))
        self.source_head = nn.Linear(64, 64)
        self.destination_head = nn.Linear(64, 64)
        self.source_auxiliary = replacement_head(board_skip=True, widths=ONE_HOT_AUX_WIDTHS)
        self.destination_auxiliary = replacement_head(board_skip=True, source_skip=True, widths=ONE_HOT_AUX_WIDTHS)
        self.destination_branches = nn.ModuleList()
        self.source_branches = nn.ModuleList()
        self.source_side = nn.ModuleList()
        if deep:
            self.add_source_side(DEEP_ONE_HOT_SOURCE_BRANCH_BLOCKS)

    def source_features(self, board, *, stop_before_last=False):
        early = None
        hidden = board
        for depth, block in enumerate(self.source_blocks, start=1):
            if stop_before_last and depth == self.stage_blocks:
                break
            hidden = block(hidden, board)
            if depth == self.aux_source_block:
                early = hidden
        return early, hidden

    def destination_features(self, hidden, board, source_choice, *, stop_before_last=False):
        for depth, block in enumerate(self.destination_blocks, start=self.stage_blocks + 1):
            if stop_before_last and depth == 2 * self.stage_blocks:
                break
            hidden = block(hidden, board, source_choice)
            if depth == self.aux_destination_block:
                early = hidden
        return early, hidden

    def add_destination_branches(self):
        self.destination_branches.extend(PolicyBranch(self.destination_blocks[-1], self.destination_head)
                                         for _ in DESTINATION_LR_FACTORS[1:])

    def add_source_branches(self):
        self.source_branches.extend(PolicyBranch(self.source_blocks[-1], self.source_head)
                                    for _ in DESTINATION_LR_FACTORS[1:])

    def add_source_side(self, blocks=SOURCE_SIDE_BLOCKS):
        self.source_side.extend(BoardBlock().to(self.token_logits.device)
                                for _ in range(blocks))

    def source_descriptor(self, hidden, board):
        for block in self.source_side:
            hidden = block(hidden, board)
        return hidden

    def source_logits(self, shared, board):
        return self.source_head(self.source_descriptor(shared, board))

    def set_source_side_warmup(self, frozen):
        self.requires_grad_(not frozen)
        if frozen:
            self.source_side.requires_grad_(True)
            self.source_head.requires_grad_(True)


def scale_gradient(value, factor):
    fixed = value.detach()
    return fixed + (value - fixed) * factor


def branch_legality(logits, legal):
    losses = (logits.logsumexp(2) - logits.masked_fill(~legal, -torch.inf).logsumexp(2)).mean(1)
    selected = logits.argmax(2).transpose(0, 1)
    return losses, (~legal.gather(1, selected)).sum(0)


def one_hot_loss_and_metrics(model, inputs, recorded_source, recorded_target, *, imitation_weight, auxiliary_weight,
                             generator=None, source_only=False, uniform_source_probability=0.0,
                             measure_recorded_moves=False):
    tokens, turn, masks = inputs
    board = model.board_input(tokens, turn)
    own = model.own_squares(tokens, turn)
    legal_sources = masks != 0
    if model.source_branches:
        early_source, fork = model.source_features(board, stop_before_last=True)
        hidden = model.source_blocks[-1](fork, board)
        # Normalize the shared gradient for legality while preserving each branch's gradient.
        # The primary branch also feeds the destination stage through the ordinary path.
        branches = len(model.source_branches) + 1
        source_fork = scale_gradient(fork, 1 / branches)
        source_board = scale_gradient(board, 1 / branches)
        primary = model.source_head(model.source_blocks[-1](source_fork, source_board))
        source_logits = torch.stack([primary, *(branch(source_fork, source_board) for branch in model.source_branches)])
        source_losses, source_errors = branch_legality(source_logits.masked_fill(~own, -torch.inf), legal_sources)
    else:
        early_source, hidden = model.source_features(board)
    source_descriptor = model.source_descriptor(hidden, board)
    sources = model.source_head(source_descriptor).masked_fill(~own, -torch.inf)
    auxiliary_source = source_descriptor if model.auxiliary_logit_inputs else early_source
    aux_sources = model.source_auxiliary(auxiliary_source, board).masked_fill(~own, -torch.inf)
    with torch.set_grad_enabled(torch.is_grad_enabled() and not source_only):
        source, choice = sample_legal_source(sources.masked_fill(~legal_sources, -torch.inf), generator=generator,
                                             uniform_probability=uniform_source_probability)
        if model.destination_branches:
            early_destination, shared = model.destination_features(hidden, board, choice, stop_before_last=True)
            targets = model.destination_head(model.destination_blocks[-1](shared, board, choice))
            branch_targets = torch.stack([targets, *(branch(shared, board, choice) for branch in model.destination_branches)])
        else:
            early_destination, final = model.destination_features(hidden, board, choice)
            targets = model.destination_head(final)
        aux_targets = model.destination_auxiliary(early_destination, board, choice)
        legal_targets = model.targets(masks, source)
    source_loss, to_loss = legal_mass_loss(sources, legal_sources), legal_mass_loss(targets, legal_targets)
    aux_source_loss = legal_mass_loss(aux_sources, legal_sources)
    aux_to_loss = legal_mass_loss(aux_targets, legal_targets)
    count = len(tokens)
    imitation = correct = source_loss.new_zeros(())
    recorded_count = recorded_source.numel()
    if recorded_count and (imitation_weight > 0 or measure_recorded_moves):
        with torch.set_grad_enabled(torch.is_grad_enabled() and imitation_weight > 0):
            recorded_sources = sources[-recorded_count:]
            source_match = recorded_sources.argmax(1) == recorded_source
            if source_only:
                correct = source_match.sum()
                if imitation_weight > 0:
                    imitation = imitation_weight * F.cross_entropy(recorded_sources, recorded_source)
            else:
                recorded_choice = F.one_hot(recorded_source, num_classes=64).to(board.dtype)
                _, recorded_final = model.destination_features(hidden[-recorded_count:], board[-recorded_count:], recorded_choice)
                recorded_targets = model.destination_head(recorded_final)
                correct = (source_match & (recorded_targets.argmax(1) == recorded_target)).sum()
                if imitation_weight > 0:
                    recorded_source_loss = F.cross_entropy(recorded_sources, recorded_source, reduction="sum")
                    recorded_target_loss = F.cross_entropy(recorded_targets, recorded_target, reduction="sum")
                    imitation = (recorded_source_loss + recorded_target_loss) * (imitation_weight / count)
    destination_loss, source_objective = to_loss, source_loss
    if model.destination_branches:
        destination_losses, destination_errors = branch_legality(branch_targets, legal_targets)
        destination_loss = destination_losses.mean()
    if model.source_branches:
        source_objective = scale_gradient(source_losses.mean(), branches)
    loss = source_objective + imitation
    if not source_only:
        loss = loss + destination_loss + auxiliary_weight * (aux_source_loss + aux_to_loss)
    stats = torch.stack((loss.detach() * count, aux_source_loss.detach() * count, aux_to_loss.detach() * count,
                         imitation.detach() * count, illegal_top_count(aux_sources, legal_sources),
                         illegal_top_count(aux_targets, legal_targets), correct, source_loss.detach() * count,
                         to_loss.detach() * count, illegal_top_count(sources, legal_sources),
                         illegal_top_count(targets, legal_targets)))
    if model.destination_branches:
        stats = torch.cat((stats, destination_errors, destination_losses.detach() * count))
    if model.source_branches:
        stats = torch.cat((stats, source_errors, source_losses.detach() * count))
    return loss, stats


def restore_destination_ensemble(model, optimizer, saved):
    original = saved["model"]
    state = model.state_dict()
    base_names = [name for name in state if not name.startswith(("destination_branches.", "source_branches."))]
    previous_has_destinations = saved["setup"].get("destination_ensemble", False)
    expected = set(base_names)
    if previous_has_destinations:
        expected.update(name for name in state if name.startswith("destination_branches."))
    if set(original) != expected:
        raise ValueError("The checkpoint does not match the shared policy.")
    model.load_state_dict({**state, **original})

    stages = [("source", model.source_branches)]
    if not previous_has_destinations:
        stages.insert(0, ("destination", model.destination_branches))
    previous_groups = saved["optimizer"]["param_groups"]
    previous = previous_groups[0]
    groups = optimizer.state_dict()["param_groups"]
    parameter_ids = dict(zip(base_names, previous["params"], strict=True))
    branch_ids = []
    for stage, copies in stages:
        if not copies:
            continue
        block = getattr(model, stage + "_blocks")[-1].state_dict()
        head = getattr(model, stage + "_head").state_dict()
        for branch in copies:
            branch.block.load_state_dict(block)
            branch.head.load_state_dict(head)
        tail = f"{stage}_blocks.{ONE_HOT_STAGE_BLOCKS - 1}."
        branch_ids.extend(parameter_ids[tail + key] for key in block)
        branch_ids.extend(parameter_ids[stage + "_head." + key] for key in head)
    original_state = saved["optimizer"]["state"]
    optimizer_state = {key: original_state[key] for key in previous["params"] if key in original_state}
    for index, group in enumerate(groups[1:], start=1):
        retained = previous_groups[index]["params"] if previous_has_destinations else []
        for old_id, new_id in zip([*retained, *branch_ids], group["params"], strict=True):
            if old_id in original_state:
                optimizer_state[new_id] = deepcopy(original_state[old_id])
    groups[0] = {**previous, "params": groups[0]["params"]}
    optimizer.load_state_dict({"state": optimizer_state, "param_groups": groups})


def restore_source_side(model, optimizer, saved):
    state = model.state_dict()
    original = saved["model"]
    original_names = [name for name in state if not name.startswith("source_side.")]
    if set(original) != set(original_names):
        raise ValueError("The checkpoint does not match the policy before source-side expansion.")
    reused = {name: original[name] for name in original_names if not name.startswith("source_head.")}
    model.load_state_dict({**state, **reused})
    previous, = saved["optimizer"]["param_groups"]
    current, = optimizer.state_dict()["param_groups"]
    if len(previous["params"]) != len(original) or previous["params"] != current["params"][:len(original)]:
        raise ValueError("The saved optimizer does not match the policy before source-side expansion.")
    prior_moments = saved["optimizer"]["state"]
    moments = {key: prior_moments[key] for name, key in zip(original_names, previous["params"], strict=True)
               if name in reused and key in prior_moments}
    optimizer.load_state_dict({"state": moments,
                               "param_groups": [{**previous, "params": current["params"]}]})


@torch.no_grad()
def pull_hybrid_destination(live_parameters, hybrid_parameters):
    for *live, hybrid in zip(*live_parameters, hybrid_parameters, strict=True):
        hybrid.lerp_(torch.stack(live).mean(0), DESTINATION_MEAN_PULL)


def load_replacement_policy(model, saved):
    prior = {name: value for name, value in saved["model"].items() if not name.startswith(REPLACED_HEAD)}
    state = model.state_dict()
    if set(prior) != {name for name in state if not name.startswith(REPLACED_HEAD)}:
        raise ValueError("The source checkpoint does not match the 22-block policy.")
    model.load_state_dict({**state, **prior})


def cosine_auxiliary_lr(peak, positions, budget, terminal=0.0):
    progress = min(1.0, max(0.0, positions / budget))
    return terminal + (peak - terminal) * 0.5 * (1 + math.cos(math.pi * progress))


def linear_auxiliary_lr(peak, positions, budget, terminal=0.0):
    progress = min(1.0, max(0.0, positions / budget))
    return terminal + (peak - terminal) * (1 - progress)


def one_hot_auxiliary_weight(initial, positions):
    return linear_auxiliary_lr(initial, positions - ONE_HOT_AUX_TAPER_START,
                               ONE_HOT_AUX_TAPER_END - ONE_HOT_AUX_TAPER_START,
                               ONE_HOT_AUX_TERMINAL_WEIGHT)


def uniform_source_probability_at(positions):
    return linear_auxiliary_lr(UNIFORM_SOURCE_INITIAL_PROBABILITY, positions - UNIFORM_SOURCE_TAPER_START,
                               UNIFORM_SOURCE_TAPER_END - UNIFORM_SOURCE_TAPER_START)


def log_auxiliary_lr(peak, positions, budget, terminal):
    progress = min(1.0, max(0.0, positions / budget))
    return peak * (terminal / peak) ** progress


def source_side_lr(peak, positions, budget, terminal, *, imitation_positions=0,
                   warmup_positions=SOURCE_SIDE_DECAY_POSITIONS):
    if positions < imitation_positions:
        return peak
    if positions < warmup_positions:
        return log_auxiliary_lr(peak, positions - imitation_positions, warmup_positions - imitation_positions,
                                SOURCE_SIDE_TRANSITION_LR)
    return log_auxiliary_lr(SOURCE_SIDE_TRANSITION_LR, positions - warmup_positions,
                            budget - warmup_positions, terminal)


def cap_auxiliary_batch(downloaded, personal, generated, remaining):
    total = downloaded + personal + generated
    if total <= remaining:
        return downloaded, personal, generated
    own = round(remaining * personal / total)
    extra = round(remaining * generated / total)
    count = min(downloaded, max(1, remaining - own - extra))
    own = min(own, remaining - count) if generated else remaining - count
    return count, own, remaining - count - own


def replacement_loss_and_metrics(model, inputs, recorded_source, recorded_target, *, imitation_weight, train_source=False):
    with torch.set_grad_enabled(torch.is_grad_enabled() and train_source):
        _, destination_input, own, legal_sources, _, _, board = model.features(*inputs)
        hidden = model.backbone.destination_features(destination_input, board, start=AUX_DESTINATION_BLOCK - SOURCE_BLOCKS)
        source_aux_input, source_features = model.extension.source_features(hidden, board)
        main_sources = model.extension.source_head(source_features).masked_fill(~own, -torch.inf)
        source, choice = sample_legal_source(main_sources.masked_fill(~legal_sources, -torch.inf))
        to_aux_input, final = model.extension.destination_features(source_features, board, choice)
        legal_targets = model.backbone.targets(inputs[2], source)
        sources = model.extension.source_auxiliary(source_aux_input).masked_fill(~own, -torch.inf)
        source_loss = legal_mass_loss(sources, legal_sources)
    with torch.no_grad():
        main_targets = model.extension.destination_logits(final)
        main_from_loss = legal_mass_loss(main_sources, legal_sources)
        main_to_loss = legal_mass_loss(main_targets, legal_targets)
    targets = model.extension.auxiliary_destination_logits(to_aux_input, board, choice)
    to_loss = legal_mass_loss(targets, legal_targets)
    loss = source_loss + to_loss if train_source else to_loss
    count, zero = len(hidden), loss.new_zeros(())
    return loss, torch.stack((loss.detach() * count, source_loss.detach() * count, to_loss.detach() * count, zero,
                              illegal_top_count(sources, legal_sources), illegal_top_count(targets, legal_targets), zero,
                              main_from_loss * count, main_to_loss * count, illegal_top_count(main_sources, legal_sources),
                              illegal_top_count(main_targets, legal_targets), zero))


def extended_loss_and_metrics(model, inputs, recorded_source, recorded_target, *, imitation_weight, auxiliary_weight,
                              previous_policy_weight=PREVIOUS_POLICY_WEIGHT):
    early, destination_input, own, legal_sources, previous_targets, previous_sources, board = model.features(*inputs)
    hidden = model.backbone.destination_features(destination_input, board, start=AUX_DESTINATION_BLOCK - SOURCE_BLOCKS)
    sources, destinations, aux_sources, aux_destinations, targets, source_features = model.extension(
        hidden, board, own, legal_sources, inputs[2], model.backbone, train_auxiliary=auxiliary_weight > 0)
    source_loss, to_loss = legal_mass_loss(sources, legal_sources), legal_mass_loss(destinations, targets)
    aux_source_loss, aux_to_loss = legal_mass_loss(aux_sources, legal_sources), legal_mass_loss(aux_destinations, targets)
    count, zero = len(hidden), source_loss.new_zeros(())
    loss = source_loss + to_loss
    if auxiliary_weight > 0:
        loss = loss + auxiliary_weight * (aux_source_loss + aux_to_loss)
    previous_loss = zero
    if previous_policy_weight > 0:
        previous_destinations = model.backbone.destination_head(F.silu(model.backbone.destination_hidden(hidden)))
        previous_loss = legal_mass_loss(previous_sources, legal_sources) + legal_mass_loss(previous_destinations, previous_targets)
        if auxiliary_weight > 0:
            previous_aux_sources = model.source_head(early).masked_fill(~own, -torch.inf)
            previous_aux_destinations = model.destination_head(destination_input)
            previous_loss = previous_loss + auxiliary_weight * (
                legal_mass_loss(previous_aux_sources, legal_sources) + legal_mass_loss(previous_aux_destinations, previous_targets))
        loss = loss + previous_policy_weight * previous_loss
    imitation, correct = zero, zero
    recorded_count = recorded_source.numel()
    if recorded_count and imitation_weight > 0:
        recorded_choice = F.one_hot(recorded_source, num_classes=64).to(hidden.dtype)
        _, recorded_features = model.extension.destination_features(source_features[-recorded_count:],
                                                                    board[-recorded_count:], recorded_choice)
        recorded_destinations = model.extension.destination_logits(recorded_features)
        recorded_sources = sources[-recorded_count:]
        imitation = (F.cross_entropy(recorded_sources, recorded_source, reduction="sum") +
                     F.cross_entropy(recorded_destinations, recorded_target, reduction="sum"))
        imitation = imitation * (imitation_weight / count)
        correct = ((recorded_sources.argmax(1) == recorded_source) &
                   (recorded_destinations.argmax(1) == recorded_target)).sum()
    loss = loss + imitation
    return loss, torch.stack((loss.detach() * count, aux_source_loss.detach() * count, aux_to_loss.detach() * count,
                              imitation.detach() * count, illegal_top_count(aux_sources, legal_sources),
                              illegal_top_count(aux_destinations, targets), correct, source_loss.detach() * count, to_loss.detach() * count,
                              illegal_top_count(sources, legal_sources), illegal_top_count(destinations, targets),
                              previous_loss.detach() * count))


def auxiliary_loss_and_metrics(model, inputs, recorded_source, recorded_target, *, imitation_weight, auxiliary_weight=1.0):
    early, destination_input, own, legal_sources, legal_targets, main_sources, board = model.features(*inputs)
    source_logits = model.source_head(early).masked_fill(~own, -torch.inf)
    destination_logits = model.destination_head(destination_input)
    source_loss = legal_mass_loss(source_logits, legal_sources)
    dest_loss = legal_mass_loss(destination_logits, legal_targets)
    loss = auxiliary_weight * (source_loss + dest_loss)
    count = len(early)
    main_stats = ()
    if model.train_backbone:
        main_destinations = model.backbone.destination_logits(destination_input, board,
                                                              start=AUX_DESTINATION_BLOCK - SOURCE_BLOCKS)
        main_source_loss = legal_mass_loss(main_sources, legal_sources)
        main_dest_loss = legal_mass_loss(main_destinations, legal_targets)
        loss = loss + main_source_loss + main_dest_loss
        main_stats = (main_source_loss.detach() * count, main_dest_loss.detach() * count,
                      illegal_top_count(main_sources, legal_sources), illegal_top_count(main_destinations, legal_targets))
    zero = loss.new_zeros(())
    stats = (loss.detach() * count, source_loss.detach() * count, dest_loss.detach() * count, zero,
             illegal_top_count(source_logits, legal_sources), illegal_top_count(destination_logits, legal_targets), zero)
    return loss, torch.stack((*stats, *main_stats))


def loss_and_metrics(model, inputs, recorded_source, recorded_target, *, imitation_weight=1.0):
    tokens, turn, moves = inputs
    hidden, board, sources = model(tokens, turn)
    legal_sources = moves != 0
    legal_source_logits = sources.masked_fill(~legal_sources, -torch.inf)
    source_loss = legal_mass_loss(sources, legal_sources)
    conditioned_source, source_choice = sample_legal_source(legal_source_logits)
    destinations = model.destination(hidden, board, source_choice)
    legal_targets = model.targets(moves, conditioned_source)
    dest_loss = legal_mass_loss(destinations, legal_targets)

    recorded_count = recorded_source.numel()
    raw_sources = sources.argmax(1)
    recorded_correct = torch.zeros((), device=sources.device, dtype=torch.int64)
    imitation = torch.zeros((), device=sources.device)
    if recorded_count:
        recorded_choice = F.one_hot(recorded_source, num_classes=64).to(hidden.dtype)
        with torch.set_grad_enabled(torch.is_grad_enabled() and imitation_weight > 0):
            personal_destinations = model.destination(hidden[-recorded_count:], board[-recorded_count:], recorded_choice)
            if imitation_weight > 0:
                imitation = (F.cross_entropy(sources[-recorded_count:], recorded_source, reduction="sum") +
                             F.cross_entropy(personal_destinations, recorded_target, reduction="sum"))
                imitation = imitation * (imitation_weight / len(tokens))
        recorded_correct = ((raw_sources[-recorded_count:] == recorded_source) &
                            (personal_destinations.argmax(1) == recorded_target)).sum()

    illegal_sources = (~legal_sources.gather(1, raw_sources[:, None])).sum()
    illegal_destinations = (~legal_targets.gather(1, destinations.argmax(1, keepdim=True))).sum()
    loss = source_loss + dest_loss + imitation
    stats = torch.stack((loss.detach() * len(tokens), source_loss.detach() * len(tokens),
                         dest_loss.detach() * len(tokens), imitation.detach() * len(tokens),
                         illegal_sources, illegal_destinations, recorded_correct))
    return loss, stats


def read_positions(path):
    if path.suffix == ".parquet":
        with pq.ParquetFile(path, pre_buffer=True) as parquet:
            return parquet.read(columns=["fen"], use_threads=False).column(0).combine_chunks()
    with pa.CompressedInputStream(str(path), "zstd") as stream:
        return pa.array(stream.read().splitlines(), type=pa.string())


class GeneratedPositions:
    def __init__(self, paths):
        self.shards = []
        for path in paths:
            fens = read_positions(path)
            both_kings = pc.and_(pc.match_substring_regex(fens, r"^[^ ]*K"),
                                 pc.match_substring_regex(fens, r"^[^ ]*k"))
            playable = fens.filter(both_kings)
            if not len(playable):
                raise ValueError(f"No playable positions in {path}.")
            self.shards.append(playable)

    def sample(self, count, rng, codec):
        base, remainder = divmod(count, len(self.shards))
        counts = np.full(len(self.shards), base)
        counts[rng.permutation(len(self.shards))[:remainder]] += 1
        samples = [shard.take(pa.array(rng.integers(len(shard), size=int(size))))
                   for shard, size in zip(self.shards, counts, strict=True) if size]
        prepared = codec.fens(pa.concat_arrays(samples))
        if len(prepared[0]) != count:
            raise ValueError("A sampled generated position has no legal source.")
        return prepared


def ema_probe_inputs(paths, downloaded, codec, generated, personal, seed, device):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x454D41]))
    sample_count = EMA_PROBE_POSITIONS
    personal_count = round(sample_count * IMITATION_FRACTION)
    generated_count = round(sample_count * GENERATED_FRACTION) if generated else 0
    downloaded_count = sample_count - personal_count - generated_count
    order = shuffled_order(len(paths), seed, 0)
    shards = order[order < downloaded][:4]
    sample_per_shard, extra = divmod(downloaded_count, len(shards))
    groups = []
    for index, shard in enumerate(shards):
        fens = read_positions(paths[shard])
        size = min(sample_per_shard + (index < extra), len(fens))
        rows = rng.choice(len(fens), size=size, replace=False)
        groups.append(codec.fens(fens.take(pa.array(rows))))
    if generated:
        groups.append(generated.sample(generated_count, rng, codec))
    own, _, _ = codec.personal(personal, rng.integers(len(personal["turn"]), size=personal_count))
    groups.append(own)
    return tuple(torch.from_numpy(np.concatenate(field)).to(device) for field in zip(*groups, strict=True))


@torch.inference_mode()
def compare_ema_weights(model, ema_model, inputs, batch_size, seed, auxiliary_weight, *, comparison_name="ema"):
    count = len(inputs[0])
    device = inputs[0].device
    empty = torch.empty(0, dtype=torch.long, device=device)
    results = {"positions": count}
    for name, network in (("live", model), (comparison_name, ema_model)):
        generator = torch.Generator(device=device).manual_seed(seed)
        totals = torch.zeros(11, dtype=torch.float64, device=device)
        for start in range(0, count, batch_size):
            batch = tuple(field[start:start + batch_size] for field in inputs)
            _, stats = one_hot_loss_and_metrics(network, batch, empty, empty, imitation_weight=0,
                                               auxiliary_weight=auxiliary_weight, generator=generator)
            totals.add_(stats[:11])
        loss, *_, bad_source, bad_destination = totals.tolist()
        results[name] = {"loss": loss / count, "illegal_source": bad_source / count,
                         "illegal_destination": bad_destination / count}
    return results


def rolling_ema_comparison(checks):
    count = sum(check["positions"] for check in checks)
    result = {"positions": count, "latest": checks[-1]}
    for name in ("live", "ema"):
        result[name] = {key: sum(check[name][key] * check["positions"] for check in checks) / count
                        for key in ("loss", "illegal_source", "illegal_destination")}
    return result


def batches(path, codec, batch_size, offset, seed):
    fens = read_positions(path)
    order = np.random.default_rng(seed).permutation(len(fens))
    for first in range(offset, len(order), batch_size):
        indices = order[first:first + batch_size]
        yield codec.fens(fens.take(pa.array(indices))), first + len(indices)


def data_paths(data, variants):
    source = json.loads((data / "download-manifest.json").read_text())
    paths = [data / item["name"] for item in source["shards"]]
    if variants:
        extra = json.loads((variants / "manifest.json").read_text())
        paths.extend(variants / "variants" / item["fens"] for item in extra["variants"])
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError("Missing one or more position shards.")
    return paths


def shuffled_order(size, seed, epoch):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(size)


def resume_mixed_cursor(cursor, size, downloaded_shards, seed):
    if "generated" in cursor:
        return cursor
    cursor = {**cursor, "generated": 0}
    order = shuffled_order(size, seed, cursor["epoch"])
    current = cursor["shard"]
    if current < size and order[current] >= downloaded_shards:
        cursor["row"] = 0
    cursor["shard"] = int(np.count_nonzero(order[:current] < downloaded_shards))
    if cursor["shard"] == downloaded_shards:
        cursor.update(epoch=cursor["epoch"] + 1, shard=0, row=0)
    return cursor


def weight_average_holdout_shards(paths, downloaded, cursor, seed):
    order = shuffled_order(len(paths), seed, 0)
    unused = order[order < downloaded][cursor["shard"] + 1:]
    if cursor["epoch"] != 0 or not len(unused):
        raise ValueError("A new holdout requires unused shards from the first pass.")
    return [str(paths[index].resolve()) for index in unused[-WEIGHT_AVERAGE_HOLDOUT_SHARDS:]]


def weight_average_holdout_inputs(cache, shards, positions, codec, seed):
    if cache.is_file():
        saved = torch.load(cache, weights_only=True, map_location="cpu")
        if saved["shards"] != shards or len(saved["inputs"][0]) != positions:
            raise ValueError("The saved holdout does not match the configured sample.")
        if saved.get("rules") == WEIGHT_AVERAGE_HOLDOUT_RULES:
            return saved["inputs"]
        del saved

    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x484F4C44]))
    per_shard, extra = divmod(positions, len(shards))
    batches = []
    for index, shard in enumerate(shards):
        remaining = per_shard + (index < extra)
        if not remaining:
            continue
        fens = read_positions(Path(shard))
        rows = rng.permutation(len(fens))
        offset = 0
        while remaining and offset < len(rows):
            size = min(remaining, 16384)
            batch = codec.fens(fens.take(pa.array(rows[offset:offset + size])))
            batches.append(batch)
            remaining -= len(batch[0])
            offset += size
        if remaining:
            raise ValueError(f"Not enough playable positions in holdout shard {shard}.")
    inputs = tuple(torch.from_numpy(np.concatenate(fields)) for fields in zip(*batches, strict=True))
    atomic_checkpoint(cache, {"shards": shards, "inputs": inputs, "rules": WEIGHT_AVERAGE_HOLDOUT_RULES})
    return inputs


def restore_policy(model, optimizer, saved):
    architecture = saved["setup"]["architecture"]
    if architecture == ARCHITECTURE:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        return
    if architecture != LEGACY_ARCHITECTURE:
        raise ValueError(f"Incompatible policy checkpoint: {architecture}.")

    # The destination blocks are appended in parameter order and start as identities.
    prior = saved["model"]
    names = [name for name, _ in model.named_parameters()]
    existing = [name for name in names if not name.startswith("destination_blocks.")]
    if list(prior) != existing or names[:len(existing)] != existing:
        raise ValueError("The ten-block checkpoint's parameters do not match the upgraded policy.")
    model.load_state_dict({**model.state_dict(), **prior})
    old_optimizer = saved["optimizer"]
    group, = old_optimizer["param_groups"]
    target, = optimizer.state_dict()["param_groups"]
    if group["params"] != target["params"][:len(existing)]:
        raise ValueError("The ten-block checkpoint's optimizer parameters do not match.")
    optimizer.load_state_dict({"state": old_optimizer["state"],
                               "param_groups": [{**group, "params": target["params"]}]})


def restore_auxiliary_optimizer(optimizer, saved, backbone_checkpoint):
    state = saved["optimizer"]
    targets = optimizer.state_dict()["param_groups"]
    if len(state["param_groups"]) == len(targets):
        optimizer.load_state_dict(state)
        return

    if len(state["param_groups"]) != 1 or len(targets) != 2:
        raise ValueError("Auxiliary checkpoint optimizer groups do not match this run.")
    backbone = torch.load(backbone_checkpoint, weights_only=True, map_location="cpu")
    if backbone["setup"]["architecture"] != ARCHITECTURE or any(
            not torch.equal(value, saved["model"][f"backbone.{name}"])
            for name, value in backbone["model"].items()):
        raise ValueError("The saved auxiliary backbone differs from its original checkpoint.")

    restored_state, restored_groups = {}, []
    for previous, target in zip((state, backbone["optimizer"]), targets, strict=True):
        group, = previous["param_groups"]
        for old_id, new_id in zip(group["params"], target["params"], strict=True):
            if old_id in previous["state"]:
                restored_state[new_id] = previous["state"][old_id]
        restored_groups.append({**group, "params": target["params"]})
    optimizer.load_state_dict({"state": restored_state, "param_groups": restored_groups})


def restore_extension(model, optimizer, saved):
    prior = saved["model"]
    state = model.state_dict()
    existing = {name for name in state if not name.startswith("extension.")}
    if set(prior) != existing:
        raise ValueError("The previous policy does not match the extension backbone and heads.")
    model.load_state_dict({**state, **prior})
    previous = saved["optimizer"]
    targets = optimizer.state_dict()["param_groups"]
    if len(previous["param_groups"]) != 2 or len(targets) != 3:
        raise ValueError("The extension requires the existing two-group joint optimizer.")
    state = {}
    for index, (group, target) in enumerate(zip(previous["param_groups"], targets[:2], strict=True)):
        expected = len(target["params"]) - (len(list(model.extension.source_auxiliary.parameters()))
                                           + len(list(model.extension.destination_auxiliary.parameters()))) if index == 0 else len(target["params"])
        if len(group["params"]) != expected:
            raise ValueError("The previous policy optimizer parameters do not match the extension.")
        for old_id, new_id in zip(group["params"], target["params"][:expected], strict=True):
            if old_id in previous["state"]:
                state[new_id] = previous["state"][old_id]
        targets[index] = {**group, "params": target["params"]}
    optimizer.load_state_dict({"state": state, "param_groups": targets})


def restore_replacement_optimizer(optimizer, saved, *, added_gains=0):
    previous = saved["optimizer"]
    targets = optimizer.state_dict()["param_groups"]
    groups = previous["param_groups"]
    if not added_gains and len(groups) == len(targets):
        optimizer.load_state_dict(previous)
        return
    if len(groups) not in (1, len(targets)):
        raise ValueError("The saved optimizer groups do not match the auxiliary replacement.")
    state = {}
    for index, group in enumerate(groups):
        params = targets[index]["params"]
        existing = params[:-added_gains] if added_gains and index == 0 else params
        for old_id, new_id in zip(group["params"], existing, strict=True):
            if old_id in previous["state"]:
                state[new_id] = previous["state"][old_id]
        targets[index] = {**group, "params": params}
    optimizer.load_state_dict({"state": state, "param_groups": targets})


def train(args):
    deep_one_hot = args.deep_one_hot_policy
    one_hot = args.one_hot_policy or deep_one_hot
    if deep_one_hot and (args.source_side or args.source_ensemble or args.destination_ensemble):
        raise ValueError("The 32-block policy already has a private source branch.")
    if ((args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0)) or args.batch_size < 2 or
            args.epochs <= 0 or (args.steps is not None and args.steps <= 0)):
        raise ValueError("Use positive learning rate, batch size, epochs and step limit.")
    if args.continue_one_hot_from is not None and (not one_hot or args.resume):
        raise ValueError("Continuing the 16-block policy requires a new 16-block output directory.")
    if (args.one_hot_positions is not None or args.one_hot_terminal_lr is not None) and not one_hot:
        raise ValueError("The 16-block phase options require --one-hot-policy.")
    if args.ema_decay is not None and (not one_hot or not 0 < args.ema_decay < 1):
        raise ValueError("EMA requires the 16-block policy and a decay strictly between zero and one.")
    if any(interval is not None and (not one_hot or interval <= 0)
           for interval in (args.weight_average_every, args.weight_average_test_every, args.weight_average_holdout)):
        raise ValueError("Weight averaging requires a one-hot policy and positive intervals and sample sizes.")
    if args.weight_average_pull is not None and not 0 <= args.weight_average_pull <= 1:
        raise ValueError("The weight-average pull must be between zero and one.")
    if args.destination_ensemble and (not one_hot or not (args.resume or args.continue_one_hot_from)):
        raise ValueError("The eight destination branches require a trained 16-block checkpoint.")
    if args.source_ensemble and (not one_hot or not (args.resume or args.continue_one_hot_from)):
        raise ValueError("The eight source branches require a trained 16-block checkpoint.")
    if args.source_side and (not one_hot or not (args.resume or args.continue_one_hot_from)):
        raise ValueError("The source side branch requires a trained 16-block checkpoint.")
    if args.imitation_weight is not None and (not np.isfinite(args.imitation_weight) or args.imitation_weight < 0):
        raise ValueError("Imitation weight must be finite and nonnegative.")
    if args.backbone_lr is not None and (not args.auxiliary_checkpoint or not np.isfinite(args.backbone_lr) or args.backbone_lr <= 0):
        raise ValueError("A positive backbone learning rate requires an auxiliary run.")
    if args.auxiliary_weight is not None and (not (args.auxiliary_checkpoint or one_hot) or
            not np.isfinite(args.auxiliary_weight) or args.auxiliary_weight < 0):
        raise ValueError("A finite, nonnegative auxiliary weight requires an auxiliary run.")
    if args.extension_checkpoint is not None and not args.auxiliary_checkpoint:
        raise ValueError("The extension requires an existing auxiliary policy.")
    if args.extension_lr is not None and (not args.extension_checkpoint or
            not np.isfinite(args.extension_lr) or args.extension_lr <= 0):
        raise ValueError("A positive extension learning rate requires an extended policy.")
    if args.previous_policy_weight is not None and (not args.extension_checkpoint or
            not np.isfinite(args.previous_policy_weight) or args.previous_policy_weight < 0):
        raise ValueError("A finite, nonnegative previous policy weight requires an extended policy.")
    replacement = args.replace_extension_aux is not None
    continuation = args.continue_auxiliary_from is not None
    if one_hot and args.auxiliary_checkpoint:
        raise ValueError("The 16-block policy has its own auxiliary heads and trains from scratch.")
    if replacement and (not args.extension_checkpoint or args.imitation_weight not in (None, 0)):
        raise ValueError("Auxiliary replacement requires a 22-block policy and uses legality only.")
    if continuation and (not replacement or args.resume):
        raise ValueError("Continuing an auxiliary checkpoint requires a new replacement output directory.")
    if args.joint_replacement and (not replacement or not (continuation or args.resume)):
        raise ValueError("Joint replacement requires a trained replacement checkpoint.")
    if (args.replacement_board_skip or args.replacement_source_skip) and not replacement:
        raise ValueError("Destination board and source skips require an auxiliary replacement run.")
    if args.replacement_positions is not None and (not replacement or args.replacement_positions <= 0):
        raise ValueError("A positive position budget requires an auxiliary replacement run.")
    if args.replacement_terminal_lr is not None and not replacement:
        raise ValueError("A terminal auxiliary learning rate requires a replacement run.")
    if args.replacement_lr_schedule is not None and not replacement:
        raise ValueError("An auxiliary learning rate schedule requires a replacement run.")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    paths = data_paths(args.data, args.variants)
    generated_paths = [path for path in paths if path.suffix == ".zst"]
    downloaded = len(paths) - len(generated_paths)
    if not downloaded:
        raise ValueError("The downloaded training shards are required.")
    generated_fraction = GENERATED_FRACTION if generated_paths else 0.0
    source_fraction = 1 - IMITATION_FRACTION - generated_fraction
    personal_slots = round(args.batch_size * IMITATION_FRACTION)
    generated_slots = max(1, round(args.batch_size * generated_fraction)) if generated_paths else 0
    main_batch = args.batch_size - personal_slots - generated_slots
    with np.load(args.personal, allow_pickle=False) as source:
        personal = {key: source[key] for key in ("pieces", "turn", "castling", "ep_file", "from_square", "to_square")}
    if not len(personal["turn"]):
        raise ValueError("The personal training file is empty.")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "last.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Use --resume with an existing checkpoint or choose a fresh output directory.")

    input_checkpoint = checkpoint if args.resume else (args.continue_one_hot_from or args.continue_auxiliary_from
                                                      or args.replace_extension_aux or args.extension_checkpoint)
    saved = torch.load(input_checkpoint, weights_only=True, map_location="cpu") if input_checkpoint else None
    starts_from_average = bool(one_hot and args.continue_one_hot_from and
                               "holdout" in saved and "optimizer" not in saved)
    average_every = args.weight_average_every
    average_test_every = args.weight_average_test_every
    holdout_positions = args.weight_average_holdout
    average_pull = args.weight_average_pull
    saved_average = one_hot and args.resume and "weight_average" in saved
    if saved_average:
        average_every = average_every or saved["setup"]["weight_average_every"]
        average_test_every = average_test_every or saved["setup"]["weight_average_test_every"]
        saved_holdout_positions = saved["setup"].get("weight_average_holdout_positions")
        if holdout_positions is not None and holdout_positions != saved_holdout_positions:
            raise ValueError("Start a new averaging phase to change its held-out sample.")
        holdout_positions = saved_holdout_positions
        if average_pull is None:
            average_pull = saved["setup"].get("weight_average_pull", 0.0)
    if (average_test_every is not None or holdout_positions is not None or average_pull) and average_every is None:
        raise ValueError("Set --weight-average-every to enable weight-averaging tests.")
    if average_every is not None:
        if args.ema_decay is not None:
            raise ValueError("Use either EMA or cumulative weight averaging.")
        if args.lr is None and not saved_average:
            raise ValueError("Set --lr to the fixed learning rate for this weight-averaging phase.")
        average_test_every = average_test_every or WEIGHT_AVERAGE_TEST_EVERY
    saved_ensemble = one_hot and saved is not None and saved["setup"].get("destination_ensemble", False)
    destination_ensemble = args.destination_ensemble or saved_ensemble
    saved_source_ensemble = one_hot and saved is not None and saved["setup"].get("source_ensemble", False)
    source_ensemble = args.source_ensemble or saved_source_ensemble
    saved_source_side = one_hot and saved is not None and bool(saved["setup"].get("source_side_blocks"))
    source_side = args.source_side or saved_source_side
    source_imitation_positions = 0
    if source_side and destination_ensemble:
        raise ValueError("The six-block source side branch uses a single source and destination policy.")
    if source_ensemble and not destination_ensemble:
        raise ValueError("Source branches require matching destination branches.")
    if destination_ensemble and args.ema_decay is not None:
        raise ValueError("The destination ensemble uses its own hybrid branch.")
    lr = args.lr
    if lr is None:
        lr = saved["setup"]["lr"] if one_hot and args.resume else 0.001
        if args.continue_one_hot_from and not source_side:
            lr = saved["setup"]["lr"] if starts_from_average else saved["optimizer"]["param_groups"][0]["lr"]
    extended = args.extension_checkpoint is not None
    backbone_lr = args.backbone_lr if args.backbone_lr is not None else (saved["setup"].get("backbone_lr", 0.0) if saved else 0.0)
    joint_replacement = replacement and (args.joint_replacement or (args.resume and saved["setup"].get("joint_replacement", False)))
    saved_board_skip = replacement and saved["setup"].get("replacement_board_skip", False)
    saved_source_skip = replacement and saved["setup"].get("replacement_source_skip", False)
    source_skip = replacement and (args.replacement_source_skip or saved_source_skip)
    board_skip = replacement and (args.replacement_board_skip or saved_board_skip or source_skip)
    if joint_replacement and backbone_lr <= 0:
        raise ValueError("Joint replacement requires a positive backbone learning rate.")
    if replacement and not joint_replacement:
        backbone_lr = 0.0
    auxiliary_weight = args.auxiliary_weight if args.auxiliary_weight is not None else (saved["setup"].get("auxiliary_weight", 1.0) if saved else 1.0)
    joint = backbone_lr > 0
    if extended and not (joint or replacement):
        raise ValueError("The extension requires a nonzero learning rate for the backbone after warm-up.")
    extension_lr = args.extension_lr if args.extension_lr is not None else (saved["setup"].get("extension_lr", 0.001) if saved else 0.001)
    previous_policy_weight = args.previous_policy_weight
    if previous_policy_weight is None:
        previous_policy_weight = saved["setup"].get("previous_policy_weight", PREVIOUS_POLICY_WEIGHT) if saved else PREVIOUS_POLICY_WEIGHT
    if joint_replacement:
        previous_policy_weight = 0.0
        extension_lr = backbone_lr
    auxiliary = args.auxiliary_checkpoint is not None
    if one_hot:
        if args.auxiliary_weight is None and (saved is None or "auxiliary_taper_start" not in saved["setup"]):
            auxiliary_weight = ONE_HOT_AUX_WEIGHT
        model = OneHotPolicy(deep=deep_one_hot).to(device)
        if source_side:
            model.add_source_side()
        objective = one_hot_loss_and_metrics
        groups = [{"params": list(model.parameters())}]
        if destination_ensemble:
            model.add_destination_branches()
            current = tuple(model.destination_blocks[-1].parameters()) + tuple(model.destination_head.parameters())
            branch_parameters = [current, *(tuple(branch.parameters()) for branch in model.destination_branches)]
            head_parameters = [p for branch in branch_parameters for p in branch]
            if source_ensemble:
                model.add_source_branches()
                primary_source = tuple(model.source_blocks[-1].parameters()) + tuple(model.source_head.parameters())
                source_parameters = [primary_source, *(tuple(branch.parameters()) for branch in model.source_branches)]
                branch_parameters = [destination + source for destination, source in
                                     zip(branch_parameters, source_parameters, strict=True)]
            groups.extend({"params": params} for params in branch_parameters[1:])
    elif auxiliary:
        backbone = PermissivePolicy().to(device)
        if not extended and args.imitation_weight not in (None, 0):
            raise ValueError("Auxiliary heads train on legality only.")
        if saved is None:
            base = torch.load(args.auxiliary_checkpoint, weights_only=True, map_location="cpu")
            if base["setup"]["architecture"] != ARCHITECTURE:
                raise ValueError("Auxiliary heads require a 14-block backbone checkpoint.")
            backbone.load_state_dict(base["model"])
        if extended:
            model = ExtendedPolicy(backbone).to(device)
            if replacement:
                if joint_replacement:
                    model.set_backbone_trainable(True)
                    for head in (model.source_head, model.destination_head, backbone.source_head,
                                 backbone.destination_hidden, backbone.destination_head):
                        head.requires_grad_(False)
                else:
                    model.requires_grad_(False).eval()
                head = replacement_head(board_skip=board_skip, source_skip=source_skip).to(device)
                model.extension.destination_auxiliary = head
                objective = partial(replacement_loss_and_metrics, train_source=joint_replacement)
                gains = (head.board_gains, head.source_gains)
                destination = [p for p in head.parameters() if all(p is not gain for gain in gains)]
                destination.extend(gain for gain in gains if gain is not None)
                groups = [{"params": destination}]
                if joint_replacement:
                    destination_ids = {id(parameter) for parameter in destination}
                    groups.append({"params": [p for p in model.parameters() if p.requires_grad and id(p) not in destination_ids],
                                   "lr": backbone_lr})
            else:
                objective = partial(extended_loss_and_metrics, auxiliary_weight=auxiliary_weight,
                                    previous_policy_weight=previous_policy_weight)
                groups = model.optimizer_groups(args.lr, backbone_lr, extension_lr)
        else:
            model = AuxiliaryPolicy(backbone, train_backbone=joint).to(device)
            objective = partial(auxiliary_loss_and_metrics, auxiliary_weight=auxiliary_weight)
            groups = [{"params": list(model.source_head.parameters()) + list(model.destination_head.parameters())}]
            if joint:
                groups.append({"params": list(backbone.parameters()), "lr": backbone_lr})
    else:
        model = PermissivePolicy().to(device)
        objective = loss_and_metrics
        groups = [{"params": list(model.parameters())}]
    trainable = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.Adam(groups, lr=lr, foreach=True)
    cursor = {"epoch": 0, "shard": 0, "row": 0, "step": 0, "positions": 0, "personal": 0, "generated": 0}
    architecture = (DEEP_ONE_HOT_ARCHITECTURE if deep_one_hot else ONE_HOT_ARCHITECTURE if one_hot else EXTENDED_ARCHITECTURE if extended else
                    AUX_ARCHITECTURE if auxiliary else ARCHITECTURE)
    config = {"architecture": architecture, "training_stage": architecture, "device": str(device),
              "lr": lr, "batch_size": args.batch_size, "imitation_fraction": IMITATION_FRACTION,
              "imitation_weight": 1.0 if args.imitation_weight is None else args.imitation_weight,
              "generated_fraction": generated_fraction,
              "source_blocks": SOURCE_BLOCKS, "destination_blocks": DESTINATION_BLOCKS,
              "residual_blocks": SOURCE_BLOCKS + DESTINATION_BLOCKS, "source_temperature": SOURCE_TEMPERATURE,
              "parameters": sum(p.numel() for p in model.parameters()),
              "checkpoint_seconds": CHECKPOINT_SECONDS, "friendly_captures": False,
              "sources": [str(path.resolve()) for path in paths], "personal": str(args.personal.resolve()),
              "seed": args.seed}
    if auxiliary:
        config.update(auxiliary_source_block=AUX_SOURCE_BLOCK,
                      auxiliary_destination_block=AUX_DESTINATION_BLOCK,
                      backbone_lr=backbone_lr, auxiliary_weight=auxiliary_weight,
                      backbone_checkpoint=str(args.auxiliary_checkpoint.resolve()),
                      trainable_parameters=sum(p.numel() for p in trainable))
        if not extended:
            config["imitation_weight"] = 0.0
    if extended:
        extension_start = saved["setup"].get("extension_start", saved["cursor"]["positions"])
        warmup_end = extension_start + EXT_WARMUP_POSITIONS
        config.update(extension_checkpoint=str(args.extension_checkpoint.resolve()), extension_lr=extension_lr,
                      extension_start=extension_start, warmup_positions=EXT_WARMUP_POSITIONS,
                      previous_policy_weight=previous_policy_weight, residual_blocks=EXT_DESTINATION_BLOCK,
                      extension_source_block=EXT_SOURCE_BLOCK, extension_destination_block=EXT_DESTINATION_BLOCK,
                      auxiliary_source_block=EXT_AUX_SOURCE_BLOCK, auxiliary_destination_block=EXT_AUX_DESTINATION_BLOCK)
    if one_hot:
        schedule_start = saved["cursor"]["positions"] if args.continue_one_hot_from else 0
        position_budget = args.one_hot_positions
        terminal_lr = args.one_hot_terminal_lr
        if args.resume:
            schedule_start = saved["setup"].get("schedule_start", 0)
            if position_budget is None:
                position_budget = saved["setup"]["position_budget"]
            if terminal_lr is None:
                terminal_lr = saved["setup"]["terminal_lr"]
        if position_budget is None:
            position_budget = SOURCE_SIDE_POSITIONS if source_side else ONE_HOT_POSITIONS
        if terminal_lr is None:
            terminal_lr = ONE_HOT_TERMINAL_LR
        if average_every is not None:
            if args.one_hot_terminal_lr is not None and args.one_hot_terminal_lr != lr:
                raise ValueError("A weight-averaging phase uses the same learning rate throughout.")
            terminal_lr = lr
        if position_budget <= 0 or not 0 < terminal_lr <= lr:
            raise ValueError("The 16-block phase requires a positive budget and 0 < terminal LR <= initial LR.")
        auxiliary_lr_at = log_auxiliary_lr
        if source_side:
            source_imitation_positions = SOURCE_SIDE_IMITATION_POSITIONS
            if args.resume and saved_source_side:
                source_imitation_positions = saved["setup"].get("source_side_imitation_positions", 0)
            warmup_positions = source_imitation_positions + SOURCE_SIDE_DECAY_POSITIONS
            if (position_budget <= warmup_positions or
                    (average_every is None and not terminal_lr <= SOURCE_SIDE_TRANSITION_LR <= lr)):
                raise ValueError("The source-side schedule requires room for warm-up and whole-network training.")
            source_side_warmup_end = schedule_start + warmup_positions
            source_side_imitation_end = schedule_start + source_imitation_positions
            auxiliary_lr_at = partial(source_side_lr, imitation_positions=source_imitation_positions,
                                      warmup_positions=warmup_positions)
            config.update(source_side_blocks=SOURCE_SIDE_BLOCKS, source_side_warmup_positions=warmup_positions,
                          source_side_imitation_positions=source_imitation_positions,
                          source_side_transition_lr=SOURCE_SIDE_TRANSITION_LR,
                          source_side_initialization=(saved["setup"].get("source_side_initialization", "identity")
                                                      if saved_source_side else "random"))
        config.update(source_blocks=model.stage_blocks, destination_blocks=model.stage_blocks,
                      residual_blocks=2 * model.stage_blocks, auxiliary_weight=auxiliary_weight,
                      auxiliary_taper_start=ONE_HOT_AUX_TAPER_START, auxiliary_taper_end=ONE_HOT_AUX_TAPER_END,
                      auxiliary_terminal_weight=ONE_HOT_AUX_TERMINAL_WEIGHT,
                      auxiliary_source_block=model.aux_source_block, auxiliary_destination_block=model.aux_destination_block,
                      auxiliary_widths=list(ONE_HOT_AUX_WIDTHS), position_budget=position_budget, schedule_start=schedule_start,
                      terminal_lr=terminal_lr, imitation_positions=ONE_HOT_IMITATION_POSITIONS)
        if deep_one_hot:
            config.update(private_source_blocks=len(model.source_side), auxiliary_logit_inputs=model.auxiliary_logit_inputs,
                          uniform_source_initial=UNIFORM_SOURCE_INITIAL_PROBABILITY,
                          uniform_source_taper_start=UNIFORM_SOURCE_TAPER_START,
                          uniform_source_taper_end=UNIFORM_SOURCE_TAPER_END)
        if args.continue_one_hot_from:
            config["continued_from"] = str(args.continue_one_hot_from.resolve())
        elif args.resume and "continued_from" in saved["setup"]:
            config["continued_from"] = saved["setup"]["continued_from"]
        if destination_ensemble:
            config.update(destination_ensemble=True, destination_branch_split=2 * ONE_HOT_STAGE_BLOCKS - 1,
                          destination_branch_lr_factors=DESTINATION_LR_FACTORS, destination_mean_pull=DESTINATION_MEAN_PULL)
        if source_ensemble:
            config.update(source_ensemble=True, source_branch_split=ONE_HOT_STAGE_BLOCKS - 1)
    elif replacement:
        schedule_start = saved["cursor"]["positions"]
        if args.resume:
            schedule_start = saved["setup"].get("replacement_start", schedule_start)
        position_budget = args.replacement_positions or saved["setup"].get("replacement_positions", REPLACEMENT_POSITIONS)
        terminal_lr = args.replacement_terminal_lr
        if terminal_lr is None:
            terminal_lr = saved["setup"].get("replacement_terminal_lr", 0.0)
        if not math.isfinite(terminal_lr) or not 0 <= terminal_lr <= lr:
            raise ValueError("Terminal auxiliary learning rate must lie between zero and the initial rate.")
        schedule = args.replacement_lr_schedule
        if schedule is None:
            schedule = saved["setup"].get("replacement_lr_schedule", "cosine") if args.resume else "cosine"
        if schedule == "log" and terminal_lr == 0:
            raise ValueError("Logarithmic decay requires a positive terminal learning rate.")
        auxiliary_lr_at = {"cosine": cosine_auxiliary_lr, "linear": linear_auxiliary_lr, "log": log_auxiliary_lr}[schedule]
        config.update(imitation_weight=0.0, auxiliary_weight=1.0,
                      replacement_checkpoint=str(args.replace_extension_aux.resolve()),
                      replacement_start=schedule_start, replacement_positions=position_budget,
                      replacement_terminal_lr=terminal_lr, replacement_lr_schedule=schedule,
                      replacement_widths=list(REPLACEMENT_WIDTHS),
                      joint_replacement=joint_replacement, replacement_board_skip=board_skip,
                      replacement_source_skip=source_skip)
        if board_skip:
            config["replacement_board_skip_start"] = saved["setup"].get(
                "replacement_board_skip_start", saved["cursor"]["positions"])
        if continuation:
            config["continued_from"] = str(args.continue_auxiliary_from.resolve())
        elif args.resume and "continued_from" in saved["setup"]:
            config["continued_from"] = saved["setup"]["continued_from"]
    scheduled = one_hot or replacement
    if scheduled:
        position_end = schedule_start + position_budget
    if saved is not None:
        if args.imitation_weight is None:
            config["imitation_weight"] = (SOURCE_SIDE_IMITATION_WEIGHT if source_imitation_positions and
                                          args.continue_one_hot_from else saved["setup"].get("imitation_weight", 1.0))
        for key in ("sources", "personal", "seed", "batch_size", "friendly_captures"):
            if saved["setup"][key] != config[key]:
                raise ValueError(f"Checkpoint {key} does not match the current run.")
        if one_hot:
            if saved["setup"]["architecture"] != architecture:
                raise ValueError("The checkpoint does not match the selected one-hot policy.")
            if starts_from_average:
                model.load_state_dict(saved["model"])
            elif source_side and not saved_source_side:
                restore_source_side(model, optimizer, saved)
            elif (destination_ensemble and not saved_ensemble) or (source_ensemble and not saved_source_ensemble):
                restore_destination_ensemble(model, optimizer, saved)
            else:
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
        elif replacement:
            if saved["setup"]["architecture"] != EXTENDED_ARCHITECTURE:
                raise ValueError("The replacement heads require a 22-block checkpoint.")
            if args.resume or continuation:
                if saved["setup"].get("replacement_checkpoint") != config["replacement_checkpoint"]:
                    raise ValueError("Checkpoint does not belong to this replacement run.")
                new_gains = {}
                if board_skip and not saved_board_skip:
                    new_gains[REPLACED_HEAD + "board_gains"] = head.board_gains.detach()
                if source_skip and not saved_source_skip:
                    new_gains[REPLACED_HEAD + "source_gains"] = head.source_gains.detach()
                model.load_state_dict({**saved["model"], **new_gains})
                restore_replacement_optimizer(optimizer, saved, added_gains=len(new_gains))
            else:
                load_replacement_policy(model, saved)
        elif extended:
            if saved["setup"].get("backbone_checkpoint") != config["backbone_checkpoint"]:
                raise ValueError("Checkpoint backbone does not match the extended policy.")
            if not args.resume and saved["setup"]["architecture"] == AUX_ARCHITECTURE:
                restore_extension(model, optimizer, saved)
            elif args.resume and saved["setup"]["architecture"] == EXTENDED_ARCHITECTURE:
                if saved["setup"].get("extension_checkpoint") != config["extension_checkpoint"]:
                    raise ValueError("Checkpoint does not belong to this extension run.")
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
            else:
                raise ValueError("The checkpoint architecture does not match the extension run.")
        elif auxiliary:
            for key in ("architecture", "backbone_checkpoint"):
                if saved["setup"].get(key) != config[key]:
                    raise ValueError(f"Checkpoint {key} does not match the auxiliary run.")
            model.load_state_dict(saved["model"])
            restore_auxiliary_optimizer(optimizer, saved, args.auxiliary_checkpoint)
        else:
            restore_policy(model, optimizer, saved)
        optimizer.param_groups[0]["lr"] = lr
        if joint:
            optimizer.param_groups[1]["lr"] = backbone_lr
        cursor = resume_mixed_cursor(saved["cursor"], len(paths), downloaded, args.seed)
        if starts_from_average:
            torch.manual_seed(args.seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed)
        else:
            torch.set_rng_state(saved["rng"])
            if device.type == "cuda" and saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"], device)
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])
    def set_scheduled_lr():
        active_lr = lr if average_every is not None else auxiliary_lr_at(
            lr, cursor["positions"] - schedule_start, position_budget, terminal_lr)
        optimizer.param_groups[0]["lr"] = active_lr
        if destination_ensemble:
            for group, factor in zip(optimizer.param_groups[1:], DESTINATION_LR_FACTORS[1:], strict=True):
                group["lr"] = active_lr * factor

    if scheduled:
        set_scheduled_lr()
    elif extended:
        model.set_backbone_trainable(cursor["positions"] >= warmup_end)
        optimizer.param_groups[1]["lr"] = backbone_lr if model.train_backbone else 0.0
        optimizer.param_groups[2]["lr"] = extension_lr
    source_side_frozen = source_side and cursor["positions"] < source_side_warmup_end
    if source_side:
        model.set_source_side_warmup(source_side_frozen)
    ema_decay = args.ema_decay
    if ema_decay is None and one_hot and saved is not None and not destination_ensemble and average_every is None:
        ema_decay = saved["setup"].get("ema_decay")
    ema_model = None
    if ema_decay is not None:
        ema_model = deepcopy(model).requires_grad_(False).eval()
        ema_parameters = tuple(ema_model.parameters())
        ema_start = cursor["positions"]
        if saved is not None and "ema" in saved:
            ema_model.load_state_dict(saved["ema"])
            ema_start = saved["setup"].get("ema_start", ema_start)
        config.update(ema_decay=ema_decay, ema_start=ema_start, ema_probe_updates=EMA_PROBE_UPDATES,
                      ema_probe_sample=EMA_PROBE_SAMPLE, ema_probe_window=EMA_PROBE_WINDOW)
    weight_average = None
    initial_average_anchor = False
    reserved_shards = set()
    if average_every is not None:
        average_start_step = saved["setup"]["weight_average_start_step"] if saved_average else cursor["step"]
        weight_average = CumulativeWeightAverage(model)
        average_model = deepcopy(model).requires_grad_(False).eval()
        recent_positions = None if holdout_positions else RecentTrainingPositions(WEIGHT_AVERAGE_TEST_POSITIONS)
        if saved_average:
            weight_average.load_state_dict(saved["weight_average"])
        if average_pull:
            average_by_name = dict(average_model.named_parameters())
            names_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
            average_parameters = tuple(average_by_name[names_by_id[id(parameter)]] for parameter in trainable)
            initial_average_anchor = starts_from_average or bool(saved_average and "weight_average_anchor" in saved)
            if weight_average.groups:
                weight_average.copy_to(average_model)
            elif saved_average and "weight_average_anchor" in saved:
                average_model.load_state_dict(saved["weight_average_anchor"])
        config.update(weight_average_every=average_every, weight_average_test_every=average_test_every,
                      weight_average_test_positions=holdout_positions or WEIGHT_AVERAGE_TEST_POSITIONS,
                      weight_average_start_step=average_start_step, weight_average_group_size=weight_average.group_size,
                      weight_average_pull=average_pull or 0.0)
        if holdout_positions:
            reuse_holdout = saved_average or (starts_from_average and
                            saved["setup"].get("weight_average_holdout_positions") == holdout_positions)
            holdout_shards = (saved["setup"]["weight_average_holdout_shards"] if reuse_holdout else
                              weight_average_holdout_shards(paths, downloaded, cursor, args.seed))
            reserved_shards = set(holdout_shards)
            config.update(weight_average_holdout_positions=holdout_positions, weight_average_holdout_shards=holdout_shards)
    write_json(args.output / "config.json", config)
    monitor = Monitor(args.output)
    loading = {"status": "loading", "pid": os.getpid(), "positions_trained": cursor["positions"]}
    if source_side:
        loading["backbone_frozen"] = source_side_frozen
        loading["source_only_loss"] = bool(source_imitation_positions and source_side_frozen)
    monitor.update(loading)
    initial_positions = cursor["positions"]
    initial_step = cursor["step"]
    start = last_save = last_report = time.monotonic()
    ema_inputs = None
    ema_checks = saved.get("ema_checks", []) if ema_model is not None and saved is not None else []
    reports_main = one_hot or joint or replacement
    stats_count = 12 if extended else 11 if reports_main else 7
    if destination_ensemble:
        stats_count += 2 * len(DESTINATION_LR_FACTORS)
    if source_ensemble:
        stats_count += 2 * len(DESTINATION_LR_FACTORS)
    totals = torch.zeros(stats_count, dtype=torch.float64, device=device)
    positions = measured_personal = 0
    measured_source_only = False
    active = None

    def imitation_weight():
        weight = config["imitation_weight"]
        if source_imitation_positions:
            return linear_auxiliary_lr(weight, cursor["positions"] - schedule_start, source_imitation_positions)
        if one_hot:
            return weight * max(0.0, 1 - cursor["positions"] / ONE_HOT_IMITATION_POSITIONS)
        return weight

    def report(status="training", ema_metrics=None, average_metrics=None):
        nonlocal positions, measured_personal
        payload = {"status": status, "positions_trained": cursor["positions"], "global_step": cursor["step"],
                   "personal_positions": cursor["personal"], "generated_positions": cursor["generated"],
                   "epoch": cursor["epoch"] + 1,
                   "active_file": active.name if active else None,
                   "positions_per_second": (cursor["positions"] - initial_positions) / max(time.monotonic() - start, 1e-6)}
        if auxiliary:
            payload["auxiliary_weight"] = config["auxiliary_weight"]
        if extended:
            payload.update(backbone_frozen=not model.train_backbone,
                           extension_positions=cursor["positions"] - extension_start,
                           effective_backbone_lr=backbone_lr if model.train_backbone else 0.0,
                           imitation_weight=config["imitation_weight"], previous_policy_weight=previous_policy_weight)
        if replacement:
            payload.update(replacement_positions_trained=cursor["positions"] - schedule_start,
                           effective_auxiliary_lr=optimizer.param_groups[0]["lr"])
        if one_hot:
            payload.update(imitation_weight=imitation_weight(), effective_lr=optimizer.param_groups[0]["lr"],
                           auxiliary_weight=one_hot_auxiliary_weight(auxiliary_weight, cursor["positions"]))
        if deep_one_hot:
            payload["uniform_source_probability"] = uniform_source_probability_at(cursor["positions"])
        if source_side:
            payload["backbone_frozen"] = source_side_frozen
        if ema_metrics is not None:
            payload["ema_probe"] = ema_metrics
        if average_metrics is not None:
            payload["weight_average_probe"] = average_metrics
        if positions:
            loss, source, dest, imitation, bad_source, bad_dest, correct, *main = totals.tolist()
            payload.update(train_loss=loss / positions, source_loss=source / positions,
                           to_loss=dest / positions, imitation_loss=imitation / positions,
                           raw_from_illegal_rate=bad_source / positions,
                           raw_to_illegal_rate_given_valid_from=bad_dest / positions,
                           personal_move_accuracy=correct / measured_personal if measured_personal else None)
            if source_side:
                payload["source_only_loss"] = measured_source_only
                if measured_source_only:
                    payload["auxiliary_weight"] = 0.0
            if reports_main:
                main_source, main_dest, main_bad_source, main_bad_dest = main[:4]
                payload.update(main_source_loss=main_source / positions, main_to_loss=main_dest / positions,
                               main_raw_from_illegal_rate=main_bad_source / positions,
                               main_raw_to_illegal_rate=main_bad_dest / positions)
            if extended:
                payload["previous_policy_loss"] = main[4] / positions
            if destination_ensemble:
                width = len(DESTINATION_LR_FACTORS)
                stages = ("destination", "source") if source_ensemble else ("destination",)
                for index, stage in enumerate(stages):
                    first = 4 + 2 * index * width
                    payload[stage + "_branch_illegal_rates"] = [value / positions for value in main[first:first + width]]
                    payload[stage + "_branch_losses"] = [value / positions for value in main[first + width:first + 2 * width]]
            totals.zero_()
        monitor.update(payload, event=bool(positions))
        positions = measured_personal = 0

    def save():
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "cursor": cursor.copy(), "setup": config, "rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        if ema_model is not None:
            state["ema"] = ema_model.state_dict()
            state["ema_checks"] = ema_checks
        if weight_average is not None:
            state["weight_average"] = weight_average.state_dict()
            if initial_average_anchor and not weight_average.groups:
                state["weight_average_anchor"] = average_model.state_dict()
        atomic_checkpoint(checkpoint, state)
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})

    def step(piece_batch):
        nonlocal positions, measured_personal, measured_source_only, source_side_frozen
        if extended and not replacement and not model.train_backbone and cursor["positions"] >= warmup_end:
            model.set_backbone_trainable(True)
            optimizer.param_groups[1]["lr"] = backbone_lr
        count = len(piece_batch[0])
        own_count = personal_slots if count == main_batch else round(count * IMITATION_FRACTION / source_fraction)
        generated_count = (generated_slots if count == main_batch else
                           max(1, round(count * generated_fraction / source_fraction))) if generated else 0
        if scheduled:
            count, own_count, generated_count = cap_auxiliary_batch(count, own_count, generated_count,
                                                                   position_end - cursor["positions"])
            piece_batch = tuple(field[:count] for field in piece_batch)
        if source_side_frozen:
            boundary = (source_side_imitation_end if cursor["positions"] < source_side_imitation_end else
                        source_side_warmup_end)
            count, own_count, generated_count = cap_auxiliary_batch(count, own_count, generated_count,
                                                                   boundary - cursor["positions"])
            piece_batch = tuple(field[:count] for field in piece_batch)
        if one_hot and cursor["positions"] < ONE_HOT_IMITATION_POSITIONS:
            count, own_count, generated_count = cap_auxiliary_batch(count, own_count, generated_count,
                                                                   ONE_HOT_IMITATION_POSITIONS - cursor["positions"])
            piece_batch = tuple(field[:count] for field in piece_batch)
        if deep_one_hot and cursor["positions"] < UNIFORM_SOURCE_TAPER_END:
            count, own_count, generated_count = cap_auxiliary_batch(count, own_count, generated_count,
                                                                   UNIFORM_SOURCE_TAPER_END - cursor["positions"])
            piece_batch = tuple(field[:count] for field in piece_batch)
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, cursor["step"]]))
        own, source, target = codec.personal(personal, rng.integers(len(personal["turn"]), size=own_count))
        groups = [piece_batch]
        if generated_count:
            groups.append(generated.sample(generated_count, rng, codec))
        groups.append(own)
        merged = (np.concatenate(fields) for fields in zip(*groups, strict=True))
        arrays = [torch.from_numpy(value).to(device) for value in (*merged, source, target)]
        optimizer.zero_grad(set_to_none=True)
        weight = imitation_weight()
        weights = {"imitation_weight": weight}
        if one_hot:
            weights["auxiliary_weight"] = one_hot_auxiliary_weight(auxiliary_weight, cursor["positions"])
            measured_source_only = bool(source_imitation_positions and source_side_frozen)
            weights["source_only"] = measured_source_only
            weights["measure_recorded_moves"] = bool(holdout_positions)
        if deep_one_hot:
            weights["uniform_source_probability"] = uniform_source_probability_at(cursor["positions"])
        loss, stats = objective(model, arrays[:3], *arrays[3:], **weights)
        loss.backward()
        if destination_ensemble:
            # Each branch gets its own full gradient. The shared trunk gets their mean.
            torch._foreach_mul_([p.grad for p in head_parameters], len(DESTINATION_LR_FACTORS))
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if average_pull and (initial_average_anchor or weight_average.groups):
            pull_toward_average(trainable, average_parameters, average_pull)
        if destination_ensemble:
            pull_hybrid_destination(branch_parameters[:-1], branch_parameters[-1])
        if ema_model is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema_parameters, trainable, 1 - ema_decay)
        totals.add_(stats)
        positions += count + own_count + generated_count
        if (one_hot and (weight > 0 or holdout_positions)) or (not one_hot and (not auxiliary or (extended and weight > 0))):
            measured_personal += own_count
        cursor["positions"] += count + own_count + generated_count
        cursor["personal"] += own_count
        cursor["generated"] += generated_count
        cursor["step"] += 1
        if weight_average is not None:
            if recent_positions is not None:
                recent_positions.append(tuple(arrays[:3]))
            if (cursor["step"] - average_start_step) % average_every == 0:
                previous_groups = weight_average.groups
                weight_average.add(loss.detach())
                if average_pull and weight_average.groups > previous_groups:
                    weight_average.copy_to(average_model)
        if scheduled:
            set_scheduled_lr()
        if source_side_frozen and cursor["positions"] >= source_side_warmup_end:
            source_side_frozen = False
            model.set_source_side_warmup(False)
        return count

    def reached_limit():
        return ((scheduled and cursor["positions"] >= position_end) or
                (args.steps is not None and cursor["step"] - initial_step >= args.steps))

    try:
        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            folder = Path(stack.enter_context(TemporaryDirectory()))
            library = folder / "permissive_policy.so"
            compile_generator(library, Path(__file__).with_suffix(".c"))
            codec = PositionInput(library)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            generated = GeneratedPositions(generated_paths) if generated_paths else None
            if holdout_positions:
                holdout_cache = args.output / "fixed-holdout.pt"
                baseline_path = args.output / "holdout-baseline-opponent-only.json"
                best_path = args.output / "best-average.pt"
                fixed_inputs = weight_average_holdout_inputs(holdout_cache, holdout_shards, holdout_positions,
                                                               codec, args.seed)
                fixed_test = FixedPolicyLegalityTest(model, fixed_inputs, device, args.seed)
                del fixed_inputs
                if baseline_path.is_file():
                    baseline = json.loads(baseline_path.read_text())
                else:
                    if saved_average:
                        raise ValueError("The baseline for the fixed holdout is missing.")
                    monitor.update({"holdout_status": "Measuring the initial checkpoint"})
                    baseline = fixed_test.evaluate(model, WEIGHT_AVERAGE_HOLDOUT_BATCH)
                    write_json(baseline_path, baseline)
                best = baseline
                if best_path.is_file():
                    saved_best = torch.load(best_path, weights_only=True, map_location="cpu")
                    if saved_best["setup"].get("friendly_captures") is not False:
                        raise ValueError("The saved best weights were evaluated with different move rules. "
                                         "Choose a fresh output directory.")
                    best = saved_best["holdout"]
                    del saved_best
            while cursor["epoch"] < args.epochs and not stopped.is_set() and not reached_limit():
                order = shuffled_order(len(paths), args.seed, cursor["epoch"])
                order = order[order < downloaded]
                shard = int(order[cursor["shard"]])
                active = paths[shard]
                if reserved_shards and str(active.resolve()) in reserved_shards:
                    cursor.update(shard=cursor["shard"] + 1, row=0)
                    if cursor["shard"] == downloaded:
                        cursor.update(epoch=cursor["epoch"] + 1, shard=0)
                    continue
                seed = np.random.SeedSequence([args.seed, cursor["epoch"], shard])
                stream = batches(active, codec, main_batch, cursor["row"], seed)
                pending = pool.submit(next, stream, None)
                while not stopped.is_set() and not reached_limit():
                    entry = pending.result()
                    if entry is None:
                        cursor["shard"] += 1
                        cursor["row"] = 0
                        break
                    batch, row = entry
                    pending = pool.submit(next, stream, None)
                    if len(batch[0]):
                        used = step(batch)
                        row -= len(batch[0]) - used
                    cursor["row"] = row
                    now = time.monotonic()
                    phase_boundary = source_side and cursor["positions"] in (source_side_imitation_end,
                                                                             source_side_warmup_end)
                    ema_metrics = None
                    average_metrics = None
                    if ema_model is not None and not stopped.is_set() and cursor["step"] % EMA_PROBE_UPDATES == 0:
                        if ema_inputs is None:
                            ema_inputs = ema_probe_inputs(paths, downloaded, codec, generated, personal, args.seed, device)
                        rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0x454D41, cursor["step"]]))
                        sample_size = min(EMA_PROBE_SAMPLE, len(ema_inputs[0]))
                        indices = torch.from_numpy(rng.choice(len(ema_inputs[0]), sample_size, replace=False)).to(device)
                        probe_batch = tuple(field.index_select(0, indices) for field in ema_inputs)
                        comparison = compare_ema_weights(model, ema_model, probe_batch, args.batch_size, args.seed,
                                                         one_hot_auxiliary_weight(auxiliary_weight, cursor["positions"]))
                        ema_checks.append(comparison)
                        del ema_checks[:-EMA_PROBE_WINDOW]
                        ema_metrics = {**rolling_ema_comparison(ema_checks), "positions_trained": cursor["positions"],
                                       "global_step": cursor["step"]}
                    if (weight_average is not None and weight_average.groups and len(batch[0]) and not stopped.is_set() and
                            (cursor["step"] - average_start_step) % average_test_every == 0):
                        if not average_pull:
                            weight_average.copy_to(average_model)
                        if holdout_positions:
                            monitor.update({"status": "testing_average", "holdout_status": "Testing averaged weights"})
                            test_start = time.monotonic()
                            measured = fixed_test.evaluate(average_model, WEIGHT_AVERAGE_HOLDOUT_BATCH)
                            improved = measured["illegal_choices"] < best["illegal_choices"]
                            if improved:
                                best = measured
                                atomic_checkpoint(best_path, {"model": average_model.state_dict(), "setup": config,
                                                              "cursor": cursor.copy(), "holdout": best})
                            comparison = {"positions": holdout_positions, "average": measured, "baseline": baseline,
                                          "best": best, "improved": improved, "best_saved": best_path.is_file(),
                                          "test_seconds": time.monotonic() - test_start}
                        else:
                            comparison = compare_ema_weights(model, average_model, recent_positions.inputs(),
                                                             args.batch_size, args.seed,
                                                             one_hot_auxiliary_weight(auxiliary_weight, cursor["positions"]),
                                                             comparison_name="average")
                        average_metrics = {**comparison, "groups": weight_average.groups,
                                           "snapshots": weight_average.groups * weight_average.group_size,
                                           "positions_trained": cursor["positions"], "global_step": cursor["step"]}
                    if (phase_boundary or ema_metrics is not None or average_metrics is not None or
                            now - last_report >= 3 or cursor["step"] == initial_step + 1):
                        report(ema_metrics=ema_metrics, average_metrics=average_metrics)
                        last_report = time.monotonic()
                    if now - last_save >= CHECKPOINT_SECONDS or cursor["step"] == initial_step + 1:
                        save()
                        last_save = now
                if cursor["shard"] == downloaded:
                    cursor.update(epoch=cursor["epoch"] + 1, shard=0, row=0)
            finished = not stopped.is_set() and (not scheduled or cursor["positions"] == position_end)
            report("completed" if finished else "interrupted")
            save()
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
