"""A gated mixture of 64 board-value experts with 65 independent board encodings.

Every board gets 65 encodings of 256 dimensions, one per network: encoding 0
feeds the gate, encodings 1-64 feed one expert each. An encoding is a sum of
learned (side to move, square, token) embeddings, as in the material-cluster
models, only wider.

    gate     LayerNorm(256) -> Linear(256 -> 64) -> softmax           weights w
    expert i LayerNorm(256) -> Linear(256 -> 64) -> LayerNorm(64)     output o_i
    mix      sum_i w_i o_i                                            (64)
    head     Linear(64 -> 32) -> SiLU -> Linear(32 -> 1) -> sigmoid   V

An expert's first LayerNorm has no affine part: the linear layer after it
absorbs a scale and shift exactly, so the function class is unchanged.

V(x) is the win score for the side to move of board x, as before. Boards whose
outcome the rules settle (side to move has no king, or two bare kings) take
their exact value instead of the network's.

``ResidualExpertBins`` is a much smaller system (about 674K weights) shaped to
run as a cellular automaton, where weights cost cells and compute is free:

    board    mirrored so the side to move is White; one table of 1024 x 128
    code     LayerNorm(sum of the board's rows)                       (128)
    gate     Linear(128 -> 32) -> softmax                             weights w
    expert i Linear(128 -> 32), then 12 x  h <- h + ReLU(W h + b)     h_i (32)
    mix      sum_i w_i h_i                                            (32)
    head     Linear(32 -> 32), plain (not residual), softmax over 32 win-probability bins
    value    V = expected bin centre

It trains on a two-hot cross-entropy per child plus the best-vs-other
difference (``pair_loss``). With ``nudge`` set, training (never evaluation or
play) picks boards at random (each with chance ``nudge_rate``, default 1 in
100) and hands a random share of up to ``nudge`` of their gate weight to one
random expert, so every expert keeps receiving some gradient and none falls asleep.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .value_play import ValueModelUnavailable


ARCHITECTURE = "move-value-gated-experts256x64"
EXPERTS = 64
WIDTH = 256
EXPERT_OUTPUT = 64
HEAD_HIDDEN = 32
PADDING = 64 * 16  # Rows per side to move: square x token.
WHITE_KING, BLACK_KING = 6, 12
EMPTY_TOKENS = (0, 13)  # Token 13 is an empty en-passant square.
# Native tokens 13-15 (en passant, castling rooks) add the empty / rook embedding.
BASE_TOKEN = torch.tensor([*range(13), 0, 4, 10])

BINS_ARCHITECTURE = "move-value-residual-experts32x12-bins32"
# A board flipped top to bottom with colours swapped (castling rooks too) is the same game for the other side.
MIRROR_TOKEN = torch.tensor([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 13, 15, 14])
MIRROR_SQUARE = torch.arange(64) ^ 56


def table_counts(tokens, base_token, square_offsets):
    """How often each (square, token) row enters each board's sum, shape (boards, 1024)."""
    extra = torch.where(tokens >= 13, tokens + square_offsets, PADDING)
    indices = torch.cat((base_token[tokens] + square_offsets, extra), dim=1)
    counts = torch.zeros(len(tokens), PADDING + 1, device=tokens.device)
    counts.scatter_add_(1, indices, torch.ones_like(indices, dtype=counts.dtype))
    return counts[:, :PADDING]


class GatedExpertValue(nn.Module):
    architecture = ARCHITECTURE

    def __init__(self, experts=EXPERTS, width=WIDTH, output=EXPERT_OUTPUT, hidden=HEAD_HIDDEN):
        super().__init__()
        self.experts, self.width, self.output = experts, width, output
        # Rows are (side to move, square * 16 + token); the gate and the experts own separate encodings.
        self.gate_embeddings = nn.Parameter(torch.randn(2, PADDING, width) * 0.02)
        self.expert_embeddings = nn.Parameter(torch.randn(2, PADDING, experts * width) * 0.02)
        self.gate_norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, experts)
        self.expert_weight = nn.Parameter(torch.randn(experts, width, output) * width ** -0.5)
        self.expert_bias = nn.Parameter(torch.zeros(experts, output))
        self.output_weight = nn.Parameter(torch.ones(experts, output))
        self.output_bias = nn.Parameter(torch.zeros(experts, output))
        self.head = nn.Sequential(nn.Linear(output, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.register_buffer("base_token", BASE_TOKEN.clone(), persistent=False)
        self.register_buffer("square_offsets", 16 * torch.arange(64), persistent=False)

    def row_counts(self, positions):
        """How often each table row enters each board's sum, shape (boards, 1024)."""
        return table_counts(positions[:, :64].long(), self.base_token, self.square_offsets)

    def mixture(self, positions):
        """Gate weights (boards, 64) and weighted expert output (boards, 64), boards in input order.

        An encoding is a row-count matrix times its side's half of the table. The
        dense product beats a gather, whose backward pass scatters 64 wide rows
        per board. Boards are grouped by side to move, and only the small
        outputs are put back in order.
        """
        side = positions[:, 64].long()
        order = side.argsort(stable=True)
        white = int((side == 0).sum())
        counts = self.row_counts(positions)[order]
        halves = (counts[:white], counts[white:])
        gate_codes = torch.cat([part @ self.gate_embeddings[s] for s, part in enumerate(halves)])
        expert_codes = torch.cat([part @ self.expert_embeddings[s] for s, part in enumerate(halves)])
        weights = self.gate(self.gate_norm(gate_codes)).softmax(dim=1)
        hidden = F.layer_norm(expert_codes.view(len(positions), self.experts, self.width), (self.width,))
        outputs = torch.einsum("bew,ewo->beo", hidden, self.expert_weight) + self.expert_bias
        outputs = F.layer_norm(outputs, (self.output,)) * self.output_weight + self.output_bias
        mixed = torch.einsum("be,beo->bo", weights, outputs)
        restore = order.argsort()
        return weights[restore], mixed[restore]

    def forward(self, positions):
        return self.head(self.mixture(positions)[1]).squeeze(-1).sigmoid()

    def values(self, positions):
        """Network values, with exact values for boards the rules settle."""
        return settled_values(positions, self(positions))


class ResidualExpertBins(nn.Module):
    architecture = BINS_ARCHITECTURE

    def __init__(self, experts=32, embedding=128, width=32, layers=12, bins=32):
        super().__init__()
        self.experts, self.embedding, self.width, self.layers = experts, embedding, width, layers
        self.nudge = 0.0  # Training only: largest gate share handed to a random expert on a nudged board.
        self.nudge_rate = 0.01  # Chance that a training board is nudged.
        self.embeddings = nn.Parameter(torch.randn(PADDING, embedding) * 0.02)
        self.norm = nn.LayerNorm(embedding)
        self.gate = nn.Linear(embedding, experts)
        self.input_weight = nn.Parameter(torch.randn(experts, embedding, width) * embedding ** -0.5)
        self.input_bias = nn.Parameter(torch.zeros(experts, 1, width))
        # Each block adds about 1/layers of the stream's energy, so 12 blocks grow it under 3x at the start.
        self.layer_weight = nn.Parameter(torch.randn(layers, experts, width, width) * (2 / (width * layers)) ** 0.5)
        self.layer_bias = nn.Parameter(torch.zeros(layers, experts, 1, width))
        self.head = nn.Linear(width, bins)
        self.register_buffer("centers", torch.linspace(0, 1, bins), persistent=False)
        self.register_buffer("base_token", BASE_TOKEN.clone(), persistent=False)
        self.register_buffer("square_offsets", 16 * torch.arange(64), persistent=False)
        self.register_buffer("mirror_token", MIRROR_TOKEN.clone(), persistent=False)
        self.register_buffer("mirror_square", MIRROR_SQUARE.clone(), persistent=False)

    def tokens(self, positions):
        """Board tokens with the side to move as White: Black-to-move boards are mirrored."""
        tokens = positions[:, :64].long()
        mirrored = self.mirror_token[tokens[:, self.mirror_square]]
        return torch.where(positions[:, 64, None].bool(), mirrored, tokens)

    def mixture(self, positions):
        """Gate weights (boards, experts) and mixed bin logits (boards, bins).

        The returned gate weights are the gate's own; in training with ``nudge`` the mix uses the nudged ones.
        """
        counts = table_counts(self.tokens(positions), self.base_token, self.square_offsets)
        code = self.norm(counts @ self.embeddings)
        weights = self.gate(code).softmax(dim=1)
        boards = len(positions)
        mixing = weights
        if self.training and self.nudge > 0:
            nudged = torch.rand(boards, 1, device=weights.device) < self.nudge_rate
            share = torch.rand(boards, 1, device=weights.device, dtype=weights.dtype) * self.nudge * nudged
            chosen = torch.randint(self.experts, (boards,), device=weights.device)
            mixing = (1 - share) * weights + share * F.one_hot(chosen, self.experts).to(weights.dtype)
        # All 32 input projections in one product, then the experts side by side: (experts, boards, width).
        projection = self.input_weight.permute(1, 0, 2).reshape(self.embedding, -1)
        hidden = (code @ projection).view(boards, self.experts, self.width).transpose(0, 1) + self.input_bias
        for weight, bias in zip(self.layer_weight, self.layer_bias, strict=True):
            hidden = hidden + torch.baddbmm(bias, hidden, weight).relu()
        return weights, self.head(torch.einsum("be,ebo->bo", mixing, hidden))

    def forward(self, positions):
        return self.mixture(positions)[1].softmax(dim=1) @ self.centers

    def values(self, positions):
        return settled_values(positions, self(positions))

    def balance(self, weights):
        """Even-usage term: experts * sum(mean gate weight per expert ** 2); 1 when the batch is even."""
        return self.experts * weights.mean(dim=0).square().sum()


TOP3_ARCHITECTURE = "move-value-residual-experts80x10-top3-bins32"


class TopResidualExpertBins(ResidualExpertBins):
    """Sparse version: 80 residual experts of 10 blocks, only the gate's top 3 run on a board.

        gate     Linear(128 -> 80) -> softmax p; choose the 3 largest of log p + route_bias, weights their
                 p rescaled to sum 1, ordered w_1 >= w_2 >= w_3
        expert   Linear(128 -> 32), then 10 x  h <- h + ReLU(W h + b)              (only the chosen 3)
        slots    s_k = w_k h_(k-th expert)                                         (3 x 32, by rank)
        head     Linear(96 -> 32) over [s_1, s_2, s_3] -> softmax over 32 bins; V = expected bin centre

    Training only, from the first step: with chance ``wake_rate`` (1 in 250) a board wakes one expert
    outside its top 3, whose output enters every slot at ``wake_share`` (1/4), the slot's own expert keeping
    the rest (3/4). Only weak experts are woken: those whose running load (``load_average``, the share of
    chosen slots) is below ``weak_ratio`` (0.5%) of the busiest expert's, i.e. starving, not merely rare
    specialists; one is drawn at random, and with none weak nobody is woken. The woken expert learns from the
    board, so its expertise does not fade away; the gate does not learn.

    Load balancing, as in DeepSeek-V3 (auxiliary-loss-free): ``route_bias`` only decides which experts are
    chosen, never their weights. After every training batch each expert's bias moves by ``bias_rate``, up if
    it was chosen less than its even share (3/80 of the slots) and down if more. A gate collapsing onto a few
    experts (as the first run did within 1.6M positions, under the loss term alone) is pulled back to an even
    load. After the warm-up (``bias_free``, set by the trainer at ``bias_until`` positions) the balancing stops:
    the gate chooses freely, the bias fades (``bias_decay`` per batch) and only a weak expert (as for
    wake-ups) has its bias raised, so none goes unused. ``free_balance`` (0 by default) keeps a faint balancing
    push in free routing: each batch every bias also moves by that step towards an even load, as in the warm-up.
    The optional balance term is Switch-style: experts * sum_i f_i P_i, where f_i is expert i's share of
    the chosen slots and P_i its mean gate probability; 1 when the load is even.

    Boards are sorted by expert and each expert's rows padded to the busiest one, so every block is one
    batched product over (experts, rows, 32), as in the dense model, and no board is dropped.
    """

    architecture = TOP3_ARCHITECTURE

    def __init__(self, experts=80, embedding=128, width=32, layers=10, bins=32, active=3):
        super().__init__(experts, embedding, width, layers, bins)
        self.active = active
        self.wake_rate = 1 / 250  # Training only: chance that a board wakes a random expert.
        self.wake_share = 0.25  # The woken expert's part of every slot.
        self.head = nn.Linear(active * width, bins)
        self.bias_rate = 0.005  # Training only: route-bias step per batch.
        self.bias_free = False  # After the warm-up: no balancing, only the floor.
        self.weak_ratio = 0.005  # Weak: running load below this fraction of the busiest expert's.
        self.bias_decay = 0.0  # Free routing: the bias shrinks by this fraction per batch.
        self.free_balance = 0.0  # Free routing: a faint balancing step per batch (e.g. bias_rate / 100).
        self.register_buffer("route_bias", torch.zeros(experts))
        # Running share of the chosen slots per expert (training batches); not saved, it settles in ~100 batches.
        self.register_buffer("load_average", torch.full((experts,), 1 / experts), persistent=False)
        self.load_momentum = 0.01
        self.probabilities = None  # The last training batch's gate probabilities, for the balance term.

    def run_experts(self, code, rows, chosen, keep=False):
        """Outputs (pairs, width) of expert ``chosen[j]`` on board ``rows[j]``. With ``keep`` also the stream
        after every block: (pairs, layers, width)."""
        order = torch.argsort(chosen)
        expert = chosen[order]
        counts = torch.bincount(expert, minlength=self.experts)
        slot = torch.arange(len(expert), device=code.device) - (torch.cumsum(counts, 0) - counts)[expert]
        inputs = code.new_zeros(self.experts, int(counts.max()), self.embedding)
        inputs[expert, slot] = code[rows[order]]
        hidden = torch.baddbmm(self.input_bias, inputs, self.input_weight)
        streams = []
        for weight, bias in zip(self.layer_weight, self.layer_bias, strict=True):
            hidden = hidden + torch.baddbmm(bias, hidden, weight).relu()
            if keep:
                streams.append(hidden)
        out = torch.empty(len(expert), self.width, device=code.device, dtype=hidden.dtype)
        out[order] = hidden[expert, slot]
        if not keep:
            return out
        stacked = torch.stack(streams, dim=2)  # (experts, rows, layers, width)
        kept = torch.empty(len(expert), self.layers, self.width, device=code.device, dtype=hidden.dtype)
        kept[order] = stacked[expert, slot]
        return out, kept

    def mixture(self, positions, taps=False):
        """The boards' mixing weights (boards, experts; zero outside the top 3) and bin logits (boards, bins).
        With ``taps`` (the move model) also the chosen experts (boards, 3) and their streams after every block
        (boards, 3, layers, width)."""
        counts = table_counts(self.tokens(positions), self.base_token, self.square_offsets)
        code = self.norm(counts @ self.embeddings)
        logits = self.gate(code)
        probabilities = logits.softmax(dim=1)
        chosen = (logits.detach() + self.route_bias).topk(self.active, dim=1)[1]
        top, rank = probabilities.gather(1, chosen).sort(dim=1, descending=True)
        chosen = chosen.gather(1, rank)
        weights = top / top.sum(dim=1, keepdim=True)
        boards = len(positions)
        if self.training:
            with torch.no_grad():
                load = torch.bincount(chosen.reshape(-1), minlength=self.experts) / chosen.numel()
                self.load_average.lerp_(load, self.load_momentum)
        if self.training and self.bias_rate > 0:
            with torch.no_grad():
                if self.bias_free:
                    self.route_bias.mul_(1 - self.bias_decay).add_(self.bias_rate * self.weak())
                    if self.free_balance:
                        self.route_bias += self.free_balance * torch.sign(1 / self.experts - load)
                else:
                    self.route_bias += self.bias_rate * torch.sign(1 / self.experts - load)
        rows = torch.arange(boards, device=code.device).repeat_interleave(self.active)
        pairs, chosen_flat = rows, chosen.reshape(-1)
        woken = None
        if self.training and self.wake_rate > 0:
            woken = (torch.rand(boards, device=code.device) < self.wake_rate).nonzero().squeeze(1)
            if len(woken):
                candidates = self.weak().float().expand(len(woken), -1).scatter(1, chosen[woken], 0)
                woken = woken[candidates.sum(dim=1) > 0]  # Nobody weak outside the top 3: no wake-up.
                if len(woken):
                    candidates = candidates[candidates.sum(dim=1) > 0]
                    pairs = torch.cat((rows, woken))
                    chosen_flat = torch.cat((chosen_flat, torch.multinomial(candidates, 1).squeeze(1)))
        outputs = self.run_experts(code, pairs, chosen_flat, keep=taps)
        if taps:
            outputs, streams = outputs
        slots = outputs[:boards * self.active].view(boards, self.active, self.width)
        if woken is not None and len(woken):
            wake = outputs[boards * self.active:]
            slots = slots.index_put((woken,), (1 - self.wake_share) * slots[woken]
                                    + self.wake_share * wake[:, None, :])
        self.probabilities = probabilities if self.training else None
        mixing = torch.zeros_like(probabilities).scatter(1, chosen, weights)
        logits = self.head((weights[:, :, None] * slots).reshape(boards, -1))
        if taps:
            return mixing, logits, chosen, streams[:boards * self.active].view(boards, self.active, self.layers, -1)
        return mixing, logits

    def weak(self):
        """Experts starving for boards: running load below ``weak_ratio`` of the busiest expert's."""
        return self.load_average < self.weak_ratio * self.load_average.max()

    def balance(self, weights):
        """Switch-style load term: experts * sum_i (share of chosen slots) * (mean gate probability)."""
        load = (weights > 0).float().mean(dim=0) / self.active
        return self.experts * (load * self.probabilities.mean(dim=0)).sum()


MOVES_ARCHITECTURE = "move-value-residual-experts80x10-top3-bins32-moves"
MOVER_TOKENS = torch.tensor([False, *[True] * 6, *[False] * 6, True, True, False])  # Side-to-move pieces, en passant.


class TopExpertsWithMoves(TopResidualExpertBins):
    """The top-3 expert network plus a side net that scores every legal move from one pass over the board.

        move code e   = sum of rows for the squares the move changes, in the mover's frame (side to move as White):
                        + F[square, piece] where a mover's piece leaves (or the en-passant mark goes),
                        + T[square, piece] where a piece arrives, - C[square, piece] where an opponent piece is
                        captured; castling and en passant are covered by the same rule      (32)
        taps          for each chosen expert k and block l: u = ReLU(W_kl [h_kl ; e] + b_kl)   64 -> 4
                        (h_kl the expert's stream after block l; its half W_h h is shared by all moves)
        score         [all 3 x 10 x 4 = 120 taps] -> 8 -> ReLU -> 1;  Q = sigmoid(score)
                        = the mover's win probability after the move (dataset p_win)

    The board itself still runs once, as in the top-3 model (``values`` is unchanged). Per move the side net
    costs about 4.8K multiply-adds against about 56K for a full child evaluation.
    """

    architecture = MOVES_ARCHITECTURE

    def __init__(self, experts=80, embedding=128, width=32, layers=10, bins=32, active=3, move_width=32, taps=4,
                 hidden=8):
        super().__init__(experts, embedding, width, layers, bins, active)
        self.move_width, self.taps = move_width, taps
        self.move_from = nn.Parameter(torch.randn(PADDING, move_width) * 0.02)
        self.move_to = nn.Parameter(torch.randn(PADDING, move_width) * 0.02)
        self.move_capture = nn.Parameter(torch.randn(PADDING, move_width) * 0.02)
        self.tap_weight = nn.Parameter(torch.randn(experts, layers, width + move_width, taps)
                                       * (width + move_width) ** -0.5)
        self.tap_bias = nn.Parameter(torch.zeros(experts, layers, taps))
        self.read = nn.Sequential(nn.Linear(active * layers * taps, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.register_buffer("mover_tokens", MOVER_TOKENS.clone(), persistent=False)

    def side_parameters(self):
        return [p for name, p in self.named_parameters() if name.startswith(("move_", "tap_", "read."))]

    def trunk_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith(("move_", "tap_", "read."))]

    def move_codes(self, parents, children, groups):
        """The 32-wide code of each move: parent ``groups[i]`` to child ``i``, in the parent's mover frame."""
        before = self.tokens(parents)[groups]
        flip = parents[groups, 64].bool()
        raw = children[:, :64].long()
        after = torch.where(flip[:, None], self.mirror_token[raw[:, self.mirror_square]], raw)
        move, square = (before != after).nonzero(as_tuple=True)
        left, came = before[move, square], after[move, square]
        codes = torch.zeros(len(children), self.move_width, device=parents.device, dtype=self.move_from.dtype)
        mover = self.mover_tokens[left]
        leaves = (left != 0) & mover
        taken = (left != 0) & ~mover
        arrives = came != 0
        codes = codes.index_add(0, move[leaves], self.move_from[16 * square[leaves] + left[leaves]])
        codes = codes.index_add(0, move[taken], -self.move_capture[16 * square[taken] + left[taken]])
        return codes.index_add(0, move[arrives], self.move_to[16 * square[arrives] + came[arrives]])

    def move_scores(self, parents, children, groups, chosen, streams, rows=8192):
        """Logits of Q for every move (child ``i`` of parent ``groups[i]``), given the parents' chosen experts
        and their streams from ``mixture(parents, taps=True)``. The board half of every tap is computed once
        per parent here, so the tap weights learn even when the streams come without gradient."""
        codes = self.move_codes(parents, children, groups)
        experts, span = self.experts, self.layers * self.taps
        board_weight = self.tap_weight[:, :, :self.width][chosen]  # (parents, 3, layers, width, taps)
        board_taps = torch.einsum("bkld,bkldt->bklt", streams, board_weight).reshape(len(parents), self.active, span)
        move_weight = self.tap_weight[:, :, self.width:].permute(2, 0, 1, 3).reshape(self.move_width, -1)
        picked = chosen[groups]
        move_taps = []
        for start in range(0, len(codes), rows):  # All experts' move halves, then the 3 chosen: (moves, 3, 40).
            every = (codes[start:start + rows] @ move_weight).view(-1, experts, span)
            index = picked[start:start + rows, :, None].expand(-1, -1, span)
            move_taps.append(every.gather(1, index))
        taps = board_taps[groups] + torch.cat(move_taps) + self.tap_bias.view(experts, span)[picked]
        return self.read(taps.relu().reshape(len(codes), -1)).squeeze(1)

    def move_values(self, parents, children, groups):
        """The mover's win probability after each move, from one pass over each parent board."""
        _, _, chosen, streams = self.mixture(parents, taps=True)
        return self.move_scores(parents, children, groups, chosen, streams).sigmoid()


def best_of_groups(probability, groups, count):
    """Index of each group's first best move (groups contiguous and ascending); -1 for an empty group."""
    sizes = torch.bincount(groups, minlength=count)
    starts = torch.cumsum(sizes, 0) - sizes
    order = torch.argsort(groups.double() * 2 - probability.double(), stable=True)
    return torch.where(sizes > 0, order[starts.clamp(max=len(order) - 1)], -1)


def side_loss(model, parents, children, groups, probability, *, pair_weight, trunk_grad=True):
    """Side-net loss over every scored move: BCE of Q against p_win, plus pair_weight x MSE of each move's
    difference to its position's best move against the dataset's difference. With ``trunk_grad`` false the
    board pass runs without gradient (the frozen phase). Returns the loss, Q, predicted and target
    differences (non-best moves) and the BCE."""
    with torch.set_grad_enabled(trunk_grad and torch.is_grad_enabled()):
        _, _, chosen, streams = model.mixture(parents, taps=True)
    score = model.move_scores(parents, children, groups, chosen, streams)
    q = score.sigmoid()
    bce = F.binary_cross_entropy_with_logits(score, probability)
    best = best_of_groups(probability, groups, len(parents))[groups]
    others = best != torch.arange(len(groups), device=groups.device)
    predicted = (q[best] - q)[others]
    target = (probability[best] - probability)[others]
    difference = F.mse_loss(predicted, target) if len(predicted) else q.new_zeros(())
    return bce + pair_weight * difference, q, predicted, target, bce


RANK_TOPS = (1, 2, 4, 8)  # The side net's top k the best move should be in, weighted 1/k.
RANK_MARGIN = 0.01  # Win-probability points the best move should lead by.
RANK_TIE = 0.01  # Moves within this of the best are not its competitors: ties are not punished.


def grouped_matrix(values, groups, count, fill):
    """values (contiguous ascending groups) laid out as rows of a (count, widest group) matrix."""
    sizes = torch.bincount(groups, minlength=count)
    starts = torch.cumsum(sizes, 0) - sizes
    column = torch.arange(len(groups), device=groups.device) - starts[groups]
    matrix = values.new_full((count, max(int(sizes.max()) if len(groups) else 1, 1)), fill)
    matrix[groups, column] = values
    return matrix


def rank_hinge(q, probability, groups, count, *, tops=RANK_TOPS, margin=RANK_MARGIN, tie=RANK_TIE):
    """Hinge pushing each position's best move into the side net's top 1, 2, 4 and 8 with weights
    1, 1/2, 1/4, 1/8: for each k, relu(k-th highest Q among the clearly worse moves - Q(best) + margin),
    zero once fewer than k of them score within ``margin`` of the best. Returns the mean penalty over
    positions that have a clearly worse move, and per k the share of them with the best move in the top k."""
    best = best_of_groups(probability, groups, count)
    owner = best[groups]
    competitor = probability[owner] - probability > tie
    violation = torch.where(competitor, q - q[owner] + margin, q.new_full((), -2.0))
    matrix = grouped_matrix(violation, groups, count, -2.0)
    top = matrix.topk(min(max(tops), matrix.shape[1]), dim=1).values
    used = top[:, 0] > -1
    if not used.any():
        return q.new_zeros(()), {}
    penalty, hits = q.new_zeros(count), {}
    for k in tops:
        if k <= top.shape[1]:
            penalty = penalty + top[:, k - 1].relu() / k
            hits[k] = (top[used, k - 1] <= margin).float().mean()
        else:
            hits[k] = q.new_ones(())
    return penalty[used].mean(), hits


def pick_hinge(value, probability, decisions, count, *, margin=RANK_MARGIN, tie=RANK_TIE):
    """Hinge on the value net's pick among a decision's moves, from (best, other) child pairs (rows 0::2
    the best, 1::2 the others; a move's value is 1 - V(child)): relu(max over clearly worse others of their
    value - the best's + margin). Returns the mean penalty over decisions with a clearly worse move and the
    share of them where the best move scores highest."""
    gap = probability[0::2] - probability[1::2]
    violation = torch.where(gap > tie, value[0::2] - value[1::2] + margin, value.new_full((), -2.0))
    worst = grouped_matrix(violation, decisions, count, -2.0).max(dim=1).values
    used = worst > -1
    if not used.any():
        return value.new_zeros(()), value.new_ones(())
    return worst[used].relu().mean(), (worst[used] <= margin).float().mean()


class ShareWeight:
    """Weight that keeps a hinge term about ``share`` of its net's loss: share / (1 - share) x the running
    mean of the base loss over the running mean of the hinge (floored so a vanishing hinge is not blown up)."""

    def __init__(self, share, state=None, decay=0.99, floor=1e-3):
        self.share, self.decay, self.floor = share, decay, floor
        self.base, self.hinge = (state or {}).get("base"), (state or {}).get("hinge")

    def __call__(self, base, hinge):
        base, hinge = float(base), float(hinge)
        self.base = base if self.base is None else self.decay * self.base + (1 - self.decay) * base
        self.hinge = hinge if self.hinge is None else self.decay * self.hinge + (1 - self.decay) * hinge
        return self.share / (1 - self.share) * self.base / max(self.hinge, self.floor) if self.share else 0.0

    def state(self):
        return {"base": self.base, "hinge": self.hinge}


MODELS = {ARCHITECTURE: GatedExpertValue, BINS_ARCHITECTURE: ResidualExpertBins,
          TOP3_ARCHITECTURE: TopResidualExpertBins, MOVES_ARCHITECTURE: TopExpertsWithMoves}


def two_hot(values, bins):
    """Each value in [0, 1] split between its two nearest of ``bins`` evenly spaced centres."""
    position = values.clamp(0, 1) * (bins - 1)
    low = position.floor().clamp(max=bins - 2)
    upper = position - low
    target = torch.zeros(len(values), bins, device=values.device, dtype=values.dtype)
    target.scatter_(1, low.long()[:, None], (1 - upper)[:, None])
    target.scatter_add_(1, low.long()[:, None] + 1, upper[:, None])
    return target


def pair_loss(model, positions, probability, *, score_weight, pair_weight, balance_weight=0.0):
    """Training loss on (best, other) child pairs: rows 0::2 are best children, 1::2 the others.

    ``probability`` is the mover's dataset win probability of each move; a child's own target is
    1 - probability. Returns the loss, child values, predicted and target differences, and the mean
    bin cross-entropy (None for the gated model).

    Gated model: MSE(difference) + score_weight * MSE(child scores).
    Bin model:   pair_weight * MSE(difference) + two-hot cross-entropy over the boards the rules leave open
                 + balance_weight * model.balance (dense model: experts * sum(mean gate weight per expert ** 2);
                 top-3 model: the Switch load term). Either is 1 when the batch uses every expert equally and
                 rises toward the expert count as the gate collapses onto few.
    """
    if isinstance(model, ResidualExpertBins):
        weights, logits = model.mixture(positions)
        log_p = logits.log_softmax(dim=1)
        value = settled_values(positions, log_p.exp() @ model.centers)
        open_board = ~settled(positions)
        entropy = -(two_hot(1 - probability, len(model.centers)) * log_p).sum(dim=1)
        ce = (entropy * open_board).sum() / open_board.sum().clamp_min(1)
        balance = model.balance(weights) if balance_weight else weights.new_zeros(())
    else:
        value, ce = model.values(positions), None
    predicted = value[1::2] - value[0::2]  # = (1 - V(best)) - (1 - V(other))
    target = probability[0::2] - probability[1::2]
    difference = F.mse_loss(predicted, target)
    loss = (pair_weight * difference + ce + balance_weight * balance if ce is not None else
            difference + score_weight * F.mse_loss(value, 1 - probability))
    return loss, value, predicted, target, ce


def settled(positions):
    """Boards whose value the rules fix: the side to move has no king, or only two kings are left."""
    tokens = positions[:, :64]
    kings = (tokens == WHITE_KING) | (tokens == BLACK_KING)
    count = kings.sum(dim=1)
    pieces = ((tokens != EMPTY_TOKENS[0]) & (tokens != EMPTY_TOKENS[1])).sum(dim=1)
    return (count < 2) | ((count == 2) & (pieces == 2))


def settled_values(positions, values):
    tokens = positions[:, :64]
    kings = (tokens == WHITE_KING) | (tokens == BLACK_KING)
    count = kings.sum(dim=1)
    pieces = ((tokens != EMPTY_TOKENS[0]) & (tokens != EMPTY_TOKENS[1])).sum(dim=1)
    # The side to move has lost its king: the previous move captured it.
    values = torch.where(count < 2, torch.zeros_like(values), values)
    bare = (count == 2) & (pieces == 2)
    if bare.any():
        squares = kings[bare].nonzero()[:, 1].view(-1, 2)
        rank, file = squares // 8, squares % 8
        touching = ((rank[:, 0] - rank[:, 1]).abs() <= 1) & ((file[:, 0] - file[:, 1]).abs() <= 1)
        # Touching kings: the side to move captures. Otherwise a dead draw.
        values = values.clone()
        values[bare] = torch.where(touching, 1.0, 0.5).to(values.dtype)
    return values


class ExpertCheckpoint:
    """The latest checkpoint of a training run, read only when asked (once per game).

    ``values`` has the ensemble interface the single-move engine expects:
    board values and, per board, the model that scored it.
    """

    def __init__(self, path):
        path = Path(path)
        self.path = path / "last.pt" if path.is_dir() else path
        self.model = None
        self.stamp = None
        self.details = {}

    def reload(self):
        """Load the checkpoint if it changed since the last load; returns True if it did."""
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            raise ValueModelUnavailable(f"No checkpoint yet at {self.path}.") from None
        stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if stamp == self.stamp:
            return False
        # Memory-map so the optimizer state stored beside the weights is never read.
        saved = torch.load(self.path, weights_only=True, map_location="cpu", mmap=True)
        architecture = saved["setup"].get("model_architecture", saved["setup"]["architecture"])
        if architecture not in MODELS:
            raise ValueError(f"{self.path} is not an expert-system checkpoint.")
        model = MODELS[architecture]()
        model.load_state_dict(saved["model"])
        self.model = model.requires_grad_(False).eval()
        self.stamp = stamp
        self.details = {"positions": saved["cursor"]["positions"], "step": saved["cursor"]["step"],
                        "architecture": architecture, "parameters": sum(p.numel() for p in model.parameters()),
                        "best": saved["setup"].get("best"),
                        "saved_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                        "loaded_at": datetime.now(timezone.utc).isoformat()}
        return True

    @torch.inference_mode()
    def values(self, positions):
        if self.model is None:
            self.reload()
        return self.model.values(positions), [self.model.architecture] * len(positions)

    def info(self):
        return {"policy": "expert-system", "checkpoint": str(self.path), **self.details}


RECORD_PREFIX = "highest_new_elo_"  # Elo records under the round-robin opponent ratings (2026-11-28).
OLD_RECORD_PREFIX = "highest_elo_"  # Records under the first, 400-game ratings, and of older runs.


def elo_checkpoints(run, prefix=RECORD_PREFIX):
    """The run's ``<prefix><elo>.pt`` files as (elo, path), highest rating first."""
    files = []
    for path in Path(run).glob(f"{prefix}*.pt"):
        try:
            files.append((int(path.stem.removeprefix(prefix)), path))
        except ValueError:
            continue
    return sorted(files, reverse=True)


def highest_elo_checkpoint(run):
    """The run's highest record: under the current ratings if it has any, else the highest old-rating one."""
    files = elo_checkpoints(run) or elo_checkpoints(run, OLD_RECORD_PREFIX)
    return files[0][1] if files else None


def checkpoint_choices(run):
    """The checkpoints a player can choose in a run folder: best, latest, every earlier Elo record holder
    (highest first), records under the old opponent ratings, those set aside by a rating reset, and the
    model it started from.

    Returns {key: (label, path)} for the files that exist, best first. A file path is its own only choice.
    """
    run = Path(run)
    if run.is_file():
        return {"checkpoint": ("Checkpoint", run)}
    choices = {}
    records, old = elo_checkpoints(run), elo_checkpoints(run, OLD_RECORD_PREFIX)
    if not records:  # A run with records under the old ratings only: they are its list.
        records, old = old, []
    if records:
        choices["best"] = (f"Highest Elo {records[0][0]}", records[0][1])
    elif (run / "best.pt").is_file():  # Runs from before the Elo rating.
        choices["best"] = ("Best", run / "best.pt")
    if (run / "last.pt").is_file():
        choices["latest"] = ("Latest", run / "last.pt")
    for elo, path in records[1:]:
        choices[f"elo-{elo}"] = (f"Earlier record, Elo {elo}", path)
    for elo, path in old:
        choices[f"old-elo-{elo}"] = (f"Record under the old opponent ratings, Elo {elo}", path)
    for prefix in (f"before-reset-{RECORD_PREFIX}", f"before-reset-{OLD_RECORD_PREFIX}"):
        for elo, path in elo_checkpoints(run, prefix):
            choices[f"before-reset-elo-{elo}"] = (f"Record before the rating reset, Elo {elo}", path)
    try:
        start = json.loads((run / "config.json").read_text()).get("init")
    except (FileNotFoundError, json.JSONDecodeError):
        start = None
    if start and Path(start).is_file():
        choices["start"] = ("Starting model", Path(start))
    return choices
