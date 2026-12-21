"""Cumulative inverse-loss weight averaging for policy evaluation."""

from collections import deque

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector


class CumulativeWeightAverage:
    group_size = 20
    loss_floor = 1e-8

    def __init__(self, model):
        self.parameters = tuple(model.parameters())
        size = sum(parameter.numel() for parameter in self.parameters)
        device = self.parameters[0].device
        self.group_sum = torch.zeros(size, device=device, dtype=torch.float64)
        self.weighted_sum = torch.zeros_like(self.group_sum)
        self.loss_sum = self.group_sum.new_zeros(())
        self.weight_sum = self.group_sum.new_zeros(())
        self.groups = 0
        self.pending = 0

    @torch.no_grad()
    def add(self, loss):
        self.group_sum.add_(parameters_to_vector(self.parameters))
        self.loss_sum.add_(loss)
        self.pending += 1
        if self.pending == self.group_size:
            mean_loss = self.loss_sum / self.group_size
            weight = mean_loss.clamp_min(self.loss_floor).reciprocal()
            self.weighted_sum.addcmul_(self.group_sum, weight / self.group_size)
            self.weight_sum.add_(weight)
            self.groups += 1
            self.pending = 0
            self.group_sum.zero_()
            self.loss_sum.zero_()

    @torch.no_grad()
    def copy_to(self, model):
        if not self.groups:
            raise ValueError("No complete weight and loss groups have been collected.")
        mean = self.weighted_sum / self.weight_sum
        offset = 0
        for parameter in model.parameters():
            size = parameter.numel()
            parameter.copy_(mean[offset:offset + size].view_as(parameter))
            offset += size

    def state_dict(self):
        return {"groups": self.groups, "pending": self.pending, "group_size": self.group_size,
                "group_sum": self.group_sum, "loss_sum": self.loss_sum,
                "weighted_sum": self.weighted_sum, "weight_sum": self.weight_sum}

    def load_state_dict(self, state):
        if state.get("group_size") != self.group_size:
            raise ValueError("This checkpoint lacks the 20-update loss groups. Start a new phase from its live weights.")
        totals = (("group_sum", self.group_sum), ("loss_sum", self.loss_sum),
                  ("weighted_sum", self.weighted_sum), ("weight_sum", self.weight_sum))
        if (state["groups"] < 0 or not 0 <= state["pending"] < self.group_size or
                any(state[name].shape != total.shape for name, total in totals)):
            raise ValueError("The weight-average checkpoint does not match this model.")
        for name, total in totals:
            total.copy_(state[name])
        self.groups = state["groups"]
        self.pending = state["pending"]


@torch.no_grad()
def pull_toward_average(parameters, reference, fraction):
    updated = [(parameter, average) for parameter, average in zip(parameters, reference, strict=True)
               if parameter.grad is not None]
    if updated:
        live, targets = zip(*updated, strict=True)
        torch._foreach_lerp_(live, targets, fraction)


class RecentTrainingPositions:
    def __init__(self, limit):
        self.limit = limit
        self.count = 0
        self.batches = deque()

    def append(self, inputs):
        self.batches.append(inputs)
        self.count += len(inputs[0])
        while self.count - len(self.batches[0][0]) >= self.limit:
            self.count -= len(self.batches.popleft()[0])

    def inputs(self):
        return tuple(torch.cat(fields)[-self.limit:] for fields in zip(*self.batches, strict=True))


class FixedPolicyLegalityTest:
    @torch.inference_mode()
    def __init__(self, model, inputs, device, seed):
        self.tokens, self.turn, self.masks = (field.to(device) for field in inputs)
        self.own = model.own_squares(self.tokens, self.turn)
        self.legal_sources = self.masks != 0
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.empty(self.tokens.shape, device="cpu", dtype=torch.float32)
        self.noise = noise.exponential_(generator=generator).log_().neg_().to(device)

    @torch.inference_mode()
    def evaluate(self, model, batch_size):
        count = len(self.tokens)
        errors = torch.zeros(2, dtype=torch.int64, device=self.tokens.device)
        for start in range(0, count, batch_size):
            rows = slice(start, start + batch_size)
            board = model.board_input(self.tokens[rows], self.turn[rows])
            _, hidden = model.source_features(board)
            sources = model.source_logits(hidden, board).masked_fill(~self.own[rows], -torch.inf)
            legal_sources = self.legal_sources[rows]
            raw_source = sources.argmax(1, keepdim=True)
            source = (sources + self.noise[rows]).masked_fill(~legal_sources, -torch.inf).argmax(1)
            choice = F.one_hot(source, num_classes=64).to(board.dtype)
            _, features = model.destination_features(hidden, board, choice)
            target = model.destination_head(features).argmax(1, keepdim=True)
            legal_targets = model.targets(self.masks[rows], source)
            errors.add_(torch.stack(((~legal_sources.gather(1, raw_source)).sum(),
                                     (~legal_targets.gather(1, target)).sum())))
        source_errors, destination_errors = errors.tolist()
        return {"positions": count, "source_errors": source_errors, "destination_errors": destination_errors,
                "illegal_choices": source_errors + destination_errors,
                "illegal_source": source_errors / count, "illegal_destination": destination_errors / count}
