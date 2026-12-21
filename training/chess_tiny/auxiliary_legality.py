"""Training-only legal move decoders for the shared board representations."""

import math

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_HIDDEN_WIDTH = 256


def balanced_legal_targets(legal, dtype):
    """Give legal and illegal classes equal weight per position."""
    mask = legal.flatten(1)
    labels = mask.to(dtype)
    positive = labels.sum(-1, keepdim=True)
    negative = labels.shape[-1] - positive
    weights = torch.where(mask, positive.clamp_min(1).reciprocal(), negative.clamp_min(1).reciprocal())
    return labels, weights / (2 * math.log(2) * labels.shape[0])


class AuxiliaryLegality(nn.Module):
    """Decode the full legal mask independently from each pooled board embedding."""

    def __init__(self, width, num_embeddings, hidden_width=DEFAULT_HIDDEN_WIDTH):
        super().__init__()
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(width, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 64 * 64))
                                   for _ in range(num_embeddings))
        embedding_weights = torch.ones(num_embeddings)
        embedding_weights[0] = 10
        self.register_buffer("embedding_weights", embedding_weights / embedding_weights.sum(), persistent=False)

    def forward(self, embeddings, legal):
        if len(embeddings) != len(self.heads):
            raise ValueError("Expected one board embedding per legality head.")
        labels, weights = balanced_legal_targets(legal, embeddings[0].dtype)
        losses = [F.binary_cross_entropy_with_logits(head(embedding), labels, weights, reduction="sum")
                  for head, embedding in zip(self.heads, embeddings)]
        return self.embedding_weights @ torch.stack(losses)
