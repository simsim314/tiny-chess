"""Normalized set log losses and the agreed harmonic deep-supervision weights."""

from fractions import Fraction
import math

import torch
from torch.nn import functional as F


HARMONIC_SUM = sum((Fraction(1, denominator) for denominator in range(2, 5)), Fraction())


def exit_weights(device=None, dtype=torch.float32, pairs=4, final_legality_weight=None, intermediate_legality_weight=0.0):
    auxiliary = torch.tensor([1 / denominator for denominator in range(pairs, 1, -1)],
                             device=device, dtype=dtype)
    auxiliary = auxiliary / auxiliary.sum()
    prediction = torch.cat((auxiliary / 11, auxiliary.new_tensor([10 / 11])))
    if final_legality_weight is None:
        legality = torch.cat((auxiliary * (4 / 3), auxiliary.new_tensor([8 / 3])))
    else:
        legality = auxiliary.new_tensor([intermediate_legality_weight] * (pairs - 1) + [final_legality_weight])
    return prediction, legality


def square_log_probabilities(file_logits, rank_logits):
    file_logp, rank_logp = F.log_softmax(file_logits, -1), F.log_softmax(rank_logits, -1)
    return (rank_logp[:, :, None] + file_logp[:, None, :]).flatten(1)


def normalized_set_loss(logp, acceptable):
    """-log(probability of the acceptable set) / log(64 / set size).

    Uniform predictions score one, all probability in the set scores zero.
    Evaluate in log space so saturated wrong predictions keep useful gradients.
    """
    if logp.shape != acceptable.shape or logp.shape[-1] != 64:
        raise ValueError("Set loss expects matching distributions and masks over 64 squares.")
    counts = acceptable.sum(dim=-1)
    if (counts == 0).any():
        raise ValueError("An acceptable set must contain at least one square.")
    log_mass = logp.masked_fill(~acceptable, -torch.inf).logsumexp(-1)
    denominator = torch.log(64 / counts.to(logp.dtype)).clamp_min(torch.finfo(logp.dtype).eps)
    return torch.where(counts == 64, torch.zeros_like(log_mass), (-log_mass).clamp_min(0) / denominator)


def top_choice_penalties(source, destination, legal, valid_source, rows, predicted_from, predicted_to):
    """Compare an illegal winning square with the full legal set at each pair."""
    legal_destinations = legal[rows, predicted_from]
    source_ok = valid_source[rows, predicted_from]
    destination_ok = legal_destinations.gather(-1, predicted_to.unsqueeze(-1)).squeeze(-1)

    def gap(scores, selected, acceptable, penalize):
        chosen = scores.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
        # Legal destination sets can be empty for an invalid source. Give inactive
        # rows a finite reduction before zeroing them, so backward stays finite.
        safe_set = acceptable | ~penalize.unsqueeze(-1)
        legal_scores = scores.masked_fill(~safe_set, -torch.inf)
        legal_mean_logp = legal_scores.logsumexp(-1) - safe_set.sum(-1).to(scores.dtype).log()
        return torch.where(penalize, 1 + (chosen - legal_mean_logp) / math.log(64), 0).mean(-1)

    return (gap(source, predicted_from, valid_source, ~source_ok),
            gap(destination, predicted_to, legal_destinations, source_ok & ~destination_ok))


def deeply_supervised_loss(exits, batch, legal, *, final_legality_weight=None, intermediate_legality_weight=0.0,
                           top_choice_only=False):
    """Supervise targets at every pair and apply legality at the selected pairs."""
    if len(exits) not in (4, 8):
        raise ValueError("Expected four or eight prediction pairs.")
    if top_choice_only and final_legality_weight is None:
        raise ValueError("Top-choice legality requires an explicit final legality weight.")
    if intermediate_legality_weight and not top_choice_only:
        raise ValueError("Explicit intermediate legality weights require top-choice legality.")
    size = len(batch["from_square"])
    if legal.shape != (size, 64, 64) or legal.dtype != torch.bool:
        raise ValueError("Expected one boolean 64 x 64 legality mask per position.")
    valid_source = legal.any(-1)
    if not valid_source.any(-1).all():
        raise ValueError("Terminal positions cannot supervise a next move.")
    rows = torch.arange(size, device=legal.device)
    targets_from, targets_to = batch["from_square"].long(), batch["to_square"].long()
    if not legal[rows, targets_from, targets_to].all():
        raise ValueError("A recorded target move is illegal in its training position.")
    num_exits = len(exits)
    prediction_weights, legality_weights = exit_weights(legal.device, exits[0]["from_file"].dtype,
                                                       num_exits, final_legality_weight, intermediate_legality_weight)

    def prediction_and_squares(file_key, rank_key, target):
        file = F.log_softmax(torch.stack([stage[file_key] for stage in exits]), -1)
        rank = F.log_softmax(torch.stack([stage[rank_key] for stage in exits]), -1)
        target_logp = file[:, rows, target % 8] + rank[:, rows, target // 8]
        if final_legality_weight is not None and not intermediate_legality_weight:
            file, rank = file[-1:], rank[-1:]
        return -target_logp.mean(-1) / math.log(64), (rank[..., :, None] + file[..., None, :]).flatten(-2)

    from_prediction, source = prediction_and_squares("from_file", "from_rank", targets_from)
    to_prediction, destination = prediction_and_squares("to_file", "to_rank", targets_to)
    probability_mass = None
    if top_choice_only:
        top_from, top_to = source.argmax(-1), destination.argmax(-1)
        from_legality, to_legality = top_choice_penalties(
            source, destination, legal, valid_source, rows, top_from, top_to)
        predicted_from, predicted_to = top_from[-1], top_to[-1]
        # Charge either an illegal source (2x) or an illegal destination (1x).
        legality = 2 * from_legality + to_legality
    else:
        predicted_from, predicted_to = source[-1].argmax(-1), destination[-1].argmax(-1)
        from_legality, to_legality, probability_mass = probability_legality(source, destination, legal, valid_source)
        legality = (from_legality + to_legality) / 2
    stages = legality.shape[0]
    if stages != num_exits:
        pad = (num_exits - stages, 0)
        from_legality, to_legality, legality = (F.pad(value, pad) for value in (from_legality, to_legality, legality))
    prediction = (from_prediction + to_prediction) / 2
    prediction_total = prediction_weights @ prediction
    legality_total = legality_weights @ legality
    reports = [{"from_prediction_loss": from_prediction[i].detach(),
                "to_prediction_loss": to_prediction[i].detach(),
                "from_legality_loss": from_legality[i].detach(),
                "to_legality_loss": to_legality[i].detach(),
                "prediction_loss": prediction[i].detach(), "legality_loss": legality[i].detach()}
               for i in range(num_exits)]
    with torch.no_grad():
        reports[-1].update({
            "move_accuracy": ((predicted_from == targets_from) & (predicted_to == targets_to)).float().mean(),
            "raw_illegal_rate": (~legal[rows, predicted_from, predicted_to]).float().mean(),
            "raw_from_illegal_rate": (~valid_source[rows, predicted_from]).float().mean()})
        if probability_mass is not None:
            reports[-1]["illegal_probability_mass"] = probability_mass
    return prediction_total + legality_total, {
        "prediction_loss": prediction_total.detach(), "legality_loss": legality_total.detach(),
        "prediction_weights": prediction_weights, "legality_weights": legality_weights, "exits": reports}


def probability_legality(source, destination, legal, valid_source):
    stages, size, _ = source.shape
    source_counts = valid_source.sum(-1)
    valid_log_mass = source.masked_fill(~valid_source[None], -torch.inf).logsumexp(-1)
    source_denominator = torch.log(64 / source_counts.to(source.dtype)).clamp_min(torch.finfo(source.dtype).eps)
    from_penalties = (-valid_log_mass).clamp_min(0) / source_denominator
    from_legality = from_penalties.masked_fill(source_counts[None] == 64, 0).mean(-1)

    # Sparse segmented logsumexp: only legal pairs are gathered. A [stage,
    # position, source, destination] dense tensor is never constructed.
    pair_rows, pair_sources, pair_targets = legal.nonzero(as_tuple=True)
    pair_groups = pair_rows * 64 + pair_sources
    group_ids = valid_source.flatten().nonzero(as_tuple=True)[0]
    group_rows, group_sources = group_ids // 64, group_ids % 64
    group_counts = torch.bincount(pair_groups, minlength=size * 64)[group_ids]
    group_index = pair_groups[None].expand(stages, -1)
    pair_logp = destination[:, pair_rows, pair_targets]
    maximum = source.new_full((stages, size * 64), -torch.inf).scatter_reduce(
        1, group_index, pair_logp.detach(), reduce="amax", include_self=True)
    shifted = (pair_logp - maximum.gather(1, group_index)).exp()
    group_sum = source.new_zeros((stages, size * 64)).scatter_add(1, group_index, shifted)
    group_log_mass = maximum[:, group_ids] + group_sum[:, group_ids].log()
    to_denominator = torch.log(64 / group_counts.to(source.dtype)).clamp_min(torch.finfo(source.dtype).eps)
    destination_penalties = ((-group_log_mass).clamp_min(0) / to_denominator).masked_fill(group_counts[None] == 64, 0)
    weights = (source[:, group_rows, group_sources] - valid_log_mass[:, group_rows]).exp().detach()
    per_position_to = source.new_zeros((stages, size)).scatter_add(
        1, group_rows[None].expand(stages, -1), weights * destination_penalties)
    to_legality = per_position_to.mean(-1)
    with torch.no_grad():
        pair_probability = (source[-1, pair_rows, pair_sources] + destination[-1, pair_rows, pair_targets]).exp()
        legal_mass = source.new_zeros(size).scatter_add(0, pair_rows, pair_probability)
    return from_legality, to_legality, (1 - legal_mass).clamp(0, 1).mean()


def loss_metrics(report, include_exits=False):
    final = {key: value.item() for key, value in report["exits"][-1].items()}
    metrics = {"prediction_loss": report["prediction_loss"].item(),
            "legality_loss": report["legality_loss"].item(),
            "raw_illegal_rate": final["raw_illegal_rate"],
            "raw_from_illegal_rate": final["raw_from_illegal_rate"],
            "training": {"move_accuracy": final["move_accuracy"]}}
    if "illegal_probability_mass" in final:
        metrics["illegal_probability_mass"] = final["illegal_probability_mass"]
    if include_exits:
        metrics["exits"] = [{key: value.item() for key, value in stage.items()} for stage in report["exits"]]
    return metrics
