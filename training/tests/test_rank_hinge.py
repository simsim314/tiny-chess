import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chess_tiny.expert_value import ShareWeight, pick_hinge, rank_hinge
from chess_tiny.train_expert_value import evaluate_values


def test_the_rank_hinge_weighs_each_top_k_the_best_move_misses():
    # Position 0: the best move (0.7) is third by Q behind two clearly worse moves; a tie (0.695) is no competitor.
    q = torch.tensor([0.50, 0.60, 0.55, 0.40, 0.65, 0.30, 0.20], requires_grad=True)
    p = torch.tensor([0.70, 0.50, 0.60, 0.40, 0.695, 0.30, 0.20])
    groups = torch.tensor([0, 0, 0, 0, 0, 1, 1])
    hinge, hits = rank_hinge(q, p, groups, 2, margin=0.01, tie=0.01)
    # Position 0, competitors 0.60 and 0.55 above 0.50: top1 0.11, top2 0.06 / 2, top4 -> 0.40 - 0.5 < 0.
    # Position 1: best leads by 0.10, no penalty.
    assert hinge.item() == pytest.approx((0.11 + 0.06 / 2) / 2)
    assert hits[1].item() == 0.5 and hits[2].item() == 0.5 and hits[4].item() == 1.0
    hinge.backward()
    assert q.grad[0] < 0 and q.grad[1] > 0 and q.grad[4] == 0 and q.grad[3] == 0  # Ties and safe moves untouched.


def test_the_pick_hinge_wants_the_best_of_the_five_on_top():
    # Pairs (best, other): decision 0 has V(best) 0.40 vs others 0.35 (the other looks better to the mover) and 0.6.
    value = torch.tensor([0.40, 0.35, 0.40, 0.60, 0.30, 0.50], requires_grad=True)
    p = torch.tensor([0.70, 0.60, 0.70, 0.40, 0.65, 0.50])
    hinge, picked = pick_hinge(value, p, torch.tensor([0, 0, 1]), 2, margin=0.01, tie=0.01)
    assert hinge.item() == pytest.approx((0.06 + 0.0) / 2) and picked.item() == 0.5
    hinge.backward()
    assert value.grad[0] > 0 and value.grad[1] < 0 and value.grad[3] == 0


def test_the_share_weight_keeps_the_hinge_at_its_share():
    weight = ShareWeight(0.2)
    w = weight(40.0, 0.05)
    assert w * 0.05 / (40 + w * 0.05) == pytest.approx(0.2)
    assert ShareWeight(0.2, weight.state()).base == 40.0 and ShareWeight(0.0)(40.0, 0.05) == 0.0
    assert ShareWeight(0.2)(40.0, 0.0) == pytest.approx(0.25 * 40 / 1e-3)  # Floored.


def test_holdout_reports_the_best_move_in_the_top_k():
    probability = np.array([0.7, 0.5, 0.6, 0.4, 0.3, 0.9, 0.1])
    move_value = np.array([0.5, 0.6, 0.55, 0.1, 0.2, 0.8, 0.9])  # Best ranked third; second position: second.
    groups = np.array([0, 0, 0, 0, 0, 1, 1])
    result = evaluate_values(1 - move_value, probability, groups, 0.0)
    assert result["best_move"] == 0.0 and result["top2"] == 0.5 and result["top4"] == 1.0 and result["top8"] == 1.0
