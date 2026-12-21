"""Coverage for legality-only post-training and its raw prediction metrics."""

from argparse import Namespace
from hashlib import sha256
import json

import chess
import numpy as np
import pytest
import torch

from chess_tiny.data import FEATURE_KEYS, encode_board
from chess_tiny.experiments.legality_rl import (
    LegalityOracle, _load_positions, exact_legality_losses, legal_action_mask,
    legality_metrics, policy_log_probabilities, rloo_legality_losses, run_legality_rl,
)
from chess_tiny.model import TinyChess
from chess_tiny.predict import load_model


def inputs(*boards):
    return {key: torch.as_tensor(np.stack([encode_board(board)[key] for board in boards]))
            for key in FEATURE_KEYS}


def test_policy_normalizes_sources_and_each_conditioned_destination():
    torch.manual_seed(314)
    model = TinyChess()
    source, destination = policy_log_probabilities(model, inputs(chess.Board()))
    assert source.shape == (1, 64) and destination.shape == (1, 64, 64)
    torch.testing.assert_close(source.exp().sum(-1), torch.ones(1))
    torch.testing.assert_close(destination.exp().sum(-1), torch.ones(1, 64))
    torch.testing.assert_close((source[:, :, None] + destination).exp().sum((1, 2)), torch.ones(1))
    assert not torch.allclose(destination[0, chess.E2], destination[0, chess.G1])


def test_legality_and_valid_sources_depend_on_the_position():
    before = chess.Board()
    after = before.copy()
    after.push_uci("e2e4")
    white, black = legal_action_mask(before), legal_action_mask(after)
    assert white.sum() == 20
    assert white[chess.E2, chess.E4] and not black[chess.E2, chess.E4]
    assert not white[chess.E7, chess.E5] and black[chess.E7, chess.E5]
    assert not white[chess.E2, chess.E5] and not white[chess.E2, chess.E2]
    assert not torch.equal(white.any(-1), black.any(-1))
    pinned = chess.Board("4r2k/8/8/8/8/8/4R3/4K3 w - - 0 1")
    mask = legal_action_mask(pinned)
    assert not mask[chess.E2, chess.D2] and mask[chess.E2, chess.E8]


def test_variable_legal_move_counts_special_rules_and_promotion():
    castle = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert legal_action_mask(castle)[chess.E1, chess.G1]
    assert legal_action_mask(castle)[chess.E1, chess.C1]
    ep = chess.Board("7k/8/8/1pP5/8/8/8/7K w - b6 0 41")
    assert legal_action_mask(ep)[chess.C5, chess.B6]
    ep.ep_square = None
    assert not legal_action_mask(ep)[chess.C5, chess.B6]
    promotion = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    mask = legal_action_mask(promotion)
    queen_only = [move for move in promotion.legal_moves if move.promotion in (None, chess.QUEEN)]
    assert mask[chess.A7, chess.A8]
    assert mask.sum().item() == len(queen_only)
    assert mask.sum() != legal_action_mask(chess.Board()).sum()


def test_uniform_policy_has_separate_source_and_destination_losses():
    model = TinyChess()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    source, destination = policy_log_probabilities(model, inputs(chess.Board()))
    legal = legal_action_mask(chess.Board())[None]
    from_loss, to_loss = exact_legality_losses(source, destination, legal)
    # Starting position: eight pawns and two knights have moves.
    torch.testing.assert_close(from_loss, torch.tensor(1 - 10 / 64))
    # All ten sources have exactly two legal destinations in this position.
    torch.testing.assert_close(to_loss, torch.tensor(1 - 2 / 64))
    metrics = legality_metrics(source, destination, legal)
    assert metrics["legal_probability"] == pytest.approx(20 / 4096)


def test_destination_loss_ignores_invalid_sources_and_source_policy():
    legal = legal_action_mask(chess.Board())[None]
    source_logits = torch.zeros((1, 64), requires_grad=True)
    destination_logits = torch.zeros((1, 64, 64), requires_grad=True)
    source = source_logits.log_softmax(-1)
    destination = destination_logits.log_softmax(-1)
    _, to_loss = exact_legality_losses(source, destination, legal)
    to_loss.backward()
    assert source_logits.grad is None
    assert destination_logits.grad[0, chess.A1].count_nonzero() == 0
    assert destination_logits.grad[0, chess.E2, chess.E4] < 0
    assert destination_logits.grad[0, chess.E2, chess.E5] > 0
    # Redistributing policy probability among valid sources cannot change to loss.
    alternative = torch.randn(1, 64).log_softmax(-1)
    torch.testing.assert_close(to_loss, exact_legality_losses(alternative, destination.detach(), legal)[1])


def test_from_loss_does_not_charge_for_destination_errors():
    legal = legal_action_mask(chess.Board())[None]
    source_logits = torch.zeros((1, 64), requires_grad=True)
    destination_logits = torch.zeros((1, 64, 64), requires_grad=True)
    from_loss, _ = exact_legality_losses(source_logits.log_softmax(-1), destination_logits.log_softmax(-1), legal)
    from_loss.backward()
    assert destination_logits.grad is None
    assert source_logits.grad[0, chess.E2] < 0
    assert source_logits.grad[0, chess.A1] > 0  # Own rook exists, but has no legal move.
    assert source_logits.grad[0, chess.E7] > 0  # Opponent piece.


def test_raw_illegal_metric_counts_greedy_errors_before_any_filter():
    legal = legal_action_mask(chess.Board())[None]
    source = torch.full((1, 64), -100.0)
    destination = torch.full((1, 64, 64), -100.0)
    source[0, chess.E2] = 0
    destination[0, :, chess.E5] = 0  # e2e5 is illegal, despite a valid e2 source.
    metrics = legality_metrics(source.log_softmax(-1), destination.log_softmax(-1), legal)
    assert metrics["raw_illegal_rate"] == 1
    assert metrics["raw_from_illegal_rate"] == 0
    assert metrics["raw_to_illegal_rate_given_valid_from"] == 1
    destination[0, chess.E2, chess.E5] = -100
    destination[0, chess.E2, chess.E4] = 0
    metrics = legality_metrics(source.log_softmax(-1), destination.log_softmax(-1), legal)
    assert metrics["raw_illegal_rate"] == 0
    assert metrics["raw_to_illegal_rate_given_valid_from"] == 0


def test_invalid_source_is_not_counted_as_a_separate_destination_error():
    legal = legal_action_mask(chess.Board())[None]
    source = torch.full((1, 64), -100.0)
    source[0, chess.A1] = 0  # Rook cannot move from a1 in the starting position.
    destination = torch.zeros((1, 64, 64)).log_softmax(-1)
    metrics = legality_metrics(source.log_softmax(-1), destination, legal)
    assert metrics["raw_illegal_rate"] == 1
    assert metrics["raw_from_illegal_rate"] == 1
    assert metrics["valid_raw_sources"] == 0
    assert metrics["raw_to_illegal_rate_given_valid_from"] is None
    json.dumps(metrics, allow_nan=False)


def test_destination_weight_is_equal_per_source_and_per_position():
    legal = torch.zeros((2, 64, 64), dtype=torch.bool)
    legal[0, 0, :2] = True
    legal[1, 0, :2] = True
    legal[1, 1, :6] = True
    source = torch.zeros(2, 64).log_softmax(-1)
    destination = torch.zeros(2, 64, 64).log_softmax(-1)
    from_loss, to_loss = exact_legality_losses(source, destination, legal)
    torch.testing.assert_close(from_loss, torch.tensor(((1 - 1 / 64) + (1 - 2 / 64)) / 2))
    expected = ((1 - 2 / 64) + ((1 - 2 / 64) + (1 - 6 / 64)) / 2) / 2
    torch.testing.assert_close(to_loss, torch.tensor(expected))


def test_rloo_all_equal_rewards_produce_no_updates():
    source_logits = torch.zeros((1, 64), requires_grad=True)
    destination_logits = torch.zeros((1, 64, 64), requires_grad=True)
    legal = torch.ones((1, 64, 64), dtype=torch.bool)
    from_loss, to_loss, metrics = rloo_legality_losses(
        source_logits.log_softmax(-1), destination_logits.log_softmax(-1), legal, samples=8)
    (from_loss + to_loss).backward()
    assert source_logits.grad.count_nonzero() == 0
    assert destination_logits.grad.count_nonzero() == 0
    assert metrics["from_mixed_group_fraction"] == 0
    assert metrics["to_mixed_group_fraction"] == 0


def test_oracle_cache_is_bounded_and_rejects_terminal_positions():
    first = chess.Board()
    second = first.copy()
    second.push_uci("e2e4")
    oracle = LegalityOracle(inputs(first, second), capacity=1)
    masks = oracle.batch(torch.tensor([0, 1, 0]), "cpu")
    assert masks.shape == (3, 64, 64)
    assert len(oracle.cache) == 1
    torch.testing.assert_close(masks[0], masks[2])
    mate = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    with pytest.raises(ValueError, match="terminal"):
        LegalityOracle(inputs(mate)).batch(torch.tensor([0]), "cpu")


def test_future_runner_uses_positions_only_and_separate_checkpoints(tmp_path):
    positions = inputs(chess.Board())
    data_path = tmp_path / "data.npz"
    # Deliberately wrong move labels: the RL loader must not even load them.
    np.savez(data_path, **{key: value.numpy() for key, value in positions.items()},
             from_square=np.array([0]), to_square=np.array([0]),
             metadata=np.array(json.dumps({"format_version": 1, "player": "simsim314"})))
    loaded, _ = _load_positions(data_path)
    assert set(loaded) == set(FEATURE_KEYS)
    initial = tmp_path / "sft" / "last.pt"
    initial.parent.mkdir()
    model = TinyChess()
    torch.save({"model": model.state_dict(), "setup": {"config": model.config_dict(),
                "player": "simsim314", "dataset_sha256": sha256(data_path.read_bytes()).hexdigest()}}, initial)
    original = initial.read_bytes()
    args = Namespace(data=data_path, checkpoint=initial, output=tmp_path / "rl", resume=False,
                     method="exact", steps=2, batch_size=1, samples=8, lr=1e-4, seed=314,
                     threads=1, device="cpu", cache_positions=2, log_every=1,
                     checkpoint_seconds=300, from_weight=1.0, to_weight=1.0)
    run_legality_rl(args)
    assert initial.read_bytes() == original
    saved = torch.load(args.output / "last.pt", weights_only=True)
    assert saved["step"] == 2 and saved["positions_trained"] == 2
    assert saved["setup"]["training_stage"] == "legality_rl"
    assert "from_loss" in saved["metrics"] and "to_loss" in saved["metrics"]
    load_model(args.output / "last.pt")
    args.checkpoint, args.resume, args.steps = args.output / "last.pt", True, 3
    args.lr = 1e-5
    run_legality_rl(args)
    resumed = torch.load(args.output / "last.pt", weights_only=True)
    assert resumed["step"] == 3
    assert resumed["setup"]["lr"] == 1e-5
    assert all(group["lr"] == 1e-5 for group in resumed["optimizer"]["param_groups"])
    assert all(state["step"].item() == 3 for state in resumed["optimizer"]["state"].values())
    args.steps, args.lr = 4, None
    run_legality_rl(args)
    retained = torch.load(args.output / "last.pt", weights_only=True)
    assert retained["step"] == 4 and retained["setup"]["lr"] == 1e-5
    assert all(group["lr"] == 1e-5 for group in retained["optimizer"]["param_groups"])
