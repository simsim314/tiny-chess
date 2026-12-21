from fractions import Fraction
import math

import chess
import numpy as np
import pytest
import torch

from chess_tiny.data import encode_board
from chess_tiny.experiments.deep_loss import (
    HARMONIC_SUM, deeply_supervised_loss, exit_weights, loss_metrics, normalized_set_loss,
)
from chess_tiny.deep_model import DeepChess, DeepModelConfig, attend_board
from chess_tiny.experiments.legality_rl import legal_action_mask
from chess_tiny.model import ModelConfig, TinyChess


def batch_for(board=None):
    board = board or chess.Board()
    batch = {key: torch.as_tensor(np.asarray(value)).unsqueeze(0) for key, value in encode_board(board).items()}
    batch.update(from_square=torch.tensor([chess.E2]), to_square=torch.tensor([chess.E4]))
    return batch


def test_exact_36_block_schedule_and_parameter_count():
    model = DeepChess()
    depth, seen, handles = [0], [], []
    for block in model.blocks:
        handles.append(block.register_forward_hook(lambda *_: depth.__setitem__(0, depth[0] + 1)))
    for head in model.from_heads:
        handles.append(head.register_forward_hook(lambda *_: seen.append(("from", depth[0]))))
    for head in model.to_heads:
        handles.append(head.register_forward_hook(lambda *_: seen.append(("to", depth[0]))))
    try:
        exits = model.forward_exits(batch_for())
    finally:
        for handle in handles:
            handle.remove()
    assert depth[0] == 36
    assert seen == [(kind, layer) for source, target in model.schedule for kind, layer in (("from", source), ("to", target))]
    assert model.schedule[-1] == (32, 36)
    assert len(exits) == 4
    assert all(value.shape == (1, 8) for stage in exits for value in stage.values())
    assert sum(parameter.numel() for parameter in model.parameters()) == 204640
    with pytest.raises(ValueError, match="36 residual"):
        DeepChess(DeepModelConfig(blocks=64))


def test_position_encoding_matches_the_original_scheme_at_width_16():
    legacy = TinyChess(ModelConfig(width=16, bottleneck=4, blocks=0, destination_blocks=0))
    model = DeepChess()
    model.position.load_state_dict({key: value for key, value in legacy.state_dict().items()
                                    if key in model.position.state_dict()})
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 25 100")
    batch = batch_for(board)
    torch.testing.assert_close(model.position(batch), legacy.position_embedding(batch), rtol=0, atol=0)


@pytest.mark.parametrize("depth,square", [(32, chess.E2), (28, chess.D2)])
def test_independent_board_feedback_reaches_the_final_destination(depth, square):
    model = DeepChess()
    batch = batch_for()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        # White pawn, white to move. The only nonzero vector is this exact cell.
        token = square + 1
        model.board_feedbacks[str(depth)].weight[token, 0] = 64
        model.to_heads[-1].file.weight[0, 0] = 1
    output = model(batch)
    # Uniform file/rank probabilities give each square 1/64, not 1/8.
    torch.testing.assert_close(output["to_file"][0], torch.tensor([1., 0., 0., 0., 0., 0., 0., 0.]))
    batch["pieces"][0, square] = 0
    torch.testing.assert_close(model(batch)["to_file"], torch.zeros(1, 8))


def test_board_attention_matches_explicit_sum_and_has_probability_gradients():
    torch.manual_seed(313)
    files = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    ranks = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    cells = torch.randn(2, 64, 16, dtype=torch.float64, requires_grad=True)
    expected = sum(files.softmax(-1)[:, square % 8, None] * ranks.softmax(-1)[:, square // 8, None]
                   * cells[:, square] for square in range(64))
    actual = attend_board(files, ranks, cells)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual.square().sum().backward()
    assert all(tensor.grad is not None and tensor.grad.abs().sum() > 0 for tensor in (files, ranks, cells))


def test_each_feedback_depth_has_an_independent_piece_square_turn_table():
    model = DeepChess()
    assert set(model.board_feedbacks) == {"8", "12", "16", "20", "24", "28", "32"}
    parameters = [model.position.piece_square_turn.weight] + [table.weight for table in model.board_feedbacks.values()]
    assert len({parameter.data_ptr() for parameter in parameters}) == 8
    assert all(parameter.shape == (1537, 16) for parameter in parameters)
    assert all(head.file_vectors is None and head.rank_vectors is None
               for head in list(model.from_heads) + list(model.to_heads))


def test_exact_harmonic_and_family_weight_budgets():
    assert HARMONIC_SUM == Fraction(13, 12)
    prediction, legality = exit_weights(dtype=torch.float64)
    torch.testing.assert_close(prediction.sum(), torch.tensor(1., dtype=torch.float64))
    torch.testing.assert_close(legality.sum(), torch.tensor(4., dtype=torch.float64))
    torch.testing.assert_close(prediction[-1], 10 * prediction[:-1].sum())
    assert (prediction > 0).all()
    torch.testing.assert_close(legality[-1], 2 * legality[:-1].sum())
    torch.testing.assert_close(legality[-2], 2 * legality[0])


def test_set_loss_same_scale_for_single_targets_and_variable_legal_sets():
    logp = torch.full((4, 64), -math.log(64), dtype=torch.float64)
    mask = torch.zeros_like(logp, dtype=torch.bool)
    for row, count in enumerate((1, 2, 10, 40)):
        mask[row, :count] = True
    torch.testing.assert_close(normalized_set_loss(logp, mask), torch.ones(4, dtype=torch.float64))
    concentrated = logp.clone()
    for row in range(4):
        concentrated[row].fill_(-1000)
        concentrated[row, 0] = 0
    torch.testing.assert_close(normalized_set_loss(concentrated.log_softmax(-1), mask), torch.zeros(4, dtype=torch.float64))
    with pytest.raises(ValueError, match="at least one"):
        normalized_set_loss(logp, torch.zeros_like(mask))
    torch.testing.assert_close(normalized_set_loss(logp, torch.ones_like(mask)), torch.zeros(4, dtype=torch.float64))


def test_wrong_saturated_predictions_have_finite_loss_and_gradient():
    logits = torch.full((1, 64), -1000., requires_grad=True)
    with torch.no_grad():
        logits[0, 0] = 0
    acceptable = torch.zeros_like(logits, dtype=torch.bool)
    acceptable[0, 1] = True
    loss = normalized_set_loss(logits.log_softmax(-1), acceptable).sum()
    loss.backward()
    assert torch.isfinite(loss) and loss > 1
    assert logits.grad[0, 1] < -0.2


def test_uniform_model_combined_loss_is_five_and_mass_is_unfiltered():
    model = DeepChess()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    loss, details = deeply_supervised_loss(model.forward_exits(batch_for()), batch_for(), legal_action_mask(chess.Board())[None])
    torch.testing.assert_close(loss, torch.tensor(5.))
    metrics = loss_metrics(details)
    assert metrics["prediction_loss"] == pytest.approx(1)
    assert metrics["legality_loss"] == pytest.approx(4)
    assert metrics["illegal_probability_mass"] == pytest.approx(1 - 20 / 4096)
    assert "exits" not in metrics


def test_gradients_reach_all_heads_and_probability_feedback_tables():
    torch.manual_seed(314)
    model = DeepChess()
    loss, _ = deeply_supervised_loss(model.forward_exits(batch_for()), batch_for(), legal_action_mask(chess.Board())[None])
    loss.backward()
    for head in list(model.from_heads) + list(model.to_heads):
        assert head.file.weight.grad is not None and head.file.weight.grad.abs().sum() > 0
        assert head.rank.bias.grad is not None and head.rank.bias.grad.abs().sum() > 0
        if head.file_vectors is not None:
            assert head.file_vectors.grad is not None and head.file_vectors.grad.abs().sum() > 0
    for table in model.board_feedbacks.values():
        assert table.weight.grad is not None and table.weight.grad.abs().sum() > 0
        assert table.weight.grad[0].count_nonzero() == 0
    assert model.blocks[0].down.weight.grad.abs().sum() > 0
    assert model.blocks[-1].down.weight.grad.abs().sum() > 0


def test_auxiliary_errors_change_combined_loss_but_not_output_metrics():
    batch, legal = batch_for(), legal_action_mask(chess.Board())[None]
    exits = [{key: torch.zeros(1, 8) for key in ("from_file", "from_rank", "to_file", "to_rank")} for _ in range(4)]
    for key, target in (("from_file", 4), ("from_rank", 1), ("to_file", 4), ("to_rank", 3)):
        exits[-1][key].fill_(-100)
        exits[-1][key][0, target] = 0
    first_loss, first = deeply_supervised_loss(exits, batch, legal)
    for key in exits[0]:
        exits[0][key].fill_(-100)
        exits[0][key][0, 0] = 0
    second_loss, second = deeply_supervised_loss(exits, batch, legal)
    assert second_loss > first_loss
    assert second["prediction_loss"] > first["prediction_loss"]
    assert all(stage["prediction_loss"] > 0 for stage in second["exits"][:-1])
    one, two = loss_metrics(first), loss_metrics(second)
    assert one["training"]["move_accuracy"] == two["training"]["move_accuracy"] == 1
    assert one["illegal_probability_mass"] == two["illegal_probability_mass"] == 0


def test_short_optimization_improves_the_combined_objective():
    torch.manual_seed(314)
    model = DeepChess()
    batch, legal = batch_for(), legal_action_mask(chess.Board())[None]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    first = deeply_supervised_loss(model.forward_exits(batch), batch, legal)[0].item()
    for _ in range(30):
        optimizer.zero_grad()
        loss, _ = deeply_supervised_loss(model.forward_exits(batch), batch, legal)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
    assert loss.item() < first * 0.7


def test_vectorized_sparse_loss_matches_dense_reference_and_gradients():
    from chess_tiny.experiments.deep_loss import square_log_probabilities
    torch.manual_seed(821)
    size = 3
    legal = torch.zeros(size, 64, 64, dtype=torch.bool)
    legal[0, 5, [2, 8, 40]] = True
    legal[0, 20, [3, 4]] = True
    legal[1, 1, 19] = True
    legal[1, 9, :] = True
    legal[2, :, 7] = True
    batch = {"from_square": torch.tensor([5, 1, 0]), "to_square": torch.tensor([8, 19, 7])}
    keys = ("from_file", "from_rank", "to_file", "to_rank")
    exits = [{key: torch.randn(size, 8, dtype=torch.float64, requires_grad=True) for key in keys}
             for _ in range(4)]
    reference = [{key: value.detach().clone().requires_grad_() for key, value in stage.items()} for stage in exits]
    fast, _ = deeply_supervised_loss(exits, batch, legal)
    prediction_weights, legality_weights = exit_weights(dtype=torch.float64)
    dense = torch.zeros((), dtype=torch.float64)
    rows = torch.arange(size)
    for index, stage in enumerate(reference):
        source = square_log_probabilities(stage["from_file"], stage["from_rank"])
        destination = square_log_probabilities(stage["to_file"], stage["to_rank"])
        source_penalty = normalized_set_loss(source, legal.any(-1)).mean()
        conditional = []
        for row in range(size):
            valid = legal[row].any(-1)
            source_weights = source[row, valid].softmax(-1).detach()
            penalties = normalized_set_loss(destination[row].expand(int(valid.sum()), -1), legal[row, valid])
            conditional.append((source_weights * penalties).sum())
        dense = dense + legality_weights[index] * (source_penalty + torch.stack(conditional).mean()) / 2
        dense = dense - prediction_weights[index] * (source[rows, batch["from_square"]].mean() + destination[rows, batch["to_square"]].mean()) / (2 * math.log(64))
    torch.testing.assert_close(fast, dense, rtol=1e-12, atol=1e-12)
    fast.backward()
    dense.backward()
    for first, second in zip(exits, reference):
        for key in keys:
            torch.testing.assert_close(first[key].grad, second[key].grad, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("blocks", [36, 68])
def test_legacy_bin_checkpoints_remain_loadable(tmp_path, blocks):
    from chess_tiny.predict import load_model
    original = DeepChess(DeepModelConfig(blocks=blocks, feedback="bin"))
    config = original.config_dict()
    config.pop("feedback")
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"setup": {"architecture": f"deep{blocks}", "config": config}, "model": original.state_dict()}, checkpoint)
    restored = load_model(checkpoint)
    assert restored.config.feedback == "bin"
    for key, expected in original(batch_for()).items():
        torch.testing.assert_close(restored(batch_for())[key], expected, rtol=0, atol=0)


def test_top_choice_penalty_gates_destination_on_a_legal_source():
    from chess_tiny.experiments.deep_loss import top_choice_penalties

    source = torch.zeros(3, 64)
    destination = torch.zeros_like(source)
    legal = torch.zeros(3, 64, 64, dtype=torch.bool)
    legal[:, 12, 28] = True
    source[0, 0] = 1
    source[1:, 12] = 1
    destination[:2, 0] = 1
    destination[2, 28] = 1
    source.requires_grad_()
    destination.requires_grad_()
    from_loss, to_loss = top_choice_penalties(source, destination, legal, legal.any(-1), torch.arange(3),
                                              source.argmax(-1), destination.argmax(-1))
    expected = torch.tensor((1 + 1 / math.log(64)) / 3)
    torch.testing.assert_close(from_loss, expected)
    torch.testing.assert_close(to_loss, expected)
    (0.4 * from_loss + 0.2 * to_loss).backward()
    torch.testing.assert_close(source.grad[0, 0], 2 * destination.grad[1, 0])
    assert source.grad[0, 0] > 0 and source.grad[0, 12] < 0
    assert destination.grad[1, 0] > 0 and destination.grad[1, 28] < 0
    assert source.grad[1:].count_nonzero() == 0
    assert destination.grad[[0, 2]].count_nonzero() == 0


def test_intermediate_top_choices_use_their_own_predictions_and_one_tenth_weight():
    batch = {"from_square": torch.tensor([chess.E2]), "to_square": torch.tensor([chess.E4])}
    legal = torch.zeros(1, 64, 64, dtype=torch.bool)
    legal[0, chess.E2, chess.E4] = True

    def head(source, destination):
        return {key: 2 * torch.nn.functional.one_hot(torch.tensor([index]), 8).float()
                for key, index in (("from_file", source % 8), ("from_rank", source // 8),
                                   ("to_file", destination % 8), ("to_rank", destination // 8))}

    exits = [head(chess.D2, chess.D4) for _ in range(6)]
    exits.extend([head(chess.E2, chess.D4), head(chess.E2, chess.E4)])
    _, final_only = deeply_supervised_loss(exits, batch, legal, final_legality_weight=0.2, top_choice_only=True)
    loss, all_pairs = deeply_supervised_loss(exits, batch, legal, final_legality_weight=0.2,
                                             intermediate_legality_weight=0.02, top_choice_only=True)
    assert final_only["legality_loss"] == 0
    expected = torch.tensor((6 * 0.04 + 0.02) * (1 + 2 / math.log(64)))
    torch.testing.assert_close(all_pairs["legality_loss"], expected)
    torch.testing.assert_close(loss, final_only["prediction_loss"] + expected)
    assert all_pairs["exits"][-1]["raw_illegal_rate"] == 0


def test_illegal_destination_gives_gradient_to_all_legal_alternatives():
    from chess_tiny.experiments.deep_loss import top_choice_penalties

    legal = torch.zeros(1, 64, 64, dtype=torch.bool)
    legal[0, chess.E2, [chess.E3, chess.E4]] = True
    source, destination = torch.zeros(1, 64), torch.zeros(1, 64)
    source[0, chess.E2] = 1
    destination[0, chess.D4] = 3
    destination[0, chess.E4] = 1
    destination.requires_grad_()
    source_penalty, destination_penalty = top_choice_penalties(
        source, destination, legal, legal.any(-1), torch.arange(1), source.argmax(-1), destination.argmax(-1))
    assert source_penalty == 0
    expected = 1 + (3 - math.log((1 + math.e) / 2)) / math.log(64)
    torch.testing.assert_close(destination_penalty, torch.tensor(expected))
    destination_penalty.backward()
    assert destination.grad[0, chess.D4] > 0
    assert destination.grad[0, chess.E4] < destination.grad[0, chess.E3] < 0
    assert destination.grad[0, chess.F4] == 0


def test_auxiliary_heads_train_shared_embeddings_without_changing_prediction_outputs():
    from chess_tiny.auxiliary_legality import AuxiliaryLegality
    from chess_tiny.deep_model import training_model_config

    model = DeepChess(training_model_config("deep68-wide"))
    heads = AuxiliaryLegality(64, 16)
    torch.testing.assert_close(heads.embedding_weights, torch.tensor([.4] + [.04] * 15))
    assert all(head[0].in_features == 64 and head[0].out_features == head[-1].in_features == 256 for head in heads.heads)
    batch = batch_for()
    exits, embeddings = model.forward_exits(batch, return_board_embeddings=True)
    assert len(embeddings) == 16
    assert all(embedding.shape == (1, 64) for embedding in embeddings)
    for name, expected in model(batch).items():
        torch.testing.assert_close(exits[-1][name], expected, rtol=0, atol=0)

    loss = heads(embeddings, legal_action_mask(chess.Board())[None])
    assert torch.isfinite(loss)
    loss.backward()
    assert model.position.piece_square_turn.weight.grad.abs().sum() > 0
    assert all(table.weight.grad.abs().sum() > 0 for table in model.board_feedbacks.values())
    assert all(parameter.grad is None for parameter in model.blocks.parameters())
    assert all(parameter.grad is None for parameter in model.from_heads.parameters())
    assert all(head[-1].out_features == 4096 and head[-1].weight.grad.abs().sum() > 0 for head in heads.heads)


def test_board_feedback_adds_half_the_same_tables_pooled_encoding():
    model = DeepChess(DeepModelConfig(board_pool_weight=0.5))
    batch = batch_for()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.board_feedbacks["32"].weight[chess.E2 + 1, 0] = 64
        model.to_heads[-1].file.weight[0, 0] = 1
        exits, embeddings = model.forward_exits(batch, return_board_embeddings=True)
    # Starting position has 32 pieces, 4 rights, turn and both clocks.
    torch.testing.assert_close(embeddings[-1][0, 0], torch.tensor(64 / 39))
    torch.testing.assert_close(exits[-1]["to_file"][0, 0], torch.tensor(1 + 0.5 * 64 / 39))
    torch.testing.assert_close(model(batch)["to_file"], exits[-1]["to_file"], rtol=0, atol=0)
