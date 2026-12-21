from pathlib import Path

import chess
import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")

from chess_tiny import value_delta
from chess_tiny.king_capture import compile_generator
from chess_tiny.experiments.train_material_value import best_move_scores


@pytest.fixture(scope="module")
def encode(tmp_path_factory):
    library = tmp_path_factory.mktemp("value-delta") / "value_delta.so"
    compile_generator(library, Path(value_delta.__file__).with_suffix(".c"))
    encoder = value_delta.PairEncoder(library)

    def pairs(fen, moves=(), scores=(), *, minimum_pieces=0):
        selected_encoder = value_delta.PairEncoder(library, minimum_pieces=minimum_pieces) if minimum_pieces else encoder
        before, after, targets = bytearray(), bytearray(), bytearray()
        selected_encoder.append(before, after, targets, fen, moves, scores)
        return np.frombuffer(after, dtype=np.uint8).reshape(-1, 65), np.frombuffer(targets, dtype=np.float32).reshape(-1, 3)

    return pairs


def test_standard_targets_rank_the_best_move_highest(encode):
    after, targets = encode(chess.STARTING_FEN, ("e2e4", "d2d4"), (0.74, 0.53))
    assert targets[after[:, chess.E4] == 1][0] == pytest.approx([0, 0.74, 0.26])
    assert targets[after[:, chess.D4] == 1][0] == pytest.approx([-0.21, 0.74, 0.47])
    assert (after[:, 64] == 1).all()


def test_direct_score_takes_the_best_queen_only_move_and_keeps_empty_rows_unknown():
    moves = pa.array([["a7a8q", "a7a8n", "h2h3"], [], ["a7a8n"], ["b2b4"]])
    scores = pa.array([[.77, .99, .5], [], [.9], [.41]])
    assert best_move_scores(moves, scores) == pytest.approx([.77, -1, -1, .41])
    assert best_move_scores(moves.slice(2), scores.slice(2)) == pytest.approx([-1, .41])


def test_king_capture_skip_and_immediate_loss_take_precedence(encode):
    after, targets = encode("8/8/8/4k3/4K3/8/P7/8 w - - 0 1")
    assert targets[after[:, chess.E5] == 6][0] == pytest.approx([0, 1, 0])
    assert targets[after[:, chess.D3] == 6][0] == pytest.approx([-0.99, 1, 0.99])
    assert targets[after[:, chess.A3] == 1][0] == pytest.approx([-1, 1, 1])


def test_after_estimate_is_flipped_and_binned_regression_preserves_sign(monkeypatch):
    model = value_delta.ValueEvaluator()
    monkeypatch.setattr(model, "forward", lambda _: torch.tensor([0.7, 0.4]))
    delta = model.move_delta(torch.empty(1, 65), torch.empty(1, 65))
    assert delta.item() == pytest.approx(-0.1)
    target = torch.tensor([-0.12])
    assert value_delta.delta_loss(torch.tensor([-0.12]), target) < value_delta.delta_loss(torch.tensor([0.12]), target)


def test_learning_rate_exponent_interpolates_over_the_continuation():
    result = [value_delta.value_lr_at(1e-3, 1e-5, pairs, 10_000_000, 500_000_000)
              for pairs in (10_000_000, 255_000_000, 500_000_000)]
    assert result == pytest.approx([1e-3, 1e-4, 1e-5])


def test_score_loss_distinguishes_identical_deltas():
    before = torch.tensor([[0.8]])
    after = torch.tensor([[0.3]])
    shifted_before, shifted_after = before - 0.2, after + 0.2
    torch.testing.assert_close(1 - after - before, 1 - shifted_after - shifted_before)
    assert value_delta.score_loss(before, after, before, after) == 0
    assert value_delta.score_loss(shifted_before, shifted_after, before, after).item() == pytest.approx(0.04)


@pytest.mark.parametrize("model_type", [value_delta.SignedValueEvaluator, value_delta.SharedSignedValueEvaluator,
                                        value_delta.ScalarSignedValueEvaluator])
def test_each_signed_block_predicts_value_and_receives_delta_training(model_type):
    model = model_type()
    before = torch.zeros((2, 65), dtype=torch.uint8)
    before[:, chess.A2] = 1
    after = torch.zeros_like(before)
    after[:, chess.A4] = 1
    after[:, 64] = 1

    predicted = model.move_delta(before, after)
    scalar = model_type is value_delta.ScalarSignedValueEvaluator
    assert predicted.shape == (2, 20 if scalar else 5)
    assert all(head.out_features == 16 for head in model.heads)
    torch.testing.assert_close(predicted[:, -1], 1 - model(after) - model(before))
    value_delta.delta_loss(predicted, torch.tensor([[-0.7], [-0.4]])).backward()
    assert model.encoder.token_logits.grad.abs().sum() > 0
    for head, block in zip(model.heads, model.blocks, strict=True):
        assert head.weight.grad.abs().sum() > 0
        if scalar:
            assert block.alpha.ndim == 0 and block.alpha.grad.abs() > 0
        else:
            assert block.gate.weight.grad.abs().sum() > 0
        if model.shared_board:
            assert not hasattr(block, "token_logits")
        else:
            assert block.token_logits.grad.abs().sum() > 0


def test_shared_lookup_preserves_board_values_and_piece_gradients():
    reference = value_delta.PolicyBoard()
    shared = value_delta.SharedValueBoard()
    tokens = torch.arange(16).repeat(2, 4)
    turn = torch.tensor([0, 1])
    weights = torch.arange(128).reshape_as(tokens)
    expected = reference.board_input(tokens, turn)
    board = shared.board_input(tokens, turn)
    torch.testing.assert_close(board, expected)
    (board * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(shared.token_logits.grad, reference.token_logits.grad)


def test_shuffled_shard_batches_resume_at_the_same_rows(tmp_path):
    path = tmp_path / "shard.parquet"
    pq.write_table(pa.table({"row": list(range(19))}), path, row_group_size=5)

    def rows(offset):
        return [row for batch, _ in value_delta.ordered_batches(path, 4, offset, [314, 7], ("row",))
                for row in batch["row"].to_pylist()]

    order = rows(0)
    assert order != list(range(19))
    assert sorted(order) == list(range(19))
    assert rows(8) == order[8:]


def test_piece_index_shares_even_boundaries_and_excludes_two_king_roots(tmp_path):
    fens = [chess.STARTING_FEN,
            "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w - - 0 1",
            "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1"]
    table = pa.table({"fen": fens, "id": [0, 1, 2, 3]})
    cache = tmp_path / "index.npz"

    def rows(model_index):
        return value_delta.filter_piece_rows(table, model_index=model_index, cache=cache,
                                             revision=(1, 2))["id"].to_pylist()

    assert len(value_delta.PIECE_RANGES) == 15
    assert rows(0) == [0, 1]
    assert rows(1) == [1]
    assert rows(14) == [2]


def test_capture_crossing_the_window_still_sets_the_best_score(encode):
    after, targets = encode("4k3/8/8/8/8/8/p7/R3K3 w - - 0 1", ("a1a2", "a1b1"), (0.8, 0.55),
                            minimum_pieces=4)
    assert after[:, chess.B1].tolist() == [4]
    assert targets[0] == pytest.approx([-0.25, 0.8, 0.45])


def test_piece_value_normalizes_the_summed_descriptor_before_readout():
    model = value_delta.NormalizedPieceValueEvaluator()
    positions = torch.zeros((2, 65), dtype=torch.uint8)
    positions[:, chess.A2] = 1
    positions[1, 64] = 1
    encoded = model.encode(positions)
    normalized = torch.nn.functional.layer_norm(encoded, (128,))
    expected = model.network(normalized).squeeze(-1).sigmoid()
    actual = model(positions)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert model.normalization.weight.grad.abs().sum() > 0
    assert model.embeddings.grad.abs().sum() > 0


def test_piece_binned_value_is_the_expected_value_of_ten_logits():
    model = value_delta.BinnedPieceValueEvaluator()
    positions = torch.zeros((2, 65), dtype=torch.uint8)
    positions[:, chess.A2] = 1
    positions[1, 64] = 1
    logits = model.network(model.normalization(model.encode(positions)))
    assert logits.shape == (2, 10)
    centers = torch.linspace(0, 1, 10)
    expected = (logits.softmax(dim=-1) * centers).sum(dim=-1)
    actual = model(positions)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert model.network.weight.grad.abs().sum() > 0
    assert model.normalization.weight.grad.abs().sum() > 0
