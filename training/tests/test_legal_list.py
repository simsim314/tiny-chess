import chess
import torch

from chess_tiny.data import encode_board
from chess_tiny.legal_list import (
    LegalListChess, LegalListDestination32, LegalListProbe, LegalListSource32, LegalListWide,
    destination_square_loss, given_source_destination_loss, legal_list_counts, legal_list_loss, legal_list_quality_penalties,
    recorded_destination_loss, source_square_losses,
)


def test_legal_list_metrics_count_moves_and_complete_lists():
    legal = torch.zeros(2, 64, 64, dtype=torch.bool)
    legal[0, 12, [20, 28]] = True
    legal[1, 11, [19, 27]] = True
    logits = torch.full((2, 4096), -2.0)
    logits[0, 12 * 64 + torch.tensor([20, 28])] = 2
    logits[1, 11 * 64 + torch.tensor([19, 25])] = 2
    assert legal_list_counts(logits, legal) == [3, 4, 4, 1]
    torch.testing.assert_close(legal_list_loss(torch.zeros_like(logits), legal), torch.tensor(1.0))


def test_legal_list_architecture_has_ten_residual_blocks_and_4096_outputs():
    model = LegalListChess()
    assert len(model.blocks) == 10
    assert all(block.down.in_features == 64 and block.down.out_features == 16 and block.up.out_features == 64
               for block in model.blocks)
    assert model.head[0].in_features == 64 and model.head[0].out_features == 256
    assert model.head[-1].out_features == 4096


def test_probe_loads_and_freezes_the_existing_encoder_with_four_decoder_blocks():
    baseline = LegalListChess()
    probe = LegalListProbe()
    probe.load_encoder(baseline.state_dict())
    batch = {key: torch.as_tensor(value).unsqueeze(0) for key, value in encode_board(chess.Board()).items()}
    torch.testing.assert_close(probe.encode(batch), baseline.encode(batch), rtol=0, atol=0)
    assert probe.head[0].in_features == 64 and probe.head[0].out_features == 512
    assert len(probe.head[1:-1]) == 4
    assert all(block.down.in_features == 512 and block.down.out_features == 128 for block in probe.head[1:-1])
    assert probe.head[-1].in_features == 512 and probe.head[-1].out_features == 4096
    probe(batch).square().mean().backward()
    assert all(p.grad is None for p in probe.position.parameters())
    assert all(p.grad is None for p in probe.blocks.parameters())
    assert probe.head[-1].weight.grad is not None


def test_quality_penalties_reward_precision_and_correct_the_worst_label_per_board():
    legal = torch.zeros(2, 64, 64, dtype=torch.bool)
    legal[:, 12, 28] = True
    legal_index = 12 * 64 + 28
    logits = torch.full((2, 4096), -5.0)
    logits[:, legal_index] = torch.tensor([2.0, -3.0])
    logits[0, 0] = 2.5
    logits.requires_grad_()
    precision, exact = legal_list_quality_penalties(logits, legal)
    precision_gradient, = torch.autograd.grad(precision, logits, retain_graph=True)
    exact_gradient, = torch.autograd.grad(exact, logits)
    assert precision_gradient[0, 0] > 0 and precision_gradient[0, legal_index] < 0
    assert exact_gradient[0, 0] > 0 and exact_gradient[1, legal_index] < 0
    assert exact_gradient.count_nonzero() == 2


def test_wide_legal_list_uses_32d_encoding_and_twelve_decoder_blocks_by_default():
    wide = LegalListWide()
    assert len(wide.blocks) == 10
    assert all(block.down.in_features == 32 and block.down.out_features == 8 and block.up.out_features == 32
               for block in wide.blocks)
    assert wide.head[0].in_features == 32 and wide.head[0].out_features == 1024
    assert len(wide.head[1:-1]) == wide.config_dict()["decoder_blocks"] == 12
    assert all(block.down.in_features == 1024 and block.down.out_features == 256 for block in wide.head[1:-1])
    assert wide.head[-1].in_features == 1024 and wide.head[-1].out_features == 4096
    assert all(parameter.requires_grad for parameter in wide.parameters())
    legacy = LegalListWide(encoder_width=64, encoder_bottleneck=16,
                           decoder_blocks=4, decoder_width=512, decoder_bottleneck=128)
    assert legacy.head[0].in_features == 64 and legacy.blocks[0].down.out_features == 16
    assert len(legacy.head[1:-1]) == 4 and legacy.head[-1].in_features == 512


def test_source_head_pools_all_own_squares_and_preserves_the_legality_branch():
    baseline = LegalListWide()
    model = LegalListSource32()
    model.load_state_dict(baseline.state_dict(), strict=False)
    board = chess.Board()
    batch = {key: torch.as_tensor(value).unsqueeze(0) for key, value in encode_board(board).items()}
    assert len(model.source.layers) == 14 and len(model.source.finish) == 2
    legal_logits, from_logits = model(batch)
    torch.testing.assert_close(legal_logits, baseline(batch), rtol=0, atol=0)
    assert from_logits.shape == (1, 64)
    torch.testing.assert_close(model.source_probabilities(batch), from_logits.softmax(-1))
    from_logits.square().mean().backward()
    assert all(p.grad is None for p in model.blocks.parameters())
    assert all(p.grad is None for p in model.position.parameters())

    with torch.no_grad():
        model.source.own_squares.weight.copy_(torch.arange(64)[:, None].expand(64, 32))
    # Even blocked pieces, such as the corner rooks, are included in the opening position.
    torch.testing.assert_close(model.source.own_square_features(batch), torch.full((1, 32), 7.5))
    batch["turn"].fill_(1)
    torch.testing.assert_close(model.source.own_square_features(batch), torch.full((1, 32), 55.5))


def test_source_legality_penalty_only_applies_to_an_illegal_top_square():
    legal = torch.zeros(2, 64, 64, dtype=torch.bool)
    legal[:, 12, 28] = True
    logits = torch.zeros(2, 64)
    logits[0, 12] = 2
    logits[1, 19] = 2
    logits.requires_grad_()
    classification, penalty, metrics = source_square_losses(logits, torch.tensor([12, 12]), legal)
    assert classification > 0 and penalty > 0
    assert metrics.tolist() == [0.5, 0.5]
    gradient, = torch.autograd.grad(penalty, logits)
    assert not gradient[0].any()
    assert gradient[1, 19] > 0 and gradient[1, 12] < 0


def test_destination_penalty_ignores_an_illegal_source_and_uses_its_own_legal_destinations():
    allowed = torch.zeros(3, 64, dtype=torch.bool)
    allowed[0, 28] = True
    allowed[2, 18] = True
    logits = torch.zeros(3, 64)
    logits[:, 28] = 3
    logits.requires_grad_()
    loss, wrong, eligible = destination_square_loss(logits, allowed)
    assert loss > 0 and wrong.item() == 1 and eligible.item() == 2
    gradient, = torch.autograd.grad(loss, logits)
    assert not gradient[:2].any()
    assert gradient[2, 28] > 0 and gradient[2, 18] < 0


def test_recorded_destination_loss_only_trains_on_matching_sources():
    logits = torch.zeros(2, 64, requires_grad=True)
    targets = torch.tensor([28, 19])
    loss = recorded_destination_loss(logits, targets, torch.tensor([True, False]))
    torch.testing.assert_close(loss, torch.tensor(1.0))
    gradient, = torch.autograd.grad(loss, logits)
    assert gradient[0, 28] < 0 and not gradient[1].any()
    empty = recorded_destination_loss(logits, targets, torch.tensor([False, False]))
    assert empty.item() == 0 and not torch.autograd.grad(empty, logits)[0].any()


def test_given_source_loss_uses_full_legality_without_a_recorded_destination():
    logits = torch.zeros(3, 64, requires_grad=True)
    allowed = torch.zeros_like(logits, dtype=torch.bool)
    allowed[0, 0] = True
    allowed[1, 12] = True
    result = given_source_destination_loss(logits, allowed, torch.tensor([0, 255, 1]),
                                           {"recorded": 0.5, "legality": 0.5})
    loss, wrong, eligible, labelled, correct, _, _ = result
    torch.testing.assert_close(loss, torch.tensor(0.75))
    assert (wrong.item(), eligible.item(), labelled.item(), correct.item()) == (1, 2, 1, 1)
    gradient, = torch.autograd.grad(loss, logits)
    assert gradient[0, 0] < 0 and gradient[1, 12] < 0 and not gradient[2].any()


def test_destination_weights_the_fresh_piece_square_vectors_by_source_probabilities():
    model = LegalListDestination32()
    model.destination_blocks = torch.nn.Identity()
    board = chess.Board()
    batch = {key: torch.as_tensor(value).unsqueeze(0) for key, value in encode_board(board).items()}
    source = torch.zeros(1, 32)
    logits = torch.full((1, 64), -torch.inf)
    logits[0, chess.E2] = 0
    logits[0, chess.G1] = torch.log(torch.tensor(2.0))
    selected = logits.argmax(-1)
    position, cells = model.destination_position.forward_with_cells(batch)
    expected = position + cells[:, chess.E2] / 3 + 2 * cells[:, chess.G1] / 3
    logits.requires_grad_()
    features = model.destination_features(source, logits, batch, selected)
    torch.testing.assert_close(features, expected)
    torch.testing.assert_close(model.destination_features(source, logits, batch, torch.tensor([chess.E2])), expected)
    assert torch.autograd.grad(features.square().sum(), logits)[0].abs().sum() > 0
