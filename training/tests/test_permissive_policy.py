from pathlib import Path

import chess
import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")

from chess_tiny.data import encode_board
from chess_tiny.king_capture import KingCapture, compile_generator
from chess_tiny.permissive_policy import (AuxiliaryPolicy, ExtendedPolicy, GeneratedPositions, OneHotPolicy, PermissivePolicy, PositionInput,
                                          auxiliary_loss_and_metrics, cap_auxiliary_batch, compare_ema_weights, cosine_auxiliary_lr,
                                          extended_loss_and_metrics, linear_auxiliary_lr, log_auxiliary_lr, loss_and_metrics,
                                          one_hot_auxiliary_weight, one_hot_loss_and_metrics, pull_hybrid_destination,
                                          replacement_head, rolling_ema_comparison,
                                          source_side_lr, uniform_source_probability_at,
                                          replacement_loss_and_metrics, restore_policy, resume_mixed_cursor,
                                          sample_legal_source, shuffled_order, weight_average_holdout_inputs)


@pytest.fixture(scope="module")
def codec(tmp_path_factory):
    target = tmp_path_factory.mktemp("permissive") / "engine.so"
    source = Path(__file__).resolve().parents[1] / "chess_tiny" / "permissive_policy.c"
    compile_generator(target, source)
    return PositionInput(target), KingCapture(target)


def has_move(masks, source, target):
    return bool((int(masks[0, chess.parse_square(source)]) >> chess.parse_square(target)) & 1)


@pytest.mark.parametrize(("fen", "count"), [
    (chess.STARTING_FEN, 20),
    ("4k3/8/8/8/8/RB6/P7/4K3 w - - 0 1", None),
    ("8/8/8/4k3/4K3/8/P7/8 w - - 0 1", None),
])
def test_training_lists_match_king_capture_engine(codec, fen, count):
    reader, engine = codec
    _, _, masks = reader.fens(pa.array([fen]))
    expected = set(engine.moves(engine.parse(fen)))
    moves = {source * 64 + target for source, mask in enumerate(masks[0]) for target in range(64)
             if (int(mask) >> target) & 1}
    assert moves == expected
    if count is not None:
        assert len(moves) == count
    position = chess.Board(fen)
    assert all(position.color_at(move & 63) != position.turn for move in moves)


def test_holdout_rebuilds_masks_from_friendly_capture_cache(codec, tmp_path, monkeypatch):
    reader, _ = codec
    cache = tmp_path / "fixed-holdout.pt"
    shards = ["startpos.parquet"]
    fens = pa.array([chess.STARTING_FEN])
    legacy = tuple(torch.from_numpy(field) for field in reader.fens(fens))
    legacy[2][0, chess.H1] |= 1 << chess.H2
    torch.save({"shards": shards, "inputs": legacy}, cache)
    monkeypatch.setattr("chess_tiny.permissive_policy.read_positions", lambda _: fens)

    rebuilt = weight_average_holdout_inputs(cache, shards, 1, reader, 314)

    assert not has_move(rebuilt[2], "h1", "h2")
    assert has_move(rebuilt[2], "h2", "h3")
    monkeypatch.setattr("chess_tiny.permissive_policy.read_positions", lambda _: pytest.fail("Cache was rebuilt again."))
    torch.testing.assert_close(weight_average_holdout_inputs(cache, shards, 1, reader, 314), rebuilt)


def test_input_tokens_match_personal_features_and_signed_embeddings(codec):
    reader, _ = codec
    fen = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1"
    tokens, turn, masks = reader.fens(pa.array([fen]))
    source, target = chess.E5, chess.D6
    personal = {key: np.expand_dims(value, 0) for key, value in encode_board(chess.Board(fen)).items()}
    personal.update(from_square=np.array([source]), to_square=np.array([target]))
    (own_tokens, own_turn, own_masks), _, _ = reader.personal(personal, np.array([0]))
    np.testing.assert_array_equal(tokens, own_tokens)
    np.testing.assert_array_equal(turn, own_turn)
    np.testing.assert_array_equal(masks, own_masks)
    assert tuple(tokens[0, [chess.D6, chess.A1, chess.H1, chess.A8, chess.H8]]) == (13, 14, 14, 15, 15)

    model = PermissivePolicy()
    example = torch.from_numpy(tokens)
    white = model.board_input(example, torch.tensor([0]))
    black = model.board_input(example, torch.tensor([1]))
    torch.testing.assert_close(white, -black)
    assert white[0, chess.B1].item() == 0
    assert torch.all(white[0, example[0] > 0] > 0)


def test_destinations_only_receive_sources_with_moves(codec, monkeypatch):
    reader, _ = codec
    fens = pa.array(["4k3/8/8/8/8/P7/P7/4K3 w - - 0 1"] * 32)
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(fens))
    model = PermissivePolicy()
    with torch.no_grad():
        model.source_head.bias[chess.A2] = 20  # Owned pawn without a move.
    sampled = []
    original = model.destination

    def capture(hidden, board, source):
        torch.testing.assert_close(source, torch.nn.functional.one_hot(source.argmax(1), 64).float())
        sampled.append(source.argmax(1))
        return original(hidden, board, source)

    monkeypatch.setattr(model, "destination", capture)
    loss, stats = loss_and_metrics(model, inputs, torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    assert stats[4].item() == 32
    assert torch.all(inputs[2].gather(1, sampled[0][:, None]) != 0)
    loss.backward()
    assert torch.isfinite(loss)


def test_destination_legality_reaches_source_head(codec):
    reader, _ = codec
    fens = pa.array([chess.STARTING_FEN] * 16)
    tokens, turns, moves = (torch.from_numpy(value) for value in reader.fens(fens))
    model = PermissivePolicy()
    hidden, board, logits = model(tokens, turns)
    mask = moves != 0
    source, choice = sample_legal_source(logits.masked_fill(~mask, -torch.inf))
    targets = model.targets(moves, source)
    destination = model.destination(hidden, board, choice)
    loss = (destination.logsumexp(1) - destination.masked_fill(~targets, -torch.inf).logsumexp(1)).mean()
    gradients, = torch.autograd.grad(loss, logits)
    assert torch.isfinite(gradients).all()
    assert gradients[mask].abs().sum().item() > 0
    assert torch.count_nonzero(gradients[~mask]).item() == 0


def test_zero_imitation_weight_excludes_recorded_moves_from_gradients(codec):
    reader, _ = codec
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(pa.array([chess.STARTING_FEN] * 8)))
    model = PermissivePolicy()

    def measure(source, target):
        torch.manual_seed(314)
        loss, stats = loss_and_metrics(model, inputs, torch.tensor([source]), torch.tensor([target]),
                                       imitation_weight=0)
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        assert stats[3].item() == 0
        torch.testing.assert_close(stats[0], stats[1] + stats[2])
        return loss, gradients

    first, first_gradients = measure(chess.E2, chess.E4)
    second, second_gradients = measure(chess.D2, chess.D4)
    torch.testing.assert_close(first, second)
    for left, right in zip(first_gradients, second_gradients, strict=True):
        torch.testing.assert_close(left, right)


def test_auxiliary_heads_use_exact_taps_and_leave_backbone_frozen(codec, monkeypatch):
    reader, _ = codec
    blocked_pawn = "4k3/8/8/8/8/P7/P3P3/4K3 w - - 0 1"
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(pa.array([blocked_pawn] * 8)))
    backbone = PermissivePolicy()
    model = AuxiliaryPolicy(backbone)
    activations = {}
    source_hook = backbone.blocks[7].register_forward_hook(lambda _, args, out: activations.update(source=out))
    dest_hook = backbone.destination_blocks[0].register_forward_hook(lambda _, args, out: activations.update(dest=out))

    def select_e2(logits):
        assert logits[:, chess.E2].isfinite().all()
        source = torch.full((len(logits),), chess.E2)
        return source, torch.nn.functional.one_hot(source, 64).float()

    monkeypatch.setattr("chess_tiny.permissive_policy.sample_legal_source", select_e2)
    early, late, _, _, targets, *_ = model.features(*inputs)
    assert early is activations["source"] and late is activations["dest"]
    assert targets[:, chess.E4].all() and not targets[:, chess.E1].any()
    source_hook.remove()
    dest_hook.remove()

    original = {name: value.detach().clone() for name, value in backbone.named_parameters()}
    empty = torch.empty(0, dtype=torch.long)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.001)
    loss, stats = auxiliary_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0)
    torch.testing.assert_close(stats[0], stats[1] + stats[2])
    loss.backward()
    optimizer.step()
    for name, parameter in backbone.named_parameters():
        assert not parameter.requires_grad and parameter.grad is None
        torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)
    assert model.source_head[-1].weight.grad.abs().sum() > 0
    assert model.destination_head[-1].weight.grad.abs().sum() > 0


def test_joint_legality_trains_original_heads_and_late_blocks(codec):
    reader, _ = codec
    fen = "4k3/8/8/8/8/P7/P3P3/4K3 w - - 0 1"
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(pa.array([fen] * 8)))
    model = AuxiliaryPolicy(PermissivePolicy(), train_backbone=True)
    empty = torch.empty(0, dtype=torch.long)
    loss, stats = auxiliary_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0, auxiliary_weight=0.1)
    torch.testing.assert_close(stats[0], 0.1 * (stats[1] + stats[2]) + stats[7] + stats[8])
    loss.backward()
    for parameter in (model.source_head[-1].weight, model.destination_head[-1].weight,
                      model.backbone.source_head.weight, model.backbone.destination_head.weight,
                      model.backbone.destination_blocks[-1].expand.weight):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


def test_extension_weight_and_backbone_warmup(codec):
    reader, _ = codec
    fen = "4k3/8/8/8/8/P7/P3P3/4K3 w - - 0 1"
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(pa.array([fen] * 8)))
    model = ExtendedPolicy(PermissivePolicy())
    assert len(model.extension.source_blocks) == len(model.extension.destination_blocks) == 4
    groups = model.optimizer_groups(0.0001, 0.00001, 0.001)
    assert [group["lr"] for group in groups] == [0.0001, 0.00001, 0.001]
    assert len({id(p) for group in groups for p in group["params"]}) == len(list(model.parameters()))
    empty = torch.empty(0, dtype=torch.long)
    loss, stats = extended_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0, auxiliary_weight=0.1)
    torch.testing.assert_close(stats[0], stats[7] + stats[8] + 0.1 * (stats[1] + stats[2] + stats[11]))
    loss.backward()
    assert model.extension.source_head.weight.grad.abs().sum() > 0
    assert model.extension.destination_head.weight.grad.abs().sum() > 0
    assert model.extension.source_auxiliary[-1].weight.grad.abs().sum() > 0
    assert model.extension.destination_auxiliary[-1].weight.grad.abs().sum() > 0
    assert model.source_head[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in model.backbone.parameters())

    model.zero_grad(set_to_none=True)
    model.set_backbone_trainable(True)
    loss, _ = extended_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0, auxiliary_weight=0.1)
    loss.backward()
    assert model.backbone.source_head.weight.grad.abs().sum() > 0
    assert model.backbone.destination_blocks[-1].expand.weight.grad.abs().sum() > 0


def test_extension_can_train_only_second_stage_outputs(codec):
    reader, _ = codec
    fen = "4k3/8/8/8/8/P7/P3P3/4K3 w - - 0 1"
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(pa.array([fen] * 8)))
    model = ExtendedPolicy(PermissivePolicy())
    model.set_backbone_trainable(True)
    empty = torch.empty(0, dtype=torch.long)
    loss, stats = extended_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0,
                                            auxiliary_weight=0, previous_policy_weight=0)
    torch.testing.assert_close(stats[0], stats[7] + stats[8])
    assert stats[11].item() == 0
    loss.backward()
    for head in (model.source_head, model.destination_head, model.backbone.destination_head,
                 model.extension.source_auxiliary, model.extension.destination_auxiliary):
        assert all(p.grad is None for p in head.parameters())
    assert model.extension.source_head.weight.grad.abs().sum() > 0
    assert model.extension.destination_head.weight.grad.abs().sum() > 0
    assert model.backbone.destination_blocks[-1].expand.weight.grad.abs().sum() > 0


def test_only_replacement_destination_trains_on_bounded_cosine_schedule(codec):
    reader, _ = codec
    fen = "4k3/8/8/8/8/P7/P3P3/4K3 w - - 0 1"
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(pa.array([fen] * 8)))
    model = ExtendedPolicy(PermissivePolicy()).requires_grad_(False)
    model.extension.destination_auxiliary = replacement_head()
    assert [layer.out_features for layer in model.extension.destination_auxiliary if isinstance(layer, torch.nn.Linear)] == [128, 256, 512, 1024, 512, 256, 64]
    empty = torch.empty(0, dtype=torch.long)
    loss, stats = replacement_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0)
    loss.backward()
    torch.testing.assert_close(stats[0], stats[2])
    assert all((p.grad is not None) == p.requires_grad for p in model.parameters())
    assert model.extension.source_auxiliary[-1].weight.grad is None
    assert model.extension.destination_auxiliary[-1].weight.grad.abs().sum() > 0
    assert cosine_auxiliary_lr(0.001, 0, 20_000_000) == 0.001
    assert cosine_auxiliary_lr(0.001, 10_000_000, 20_000_000) == 0.0005
    assert cosine_auxiliary_lr(0.001, 20_000_000, 20_000_000) == 0
    assert cosine_auxiliary_lr(0.0001, 0, 100_000_000, 0.00001) == pytest.approx(0.0001)
    assert cosine_auxiliary_lr(0.0001, 50_000_000, 100_000_000, 0.00001) == pytest.approx(0.000055)
    assert cosine_auxiliary_lr(0.0001, 100_000_000, 100_000_000, 0.00001) == 0.00001
    assert linear_auxiliary_lr(0.001, 0, 400_000_000, 0.00001) == 0.001
    assert linear_auxiliary_lr(0.001, 100_000_000, 400_000_000, 0.00001) == pytest.approx(0.0007525)
    assert linear_auxiliary_lr(0.001, 400_000_000, 400_000_000, 0.00001) == 0.00001
    assert log_auxiliary_lr(0.001, 0, 400_000_000, 0.00001) == 0.001
    assert log_auxiliary_lr(0.001, 200_000_000, 400_000_000, 0.00001) == pytest.approx(0.0001)
    assert log_auxiliary_lr(0.001, 400_000_000, 400_000_000, 0.00001) == 0.00001
    assert cap_auxiliary_batch(1844, 102, 102, 1280) == (1152, 64, 64)
    assert cap_auxiliary_batch(1844, 102, 102, 1) == (1, 0, 0)


@pytest.mark.parametrize("source_skip", [False, True])
def test_replacement_skips_preserve_old_predictions_and_train(source_skip):
    original = replacement_head()
    head = replacement_head(board_skip=True, source_skip=source_skip)
    gains = {"board_gains": torch.zeros(8)}
    if source_skip:
        gains["source_gains"] = torch.zeros(6)
    head.load_state_dict({**original.state_dict(), **gains})
    hidden = torch.randn(4, 64)
    board = torch.randn_like(hidden)
    source = torch.nn.functional.one_hot(torch.tensor([0, 7, 18, 63]), num_classes=64).float()
    assert torch.equal(head(hidden, board, source), original(hidden))
    head(hidden, board, source).square().sum().backward()
    assert (head.board_gains.grad.abs() > 0).all()
    if source_skip:
        assert (head.source_gains.grad.abs() > 0).all()

    with torch.no_grad():
        head.board_gains.fill_(0.2)
        if source_skip:
            head.source_gains.fill_(0.3)
        expected = hidden + 0.2 * board
        for layer in original:
            expected = layer(expected)
            if isinstance(layer, torch.nn.SiLU):
                expected[:, :64] += 0.2 * board
                if source_skip:
                    expected[:, 64:128] += 0.3 * source
        torch.testing.assert_close(head(hidden, board, source), expected + 0.2 * board)


@pytest.mark.parametrize(("positions", "expected"), [
    (0, 1.0), (100_000_000, 1.0), (150_000_000, 0.55), (200_000_000, 0.1), (400_000_000, 0.1),
])
def test_one_hot_auxiliary_weight(positions, expected):
    assert one_hot_auxiliary_weight(1.0, positions) == pytest.approx(expected)


def test_one_hot_policy_measures_blocked_source_and_conditions_on_legal_source(codec, monkeypatch):
    reader, _ = codec
    fens = pa.array(["4k3/8/8/8/8/P7/P3P3/4K3 w - - 0 1"] * 4)
    tokens, turn, masks = (torch.from_numpy(value) for value in reader.fens(fens))
    model = OneHotPolicy()
    with torch.no_grad():
        model.source_head.bias[chess.A2] = 20
    conditions = []
    original = model.destination_features

    def capture(hidden, board, choice):
        indices = choice.argmax(1)
        expected = torch.nn.functional.one_hot(indices, num_classes=64).to(choice.dtype)
        torch.testing.assert_close(choice, expected, atol=0, rtol=0)
        conditions.append(indices)
        return original(hidden, board, choice)

    monkeypatch.setattr(model, "destination_features", capture)
    assert len(model.source_blocks) == len(model.destination_blocks) == 8
    assert len(model.source_auxiliary.board_gains) == 7
    assert len(model.destination_auxiliary.source_gains) == 5
    loss, stats = one_hot_loss_and_metrics(model, (tokens, turn, masks), torch.tensor([chess.E2]),
                                         torch.tensor([chess.E4]), imitation_weight=1, auxiliary_weight=0.1)
    assert stats[9].item() == len(tokens)
    assert torch.all(masks.gather(1, conditions[0][:, None]) != 0)
    assert conditions[1].item() == chess.E2
    assert stats[3].item() > 0
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_ema_probe_uses_shared_randomness_without_advancing_training_rng(codec):
    reader, _ = codec
    inputs = tuple(torch.from_numpy(field) for field in reader.fens(pa.array([chess.STARTING_FEN] * 4)))
    model = OneHotPolicy()
    rng = torch.get_rng_state()
    result = compare_ema_weights(model, model, inputs, batch_size=2, seed=314, auxiliary_weight=0.1)
    assert result["positions"] == 4
    assert result["live"] == result["ema"]
    torch.testing.assert_close(torch.get_rng_state(), rng)


def test_rolling_ema_comparison_reports_latest_and_weights_by_sample_size():
    first = {"loss": 0.2, "illegal_source": 0.003, "illegal_destination": 0.001}
    second = {"loss": 0.4, "illegal_source": 0.001, "illegal_destination": 0.005}
    checks = [{"positions": 10, "ema": first, "live": second},
              {"positions": 30, "ema": second, "live": first}]
    result = rolling_ema_comparison(checks)
    assert result["positions"] == 40
    assert result["latest"] == checks[-1]
    assert result["ema"]["illegal_source"] == pytest.approx(0.0015)
    assert result["live"]["illegal_destination"] == pytest.approx(0.002)


@pytest.mark.parametrize("include_source", [False, True])
def test_ensemble_starts_from_equal_heads_and_trains_each_branch(codec, include_source):
    reader, _ = codec
    inputs = tuple(torch.from_numpy(field) for field in reader.fens(pa.array([chess.STARTING_FEN] * 4)))
    model = OneHotPolicy()
    empty = torch.empty(0, dtype=torch.long)
    generator = torch.Generator()
    base_loss, _ = one_hot_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0,
                                          auxiliary_weight=0.1, generator=generator.manual_seed(314))
    model.add_destination_branches()
    if include_source:
        model.add_source_branches()
    loss, stats = one_hot_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0,
                                          auxiliary_weight=0.1, generator=generator.manual_seed(314))
    torch.testing.assert_close(loss, base_loss)
    assert len(stats) == (43 if include_source else 27)
    assert torch.all(stats[11:19] == stats[10])
    torch.testing.assert_close(stats[19:27], stats[8].expand(8))
    if include_source:
        assert torch.all(stats[27:35] == stats[9])
        torch.testing.assert_close(stats[35:43], stats[7].expand(8))
    loss.backward()
    assert all(p.grad is not None for branch in model.destination_branches for p in branch.parameters())
    assert all(p.grad is not None for branch in model.source_branches for p in branch.parameters())
    live = [(torch.tensor([float(i)]),) for i in range(7)]
    hybrid = (torch.tensor([0.0]),)
    pull_hybrid_destination(live, hybrid)
    torch.testing.assert_close(hybrid[0], torch.tensor([0.003]))


def test_source_side_warmup_preserves_the_shared_destination_input(codec, monkeypatch):
    reader, _ = codec
    tokens, turn, masks = (torch.from_numpy(field) for field in reader.fens(pa.array([chess.STARTING_FEN] * 4)))
    model = OneHotPolicy()
    with torch.no_grad():
        board = model.board_input(tokens, turn)
        _, shared = model.source_features(board)
        old_logits = model.source_head(shared)
        model.add_source_side()
        assert len(model.source_side) == 6
        assert not torch.equal(model.source_logits(shared, board), old_logits)
        assert all(block.expand.weight.count_nonzero() > 0 for block in model.source_side)
    original = model.destination_features

    def capture(hidden, board, choice):
        torch.testing.assert_close(hidden, shared, atol=0, rtol=0)
        assert torch.all(masks.gather(1, choice.argmax(1, keepdim=True)) != 0)
        return original(hidden, board, choice)

    monkeypatch.setattr(model, "destination_features", capture)
    model.set_source_side_warmup(True)
    empty = torch.empty(0, dtype=torch.long)
    loss, _ = one_hot_loss_and_metrics(model, (tokens, turn, masks), empty, empty, imitation_weight=0, auxiliary_weight=0.1)
    loss.backward()
    for name, param in model.named_parameters():
        assert (param.grad is not None) == name.startswith(("source_side.", "source_head."))
    model.set_source_side_warmup(False)
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize(("positions", "expected"), [
    (0, 1e-3), (25_000_000, 10 ** -3.5), (50_000_000, 1e-4),
    (125_000_000, 10 ** -4.5), (200_000_000, 1e-5),
])
def test_source_side_lr(positions, expected):
    assert source_side_lr(1e-3, positions, 200_000_000, 1e-5) == pytest.approx(expected)


@pytest.mark.parametrize(("positions", "expected"), [
    (0, 1e-3), (25_000_000, 1e-3), (50_000_000, 1e-3), (75_000_000, 10 ** -3.5),
    (100_000_000, 1e-4), (175_000_000, 10 ** -4.5), (250_000_000, 1e-5),
])
def test_source_only_schedule(positions, expected):
    lr = source_side_lr(1e-3, positions, 250_000_000, 1e-5,
                        imitation_positions=50_000_000, warmup_positions=100_000_000)
    assert lr == pytest.approx(expected)


def test_source_only_objective_excludes_destination_and_auxiliary(codec):
    reader, _ = codec
    fen = "4k3/8/8/8/8/P7/P3P3/4K3 w - - 0 1"
    inputs = tuple(torch.from_numpy(field) for field in reader.fens(pa.array([fen] * 4)))
    model = OneHotPolicy()
    model.add_source_side()
    recorded = torch.tensor([chess.E2])
    losses = []
    for target in (chess.E3, chess.E4):
        loss, stats = one_hot_loss_and_metrics(model, inputs, recorded, torch.tensor([target]),
                                              imitation_weight=0.1, auxiliary_weight=0.1, source_only=True)
        torch.testing.assert_close(stats[0], stats[7] + stats[3])
        assert stats[3] > 0
        losses.append(loss)
    torch.testing.assert_close(losses[0], losses[1])
    losses[0].backward()
    assert model.source_head.weight.grad is not None
    assert all(param.grad is None for head in (model.destination_head, model.destination_auxiliary, model.source_auxiliary)
               for param in head.parameters())


@pytest.mark.parametrize(("positions", "expected"), [
    (0, 0.05), (100_000_000, 0.05), (150_000_000, 0.025), (200_000_000, 0), (400_000_000, 0),
])
def test_uniform_source_taper(positions, expected):
    assert uniform_source_probability_at(positions) == pytest.approx(expected)


def test_uniform_source_sampling_ignores_logit_bias_and_masks_illegal_sources():
    logits = torch.tensor([20.0, 0.0, -20.0, -torch.inf]).repeat(2400, 1).requires_grad_()
    source, choice = sample_legal_source(logits, generator=torch.Generator().manual_seed(314), uniform_probability=1.0)
    counts = source.bincount(minlength=4)
    assert (counts[:3] - 800).abs().max() < 90
    assert counts[3] == 0
    torch.testing.assert_close(choice, torch.nn.functional.one_hot(source, 4).float(), atol=0, rtol=0)
    choice[:, 0].sum().backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_deep_one_hot_policy_uses_the_shared_fork_and_final_logit_inputs(codec):
    reader, _ = codec
    inputs = tuple(torch.from_numpy(field) for field in reader.fens(pa.array([chess.STARTING_FEN] * 4)))
    model = OneHotPolicy(deep=True)
    assert (len(model.source_blocks), len(model.source_side), len(model.destination_blocks)) == (16, 12, 16)
    observed = {}

    def output(name):
        def capture(_module, _args, value):
            observed[name] = value
        return capture

    def input_at(name):
        def capture(_module, args):
            observed[name] = args
        return capture

    model.source_blocks[-1].register_forward_hook(output("block16"))
    model.source_side[-1].register_forward_hook(output("private_source"))
    model.destination_blocks[-1].register_forward_hook(output("block32"))
    model.source_head.register_forward_pre_hook(input_at("source_logits"))
    model.destination_head.register_forward_pre_hook(input_at("destination_logits"))
    model.source_auxiliary.register_forward_pre_hook(input_at("source_auxiliary"))
    model.destination_auxiliary.register_forward_pre_hook(input_at("destination_auxiliary"))
    model.destination_blocks[0].register_forward_pre_hook(input_at("block17"))
    empty = torch.empty(0, dtype=torch.long)
    loss, _ = one_hot_loss_and_metrics(model, inputs, empty, empty, imitation_weight=0, auxiliary_weight=1,
                                      uniform_source_probability=0.05)
    assert observed["source_logits"][0] is observed["private_source"]
    assert observed["source_auxiliary"][0] is observed["source_logits"][0]
    assert observed["block17"][0] is observed["block16"]
    assert observed["destination_logits"][0] is observed["block32"]
    assert observed["destination_auxiliary"][0] is observed["destination_logits"][0]
    choice = observed["block17"][2]
    assert observed["destination_auxiliary"][2] is choice
    chosen = choice.argmax(1, keepdim=True)
    assert torch.all(inputs[2].gather(1, chosen) != 0)
    torch.testing.assert_close(choice, torch.nn.functional.one_hot(chosen[:, 0], 64).float(), atol=0, rtol=0)
    loss.backward()
    assert all(param.grad is not None for param in model.parameters())


def test_extension_imitation_uses_the_recorded_source_and_weight(codec, monkeypatch):
    reader, _ = codec
    inputs = tuple(torch.from_numpy(value) for value in reader.fens(pa.array([chess.STARTING_FEN] * 8)))
    model = ExtendedPolicy(PermissivePolicy())
    calls = []
    original = model.extension.destination_features

    def capture(hidden, board, choice):
        calls.append(choice.argmax(1))
        return original(hidden, board, choice)

    monkeypatch.setattr(model.extension, "destination_features", capture)
    source, target = torch.tensor([chess.E2]), torch.tensor([chess.E4])
    torch.manual_seed(314)
    _, legal_only = extended_loss_and_metrics(model, inputs, source, target, imitation_weight=0, auxiliary_weight=0.1)
    torch.manual_seed(314)
    _, with_moves = extended_loss_and_metrics(model, inputs, source, target, imitation_weight=0.1, auxiliary_weight=0.1)
    assert [len(choice) for choice in calls] == [8, 8, 1]
    torch.testing.assert_close(calls[-1], source)
    assert with_moves[3].item() > 0 and legal_only[3].item() == 0
    torch.testing.assert_close(with_moves[0], legal_only[0] + with_moves[3])


def test_legacy_weights_and_adam_state_survive_destination_upgrade():
    legacy = PermissivePolicy()
    old_params = [p for name, p in legacy.named_parameters() if not name.startswith("destination_blocks.")]
    old_optimizer = torch.optim.Adam(old_params, lr=0.001)
    legacy.source_embedding.weight.grad = torch.ones_like(legacy.source_embedding.weight)
    old_optimizer.step()

    new = PermissivePolicy()
    optimizer = torch.optim.Adam(new.parameters(), lr=0.001)
    saved = {"setup": {"architecture": "permissive-policy64"}, "optimizer": old_optimizer.state_dict(),
             "model": {k: v for k, v in legacy.state_dict().items() if not k.startswith("destination_blocks.")}}
    restore_policy(new, optimizer, saved)
    assert len(new.blocks) == 10 and len(new.destination_blocks) == 4
    sample = torch.tensor([4, 13], dtype=torch.long)
    hidden = torch.randn(2, 64)
    previous = legacy.destination_head(torch.nn.functional.silu(legacy.destination_hidden(hidden + legacy.source_embedding(sample))))
    actual = new.destination(hidden, torch.randn_like(hidden), torch.nn.functional.one_hot(sample, 64).float())
    torch.testing.assert_close(actual, previous)
    torch.testing.assert_close(optimizer.state[new.source_embedding.weight]["exp_avg"],
                               old_optimizer.state[legacy.source_embedding.weight]["exp_avg"])


def test_generated_mix_samples_every_shard_and_excludes_terminal_rows(monkeypatch, codec):
    reader, _ = codec
    paths = ["first", "second", "third", "fourth"]
    squares = [chess.A2, chess.B2, chess.C2, chess.D2]
    inputs = {path: pa.array([f"4k3/8/8/8/8/8/{'1' * i}P{'1' * (7-i)}/4K3 w - - 0 1",
                             "8/8/8/8/8/8/8/4K3 w KQkq - 0 1"])
              for i, path in enumerate(paths)}
    monkeypatch.setattr("chess_tiny.permissive_policy.read_positions", inputs.__getitem__)
    generated = GeneratedPositions(paths)
    tokens, _, _ = generated.sample(102, np.random.default_rng(314), reader)
    assert len(tokens) == 102
    assert sorted(int((tokens[:, sq] == 1).sum()) for sq in squares) == [25, 25, 26, 26]


def test_resume_preserves_downloaded_shard_and_row():
    order = shuffled_order(816, 314, 0)
    for current in range(len(order) - 1):
        if order[current] >= 812:
            continue
        saved = {"epoch": 0, "shard": current, "row": 1844}
        resumed = resume_mixed_cursor(saved, 816, 812, 314)
        assert order[order < 812][resumed["shard"]] == order[current]
        assert resumed["row"] == 1844
        assert resume_mixed_cursor(resumed, 816, 812, 314) == resumed
