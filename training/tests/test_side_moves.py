import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")
chess = pytest.importorskip("chess")

from chess_tiny.expert_value import TopExpertsWithMoves, best_of_groups, side_loss
from chess_tiny.king_capture import compile_generator
from chess_tiny.train_expert_value import train_expert_value
from chess_tiny.train_side_moves import MoveListEncoder, draw_pairs, take_rows, train_side_moves
from test_expert_value import ROWS, table


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    library = tmp_path_factory.mktemp("side") / "expert_pairs.so"
    compile_generator(library, Path("chess_tiny/expert_pairs.c"))
    return MoveListEncoder(library)


def small(seed=0):
    torch.manual_seed(seed)
    return TopExpertsWithMoves(experts=8, embedding=16, width=8, layers=3, bins=8, move_width=6, taps=2, hidden=4)


def encode(encoder, fen, moves):
    bundle = encoder(table([(fen, moves, [0.5] * len(moves))]))[0]
    return (torch.from_numpy(bundle["parents"]), torch.from_numpy(bundle["children"]),
            torch.from_numpy(bundle["groups"].astype(np.int64)))


def test_move_codes_add_from_and_to_rows_and_subtract_captures(encoder):
    model = small()
    start = chess.Board()
    parents, children, groups = encode(encoder, start.fen(), ["g1f3"])
    codes = model.move_codes(parents, children, groups)
    knight = 2
    expected = model.move_from[16 * chess.G1 + knight] + model.move_to[16 * chess.F3 + knight]
    assert torch.allclose(codes[0], expected)
    # Black's mirror move after 1.Nf3 is the same move in the mover's frame.
    after = chess.Board()
    after.push_uci("g1f3")
    parents, children, groups = encode(encoder, after.fen(), ["g8f6"])
    assert torch.allclose(model.move_codes(parents, children, groups)[0], expected)
    # A capture: the white rook takes the black knight on d8.
    fen = "3nk3/8/8/8/8/8/8/3RK3 w - - 0 1"
    parents, children, groups = encode(encoder, fen, ["d1d8"])
    rook, black_knight = 4, 8
    expected = (model.move_from[16 * chess.D1 + rook] + model.move_to[16 * chess.D8 + rook]
                - model.move_capture[16 * chess.D8 + black_knight])
    assert torch.allclose(model.move_codes(parents, children, groups)[0], expected)
    # Castling moves the king and the rook, and the other castling rook loses its right.
    fen = "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"
    parents, children, groups = encode(encoder, fen, ["e1g1"])
    king, castling_rook = 6, 14
    expected = (model.move_from[16 * chess.E1 + king] + model.move_to[16 * chess.G1 + king]
                + model.move_from[16 * chess.H1 + castling_rook] + model.move_to[16 * chess.F1 + rook]
                + model.move_from[16 * chess.A1 + castling_rook] + model.move_to[16 * chess.A1 + rook])
    assert torch.allclose(model.move_codes(parents, children, groups)[0], expected)


def test_move_scores_match_a_plain_loop(encoder):
    model = small(1).eval()
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    moves = [move.uci() for move in board.legal_moves]
    parents, children, groups = encode(encoder, board.fen(), moves)
    with torch.no_grad():
        q = model.move_values(parents, children, groups)
        _, _, chosen, streams = model.mixture(parents, taps=True)
        codes = model.move_codes(parents, children, groups)
        for i in range(len(moves)):
            taps = []
            for k, expert in enumerate(chosen[0].tolist()):
                for layer in range(model.layers):
                    joined = torch.cat((streams[0, k, layer], codes[i]))
                    taps.append(joined @ model.tap_weight[expert, layer] + model.tap_bias[expert, layer])
            expected = model.read(torch.cat(taps).relu()).sigmoid()
            assert q[i].item() == pytest.approx(expected.item(), abs=1e-5)
    assert len(q) == len(moves) and ((q > 0) & (q < 1)).all()
    assert torch.equal(model.values(parents), model.values(parents))  # The board value is unchanged.


def test_frozen_phase_trains_only_the_side_net(encoder):
    model = small(2).eval()
    bundle = encoder(table([ROWS[0], ROWS[1]]))[0]
    tensors = [torch.from_numpy(bundle[key]) for key in ("parents", "children")]
    groups = torch.from_numpy(bundle["groups"].astype(np.int64))
    probability = torch.from_numpy(bundle["values"])
    loss = side_loss(model, *tensors, groups, probability, pair_weight=10.0, trunk_grad=False)[0]
    loss.backward()
    assert all(p.grad is None for p in model.trunk_parameters())
    side = dict(model.named_parameters())
    assert side["tap_weight"].grad[:, :, :model.width].abs().sum() > 0  # The board half of the taps learns too.
    assert side["read.0.weight"].grad.abs().sum() > 0 and side["move_to"].grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.train()
    side_loss(model, *tensors, groups, probability, pair_weight=10.0)[0].backward()
    assert model.embeddings.grad.abs().sum() > 0 and model.layer_weight.grad.abs().sum() > 0


def test_best_of_groups_and_pairs():
    probability = torch.tensor([0.2, 0.9, 0.9, 0.5, 0.1, 0.3])
    groups = torch.tensor([0, 0, 0, 2, 2, 2])
    assert best_of_groups(probability, groups, 3).tolist() == [1, -1, 3]
    rows = {"parents": np.zeros((3, 65), dtype=np.uint8), "children": np.arange(6)[:, None].repeat(65, 1).astype(np.uint8),
            "values": probability.numpy(), "groups": groups.numpy()}
    boards, values = draw_pairs(rows, np.random.default_rng(0))
    assert boards[0::2, 0].tolist() == [1, 3] and values[0::2].tolist() == pytest.approx([0.9, 0.5])
    assert values[1].item() < 0.9 + 1e-6 and boards[1, 0] != 1 and boards[3, 0] != 3
    part = take_rows(rows, 2, 3)
    assert part["groups"].tolist() == [0, 0, 0] and len(part["parents"]) == 1


def test_two_phases_train_resume_and_report(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for index in range(3):
        pq.write_table(table([ROWS[0], ROWS[1]] * 24), data / f"{index:04d}.parquet")
    (data / "download-manifest.json").write_text(json.dumps({"shards": [{"name": f"{i:04d}.parquet"} for i in range(3)]}))
    pretrain = tmp_path / "pretrain"
    common = dict(data=data, batch_size=8, lr=0.001, terminal_lr=0.0001, score_weight=0.5, device="cpu", seed=314,
                  eval_seconds=1e9, reference=None, reference_rules=None, pair_weight=1000.0, balance_weight=0.01,
                  wake_rate=None, wake_share=None, bias_until=8, weak_ratio=None, bias_fade=8)
    assert train_expert_value(SimpleNamespace(**common, output=pretrain, model="residual-top3", positions=24,
                                              resume=False)) == "completed"
    start = torch.load(pretrain / "last.pt", weights_only=True)
    output = tmp_path / "side"
    arguments = dict(data=data, init=pretrain / "last.pt", output=output, frozen_positions=16, joint_positions=16,
                     side_batch=4, side_lr=1e-3, joint_lr=None, terminal_lr=1e-4, pair_weight=1000.0, device="cpu",
                     seed=7, eval_seconds=1e9)
    # Stop inside the frozen phase: the expert network is untouched.
    assert train_side_moves(SimpleNamespace(**{**arguments, "joint_positions": 0}, resume=False)) == "completed"
    saved = torch.load(output / "last.pt", weights_only=True)
    for name, tensor in start["model"].items():
        assert torch.equal(saved["model"][name], tensor), name
    progress = json.loads((output / "progress.json").read_text())
    assert np.isfinite(progress["side_holdout_best_move"])  # At 16 positions the frozen phase has just ended.
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert any(event.get("phase") == "frozen" and np.isfinite(event.get("side_bce", np.nan)) for event in events)
    # Resume into the joint phase: both nets learn, at the same rate.
    saved["setup"]["joint_positions"] = 16
    saved["setup"]["position_budget"] = 32
    torch.save(saved, output / "last.pt")
    assert train_side_moves(SimpleNamespace(**arguments, resume=True)) == "completed"
    final = torch.load(output / "last.pt", weights_only=True)
    progress = json.loads((output / "progress.json").read_text())
    config = json.loads((output / "config.json").read_text())
    assert progress["phase"] == "joint" and progress["positions_trained"] == 32
    assert not torch.equal(final["model"]["layer_weight"], start["model"]["layer_weight"])
    assert config["side_parameters"] == 307_281 and config["parameters"] == 1_627_073
    assert np.isfinite(progress["holdout_best_move"]) and np.isfinite(progress["side_holdout_regret"])
    assert final["trunk_optimizer"]["param_groups"][0]["lr"] == final["side_optimizer"]["param_groups"][0]["lr"]


def test_a_new_phase_carries_on_from_a_side_net_run(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for index in range(3):
        pq.write_table(table([ROWS[0], ROWS[1]] * 24), data / f"{index:04d}.parquet")
    (data / "download-manifest.json").write_text(json.dumps({"shards": [{"name": f"{i:04d}.parquet"} for i in range(3)]}))
    pretrain = tmp_path / "pretrain"
    assert train_expert_value(SimpleNamespace(
        data=data, batch_size=8, lr=0.001, terminal_lr=0.0001, score_weight=0.5, device="cpu", seed=314,
        eval_seconds=1e9, reference=None, reference_rules=None, pair_weight=1000.0, balance_weight=0.01,
        wake_rate=None, wake_share=None, bias_until=8, weak_ratio=None, bias_fade=8, output=pretrain,
        model="residual-top3", positions=24, resume=False)) == "completed"
    common = dict(data=data, side_batch=4, side_lr=1e-3, terminal_lr=1e-4, pair_weight=1000.0, device="cpu",
                  eval_seconds=1e9, resume=False)
    first = tmp_path / "first"
    assert train_side_moves(SimpleNamespace(**common, init=pretrain / "last.pt", output=first, frozen_positions=8,
                                            joint_positions=12, joint_lr=None, seed=11, free_balance=5e-7)) == "completed"
    done = torch.load(first / "last.pt", weights_only=True)
    second = tmp_path / "second"
    with pytest.raises(ValueError, match="joint-lr"):
        train_side_moves(SimpleNamespace(**common, init=first / "last.pt", output=second, frozen_positions=0,
                                         joint_positions=0, joint_lr=None, seed=99))
    # No positions: the phase saves exactly what it started from, at the same place in the data.
    assert train_side_moves(SimpleNamespace(**common, init=first / "last.pt", output=second, frozen_positions=0,
                                            joint_positions=0, joint_lr=2e-4, seed=99)) == "completed"
    start = torch.load(second / "last.pt", weights_only=True)
    for name, tensor in done["model"].items():
        assert torch.equal(start["model"][name], tensor), name
    for key in ("pass_index", "shard", "chunk", "offset"):
        assert start["cursor"][key] == done["cursor"][key]
    assert start["cursor"]["positions"] == 0 and start["setup"]["seed"] == 11  # The first run's stream order.
    assert start["setup"]["free_balance"] == 5e-7 and start["setup"]["init_positions"] == 24 + 20  # Pretrain + first run.
    third = tmp_path / "third"
    assert train_side_moves(SimpleNamespace(**common, init=first / "last.pt", output=third, frozen_positions=0,
                                            joint_positions=16, joint_lr=2e-4, seed=99)) == "completed"
    progress = json.loads((third / "progress.json").read_text())
    assert progress["phase"] == "joint" and progress["positions_trained"] == 16
    events = [json.loads(line) for line in (third / "events.jsonl").read_text().splitlines()]
    assert max(event.get("effective_lr", 0) for event in events) <= 2e-4 + 1e-12
