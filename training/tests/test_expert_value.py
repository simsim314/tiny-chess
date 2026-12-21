import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")

from chess_tiny.expert_value import BASE_TOKEN, GatedExpertValue, settled_values
from chess_tiny.king_capture import compile_generator
from chess_tiny.train_expert_value import ChildEncoder, evaluate, train_expert_value
from chess_tiny.value_delta import PairEncoder

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
PROMOTION = "8/P7/8/8/8/8/8/k6K w - - 0 1"
ROWS = [(START, ["e2e4", "d2d4", "g1f3"], [0.5, 0.6, 0.55]),
        (PROMOTION, ["a7a8q", "a7a8n", "h1g1"], [0.9, 0.95, 0.7]),  # The knight promotion is skipped.
        ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", ["a1a8"], [0.9])]          # One move: no pair.


def table(rows):
    return pa.table({"fen": [row[0] for row in rows], "moves": [row[1] for row in rows],
                     "p_win": [row[2] for row in rows]})


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lib")
    compile_generator(folder / "expert_pairs.so", Path("chess_tiny/expert_pairs.c"))
    compile_generator(folder / "value_delta.so", Path("chess_tiny/value_delta.c"))
    return ChildEncoder(folder / "expert_pairs.so"), PairEncoder(folder / "value_delta.so")


def pair_children(pairs, fen, moves, scores):
    before, after, targets = bytearray(), bytearray(), bytearray()
    pairs.append(before, after, targets, fen, moves, scores)
    return np.frombuffer(after, dtype=np.uint8).reshape(-1, 65)


def test_best_and_one_other_child_per_position(libraries):
    children, pairs = libraries
    boards, values, groups = children(table(ROWS), draws=np.array([0.0, 0.99, 0.5]))
    assert groups.tolist() == [0, 0, 1, 1]
    assert values.tolist() == pytest.approx([0.6, 0.5, 0.9, 0.7])  # Best first; the knight promotion is gone.
    # Child boards match the existing pair encoder's successors.
    reference = pair_children(pairs, START, ["d2d4", "e2e4"], [0.6, 0.5])
    assert np.array_equal(boards[:2], reference)


def test_every_child_for_held_out_positions(libraries):
    children, _ = libraries
    boards, values, groups = children(table(ROWS))
    assert groups.tolist() == [0, 0, 0, 1, 1, 2]
    assert values.tolist() == pytest.approx([0.5, 0.6, 0.55, 0.9, 0.7, 0.9])


def test_illegal_dataset_move_is_rejected(libraries):
    children, _ = libraries
    with pytest.raises(ValueError, match="Invalid dataset row"):
        children(table([(START, ["e2e5", "d2d4"], [0.5, 0.5])]), draws=np.zeros(1))


def naive_encoding(model, positions):
    tokens = positions[:, :64].long()
    side = positions[:, 64].long()
    squares = torch.arange(64)
    table = torch.cat((model.gate_embeddings, model.expert_embeddings), dim=2)
    codes = table[side[:, None], squares * 16 + BASE_TOKEN[tokens]].sum(dim=1)
    special = tokens >= 13
    codes += (table[side[:, None], squares * 16 + tokens] * special[..., None]).sum(dim=1)
    return codes


def test_grouped_product_equals_embedding_sum():
    torch.manual_seed(0)
    model = GatedExpertValue(experts=4, width=8, output=6, hidden=5)
    tokens = torch.randint(0, 16, (9, 64), dtype=torch.uint8)
    positions = torch.cat((tokens, torch.tensor([1, 0, 1, 1, 0, 0, 1, 0, 1], dtype=torch.uint8)[:, None]), dim=1)
    side = positions[:, 64].long()
    order = side.argsort(stable=True)
    counts = model.row_counts(positions)[order]
    white = int((side == 0).sum())
    table = torch.cat((model.gate_embeddings, model.expert_embeddings), dim=2)
    grouped = torch.cat((counts[:white] @ table[0], counts[white:] @ table[1]))[order.argsort()]
    assert torch.allclose(grouped, naive_encoding(model, positions), atol=1e-5)
    weights, mixed = model.mixture(positions)
    assert weights.shape == (9, 4) and torch.allclose(weights.sum(dim=1), torch.ones(9))
    # Each board's output depends on that board alone, whatever the batch order.
    single = torch.stack([model(positions[i:i + 1])[0] for i in range(9)])
    assert torch.allclose(model(positions), single, atol=1e-5)


def test_rules_settle_kingless_and_bare_king_boards():
    positions = torch.zeros(3, 65, dtype=torch.uint8)
    positions[0, [0, 63]] = torch.tensor([6, 1], dtype=torch.uint8)  # Side to move lost its king.
    positions[1, [0, 9]] = torch.tensor([6, 12], dtype=torch.uint8)  # Touching bare kings.
    positions[2, [0, 40]] = torch.tensor([6, 12], dtype=torch.uint8)  # Distant bare kings.
    values = settled_values(positions, torch.full((3,), 0.3))
    assert values.tolist() == pytest.approx([0.0, 1.0, 0.5])


def test_held_out_metrics_pick_the_highest_move_value():
    boards = np.zeros((5, 65), dtype=np.uint8)
    probability = np.array([0.6, 0.4, 0.2, 0.9, 0.8], dtype=np.float32)
    groups = np.array([0, 0, 0, 1, 1])
    # Move value = 1 - V(child): position 0 picks its best move, position 1 its worse one.
    values = torch.tensor([0.4, 0.6, 0.8, 0.5, 0.1])
    lookup = iter([values])
    result = evaluate(lambda _: next(lookup), (boards, probability, groups), score_weight=0.5)
    assert result["best_move"] == pytest.approx(0.5)
    assert result["regret"] == pytest.approx(0.05)
    assert result["pair_order_accuracy"] == pytest.approx(2 / 3)


def test_train_and_resume_on_cpu(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rows = [ROWS[0], ROWS[1]] * 24
    for index in range(3):  # Two shards are held out, one trains.
        pq.write_table(table(rows), data / f"{index:04d}.parquet")
    (data / "download-manifest.json").write_text(json.dumps({"shards": [{"name": f"{i:04d}.parquet"} for i in range(3)]}))
    output = tmp_path / "run"
    arguments = dict(data=data, output=output, batch_size=8, lr=0.001, terminal_lr=0.0001, score_weight=0.5,
                     device="cpu", seed=314, eval_seconds=1e9, reference=None, reference_rules=None)
    assert train_expert_value(SimpleNamespace(**arguments, positions=24, resume=False)) == "completed"
    assert train_expert_value(SimpleNamespace(**arguments, positions=64, resume=True)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    assert progress["positions_trained"] == 64 and progress["global_step"] == 8  # 3 + 3 to finish the 48-pair pass, then 2.
    assert progress["data_pass"] == 2 and np.isfinite(progress["holdout_best_move"])
    assert 1 <= progress["effective_experts"] <= 64


def test_demo_loads_the_latest_checkpoint_once_per_game(tmp_path):
    from chess_tiny.experiments.play_demo import Demo

    compile_generator(tmp_path / "demo.so", Path("chess_tiny/value_delta.c"))
    run = tmp_path / "run"
    run.mkdir()

    def save(positions):
        torch.save({"model": GatedExpertValue().state_dict(), "cursor": {"positions": positions, "step": 1},
                    "setup": {"architecture": "move-value-gated-experts256x64"}}, run / "last.pt")

    save(1000)
    demo = Demo(run, tmp_path / "demo.so", policy="expert-system")
    game = demo.turn({"side": "black"}, new=True)  # The model opens as White.
    assert game["model"]["positions"] == 1000 and game["modelMove"] is not None
    assert len(game["modelCandidates"]) == 20 and game["turn"] == "black"
    assert demo.expert.reload() is False  # Unchanged file: nothing is read again.
    save(2000)
    source, target = 52, 36  # e7e5
    reply = demo.turn({"side": "black", "fen": game["fen"], "from": source, "to": target}, new=False)
    assert reply["model"]["positions"] == 1000  # A game keeps the checkpoint it started with.
    assert demo.turn({"side": "white"}, new=True)["model"]["positions"] == 2000


def test_demo_plays_the_chosen_checkpoint(tmp_path):
    from chess_tiny.experiments.play_demo import Demo

    compile_generator(tmp_path / "demo.so", Path("chess_tiny/value_delta.c"))
    run, start = tmp_path / "run", tmp_path / "start.pt"
    run.mkdir()

    def save(path, positions, best=None):
        setup = {"architecture": "move-value-gated-experts256x64", **({"best": best} if best else {})}
        torch.save({"model": GatedExpertValue().state_dict(), "cursor": {"positions": positions, "step": 1},
                    "setup": setup}, path)

    save(start, 100)
    save(run / "last.pt", 300)
    save(run / "best.pt", 50)  # From before the Elo rating: the highest-Elo file wins.
    save(run / "highest_elo_1190.pt", 150, best={"elo": 1190.2})
    save(run / "highest_elo_1260.pt", 200, best={"elo": 1260.4})
    (run / "config.json").write_text(json.dumps({"init": str(start)}))
    demo = Demo(run, tmp_path / "demo.so", policy="expert-system")
    game = demo.turn({"side": "white"}, new=True)
    assert game["model"]["choice"] == "best" and game["model"]["positions"] == 200  # Best is the default.
    assert [c["key"] for c in game["model"]["choices"]] == ["best", "latest", "elo-1190", "start"]
    assert game["model"]["best"]["elo"] == 1260.4 and game["model"]["choices"][0]["label"] == "Highest Elo 1260"
    # A new high mid-game replaces the file; the game keeps its model and the next game loads the new one.
    save(run / "highest_elo_1300.pt", 250, best={"elo": 1300.0})
    (run / "highest_elo_1260.pt").unlink()
    reply = demo.turn({"side": "white", "fen": game["fen"], "from": 12, "to": 28}, new=False)  # e2e4
    assert reply["model"]["positions"] == 200
    assert demo.turn({"side": "white"}, new=True)["model"]["positions"] == 250
    # A demo that has not loaded its checkpoint yet follows a replaced file even mid-game.
    fresh = Demo(run, tmp_path / "demo.so", policy="expert-system")
    save(run / "highest_elo_1320.pt", 260, best={"elo": 1320.0})
    (run / "highest_elo_1300.pt").unlink()
    reply = fresh.turn({"side": "black", "from": 52, "to": 36,  # 1. e4 e5
                         "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"}, new=False)
    assert reply["model"]["positions"] == 260 and reply["modelMove"] is not None
    assert demo.turn({"side": "white", "checkpoint": "latest"}, new=True)["model"]["positions"] == 300
    assert demo.turn({"side": "black", "checkpoint": "start"}, new=True)["model"]["positions"] == 100
    with pytest.raises(ValueError, match="listed checkpoints"):
        demo.turn({"side": "white", "checkpoint": "stockfish"}, new=True)
    # Every record holder stays playable, highest first, then those set aside by a rating reset.
    save(run / "before-reset-highest_elo_1330.pt", 120, best={"elo": 1330.1})
    game = demo.turn({"side": "white", "checkpoint": "elo-1190"}, new=True)
    assert [c["key"] for c in game["model"]["choices"]] == ["best", "latest", "elo-1190", "before-reset-elo-1330",
                                                           "start"]
    assert game["model"]["positions"] == 150 and game["model"]["best"]["elo"] == 1190.2
    assert demo.turn({"side": "white", "checkpoint": "before-reset-elo-1330"}, new=True)["model"]["positions"] == 120
    assert demo.turn({"side": "white"}, new=True)["model"]["positions"] == 260
    # Records under new opponent ratings form their own list; the old ones stay playable, labelled as such.
    save(run / "highest_new_elo_1250.pt", 270, best={"elo": 1250.3})
    game = demo.turn({"side": "white"}, new=True)
    assert game["model"]["positions"] == 270 and game["model"]["choices"][0]["label"] == "Highest Elo 1250"
    assert [c["key"] for c in game["model"]["choices"]] == ["best", "latest", "old-elo-1320", "old-elo-1190",
                                                           "before-reset-elo-1330", "start"]
    assert demo.turn({"side": "white", "checkpoint": "old-elo-1320"}, new=True)["model"]["positions"] == 260


def test_bin_model_size_and_two_hot_targets():
    from chess_tiny.expert_value import ResidualExpertBins, two_hot

    model = ResidualExpertBins()
    # Table 1024x128, norm, gate, 32 projections, 12 residual 32x32 layers per expert, then the plain head.
    assert sum(p.numel() for p in model.parameters()) == 131072 + 256 + 4128 + 32 * 4128 + 12 * 32 * 1056 + 1056
    values = torch.tensor([0.0, 1.0, 0.5, 0.3, 0.999])
    target = two_hot(values, 32)
    assert torch.allclose(target.sum(dim=1), torch.ones(5)) and ((target > 0).sum(dim=1) <= 2).all()
    assert torch.allclose(target @ model.centers, values)  # The expected bin is the value itself.


def test_bin_model_sees_a_mirrored_board_as_the_same_game(libraries):
    import chess
    from chess_tiny.expert_value import ResidualExpertBins

    torch.manual_seed(1)
    model = ResidualExpertBins().eval()
    children, _ = libraries
    # Castling rooks, then an en-passant square after the first move: tokens 13-15 all appear.
    fen = "r3k2r/pppq1ppp/2n5/3pp3/4P3/2N5/PPPQ1PPP/R3K2R w KQkq d6 0 1"
    board = chess.Board(fen)
    moves = ["e1g1", "e4d5", "a2a4", "d2g5"]
    mirrored = [chess.Move.from_uci(m) for m in moves]
    mirrored = [chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square)).uci() for m in mirrored]
    rows = [(fen, moves, [0.5] * 4), (board.mirror().fen(), mirrored, [0.5] * 4)]
    boards, _, groups = children(table(rows))
    assert groups.tolist() == [0] * 4 + [1] * 4
    positions = torch.from_numpy(boards)
    assert positions[:4, 64].tolist() == [1] * 4 and positions[4:, 64].tolist() == [0] * 4
    with torch.no_grad():
        values = model.values(positions)
    assert torch.allclose(values[:4], values[4:], atol=1e-6)
    assert not torch.allclose(values[:4], values[:4].mean())  # Different moves, different values.


def test_bin_loss_skips_boards_the_rules_settle():
    from chess_tiny.expert_value import ResidualExpertBins, pair_loss

    torch.manual_seed(2)
    model = ResidualExpertBins(experts=4, embedding=16, width=8, layers=2, bins=8)
    positions = torch.zeros(4, 65, dtype=torch.uint8)
    positions[:, 4], positions[:, 60] = 6, 12  # Kings on e1 and e8.
    positions[0, 0] = positions[1, 8] = 4      # A white rook keeps these two boards open.
    positions[3, 60] = 0                        # The side to move has lost its king: value 0.
    probability = torch.tensor([0.7, 0.4, 0.9, 1.0])
    loss, value, predicted, target, ce = pair_loss(model, positions, probability, score_weight=0.5, pair_weight=10)
    assert value[2].item() == 0.5 and value[3].item() == 0.0  # Bare kings apart: a draw.
    assert target.tolist() == pytest.approx([0.3, -0.1])
    loss.backward()
    assert torch.isfinite(loss) and model.embeddings.grad.abs().sum() > 0
    # Only the open boards enter the cross-entropy.
    log_p = model.mixture(positions)[1].log_softmax(dim=1)
    from chess_tiny.expert_value import two_hot
    expected = -(two_hot(1 - probability[:2], 8) * log_p[:2]).sum(dim=1).mean()
    assert ce.item() == pytest.approx(expected.item(), rel=1e-5)


def test_bin_model_trains_resumes_and_plays(tmp_path):
    from chess_tiny.expert_value import BINS_ARCHITECTURE, ExpertCheckpoint
    from chess_tiny.experiments.play_demo import Demo

    data = tmp_path / "data"
    data.mkdir()
    for index in range(3):
        pq.write_table(table([ROWS[0], ROWS[1]] * 24), data / f"{index:04d}.parquet")
    (data / "download-manifest.json").write_text(json.dumps({"shards": [{"name": f"{i:04d}.parquet"} for i in range(3)]}))
    output = tmp_path / "run"
    arguments = dict(data=data, output=output, batch_size=8, lr=0.001, terminal_lr=0.0001, score_weight=0.5,
                     device="cpu", seed=314, eval_seconds=1e9, reference=None, reference_rules=None,
                     pair_weight=10.0)
    assert train_expert_value(SimpleNamespace(**arguments, model="residual-bins", positions=24, resume=False)) == "completed"
    # Resume keeps the checkpoint's model whatever --model says.
    assert train_expert_value(SimpleNamespace(**arguments, model="gated-experts", positions=40, resume=True)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    config = json.loads((output / "config.json").read_text())
    assert config["architecture"] == BINS_ARCHITECTURE and config["bins"] == 32 and config["pair_weight"] == 10.0
    assert progress["positions_trained"] == 40 and np.isfinite(progress["bin_cross_entropy"])
    assert 1 <= progress["effective_experts"] <= 32
    checkpoint = ExpertCheckpoint(output)
    checkpoint.reload()
    assert checkpoint.model.architecture == BINS_ARCHITECTURE
    compile_generator(tmp_path / "demo.so", Path("chess_tiny/value_delta.c"))
    game = Demo(output, tmp_path / "demo.so", policy="expert-system").turn({"side": "black"}, new=True)
    assert game["modelMove"] is not None and len(game["modelCandidates"]) == 20


def test_nudge_wakes_every_expert_in_training_only():
    from chess_tiny.expert_value import ResidualExpertBins

    torch.manual_seed(3)
    model = ResidualExpertBins(experts=8, embedding=16, width=8, layers=2, bins=8)
    with torch.no_grad():  # A collapsed gate: expert 0 takes everything.
        model.gate.weight.zero_()
        model.gate.bias.copy_(torch.tensor([50.0] + [0.0] * 7))
    positions = torch.zeros(256, 65, dtype=torch.uint8)
    positions[:, 4], positions[:, 60] = 6, 12
    positions[:, 9] = torch.randint(1, 6, (256,), dtype=torch.uint8)
    positions[:, 64] = torch.randint(0, 2, (256,), dtype=torch.uint8)

    def expert_gradients(nudge, training=True):
        model.zero_grad()
        model.nudge, model.nudge_rate = nudge, 1.0
        model.train(training)
        model.mixture(positions)[1].square().sum().backward()
        return model.layer_weight.grad.abs().sum(dim=(0, 2, 3))

    assert (expert_gradients(0.0)[1:] < 1e-12).all()  # Asleep: next to no gradient reaches experts 1-7.
    assert (expert_gradients(0.05) > 1e-4).all()      # Nudged: every expert learns.
    assert (expert_gradients(0.05, training=False)[1:] < 1e-12).all()  # Evaluation and play are never nudged.
    model.eval()
    weights, logits = model.mixture(positions)
    model.train()
    nudged_weights, nudged = model.mixture(positions)
    assert torch.equal(weights, nudged_weights)  # The gate's own weights are reported either way.
    assert (logits - nudged).abs().max() > 0
    # By default about 1 board in 100 is nudged.
    many = positions.repeat(40, 1)
    model.nudge_rate = 0.01
    model.eval()
    plain = model.mixture(many)[1]
    model.train()
    changed = int(((model.mixture(many)[1] - plain).abs().amax(dim=1) > 0).sum())
    assert 50 <= changed <= 160  # Of 10240 boards; 102 expected.


def test_training_reads_through_the_system_pool_and_hands_memory_back():
    from chess_tiny.train_expert_value import release_memory

    assert pa.default_memory_pool().backend_name == "system"
    table = pa.table({"x": list(range(100_000))})
    del table
    release_memory()
    assert pa.default_memory_pool().bytes_allocated() == 0


def test_a_row_group_stream_reads_each_row_once_and_resumes_mid_shard(tmp_path):
    from chess_tiny.train_expert_value import ShardStream
    paths = []
    for shard in range(2):
        fens = [f"{shard}-{i}" for i in range(20)]
        paths.append(tmp_path / f"{shard}.parquet")
        pq.write_table(pa.table({"fen": fens, "moves": [["e2e4"]] * 20, "p_win": [[0.5]] * 20}), paths[-1],
                       row_group_size=7)  # Row groups of 7, 7 and 6 rows: 2 + 2 + 2 chunks of up to 4.

    def encoder(part, draws):
        return part.column("fen").to_pylist(), None, None

    def items(cursor, count):
        stream = ShardStream(paths, encoder, 5, cursor, chunk=4, depth=2, row_groups=True)
        try:
            return [stream.next() for _ in range(count)]
        finally:
            stream.close()

    full = items(dict(pass_index=0, shard=0, chunk=0), 12)
    assert [key[2:4] for key, _, _ in full[:6]] == [(i, 6) for i in range(6)]
    for shard in range(2):
        rows = [fen for key, fens, _ in full if key[1] == shard for fen in fens]
        assert sorted(rows) == sorted({fen for fen in rows}) and len(rows) == 20  # Every row exactly once.
    again = items(dict(pass_index=0, shard=0, chunk=3), 3)
    assert [(key, fens) for key, fens, _ in again] == [(key, fens) for key, fens, _ in full[3:6]]
