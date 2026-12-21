import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")
chess = pytest.importorskip("chess")

from chess_tiny.expert_value import ARCHITECTURE, GatedExpertValue
from chess_tiny.king_capture import compile_generator
from chess_tiny.stockfish_rl import (STOCKFISH, Game, PairBuffer, SeenPositions, Replay, elo_update, game_pairs, weighted_epoch, parse_opponents, UCIEngine, label_position, mistake_pairs,
                                     opponent_move, playable_moves, train_stockfish_rl, win_probability)
from chess_tiny.train_expert_value import ChildEncoder

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
needs_stockfish = pytest.mark.skipif(not STOCKFISH.is_file(), reason="Stockfish 14.1 is not unpacked in .tools")


def test_win_probability_from_centipawns_and_mates():
    assert win_probability("cp", 0) == 0.5
    assert win_probability("cp", 100, scale=0.0024) == pytest.approx(1 / (1 + math.exp(-0.24)))
    assert win_probability("mate", 2) == 1.0
    assert win_probability("mate", -1) == 0.0


def test_elo_moves_toward_the_result_by_k_times_the_surprise():
    assert elo_update(1725, 0.5, k=16, anchor=1725) == 1725
    assert elo_update(1725, 1.0, k=16, anchor=1725) == pytest.approx(1733)
    assert elo_update(1325, 0.0, k=16, anchor=1725) == pytest.approx(1325 - 16 / 11)  # Expected 1/11.


def test_opponents_parse_and_normalize():
    assert parse_opponents(["1:3:1717", "2:1:1725"]) == [{"depth": 1, "share": 0.75, "elo": 1717.0},
                                                         {"depth": 2, "share": 0.25, "elo": 1725.0}]
    with pytest.raises(ValueError):
        parse_opponents(["0:1:1500"])


def test_playable_moves_promote_to_a_queen_only():
    moves = {move.uci() for move in playable_moves(chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1"))}
    assert "a7a8q" in moves and not {"a7a8n", "a7a8r", "a7a8b"} & moves


def test_random_opening_that_mates_starts_again():
    board, picks = chess.Board(), []
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):  # Fool's mate after four of eight plies.
        picks.append(list(board.legal_moves).index(chess.Move.from_uci(uci)))
        board.push_uci(uci)

    class Scripted:
        def __init__(self):
            self.plies, self.picks = iter([8, 0]), iter(picks)

        def integers(self, low, high=None):
            return next(self.plies) if high is not None else next(self.picks)

        def random(self):
            return 0.0

    game = Game(0, Scripted(), opening_plies=8, holdout_every=10)
    assert game.board.move_stack == [] and game.opening == 0


class FakeStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def next(self):
        return next(self.chunks)


def test_replay_continues_the_cursor_across_chunks_and_shards():
    def chunk(shard, index, pairs):
        boards = np.full((2 * pairs, 65), 10 * shard + index, dtype=np.uint8)
        return (0, shard, index, 2, "x"), boards, np.arange(2 * pairs, dtype=np.float32)

    cursor = dict(pass_index=0, shard=0, chunk=1, offset=2, positions=0, step=0)
    replay = Replay(FakeStream([chunk(0, 1, 3), chunk(1, 0, 3)]), cursor, shards=2)
    boards, values = replay.take(3)
    assert boards[:, 0].tolist() == [1, 1, 10, 10, 10, 10] and values.tolist() == [4, 5, 0, 1, 2, 3]
    assert cursor == dict(pass_index=0, shard=1, chunk=0, offset=2, positions=0, step=0)


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    library = tmp_path_factory.mktemp("lib") / "expert_pairs.so"
    compile_generator(library, Path("chess_tiny/expert_pairs.c"))
    return ChildEncoder(library)


def test_mistake_pair_is_best_then_chosen(encoder):
    row = {"fen": START, "moves": ["e2e4", "d2d4", "g1f3"], "p_win": [0.5, 0.6, 0.55], "chosen": "g1f3"}
    boards, values = mistake_pairs(encoder, [row])
    assert values.tolist() == [pytest.approx([0.6, 0.55])]
    board = chess.Board(START)
    board.push_uci("d2d4")
    expected, _, _ = encoder(pa.table({"fen": [START], "moves": [["d2d4"]], "p_win": [[0.6]]}))
    assert np.array_equal(boards[0, 0], expected[0])


def test_good_decisions_pair_best_with_another_move(encoder):
    mistake = {"fen": START, "moves": ["e2e4", "d2d4", "g1f3"], "p_win": [0.5, 0.6, 0.55], "chosen": "e2e4",
               "regret": 0.1}
    good = {**mistake, "chosen": "d2d4", "regret": 0.0}
    single = {**good, "moves": ["e2e4"], "p_win": [0.5]}  # One move: nothing to compare.
    boards, values, mistakes, regrets = game_pairs(encoder, [mistake, good, single], 0.05, np.random.default_rng(0))
    assert mistakes.tolist() == [True, False] and len(boards) == 2 and regrets.tolist() == pytest.approx([0.1, 0.0])
    assert values[0].tolist() == pytest.approx([0.6, 0.5])  # Best vs the chosen mistake.
    assert values[1][0] == pytest.approx(0.6) and values[1][1] in (pytest.approx(0.5), pytest.approx(0.55))


@needs_stockfish
def test_label_scores_every_playable_move():
    engine = UCIEngine(STOCKFISH, hash_mb=1)
    try:
        moves, probability = label_position(engine, START, depth=4)
        mate_moves, mate_probability = label_position(engine, "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", depth=4)
        promotion, _ = label_position(engine, "8/P7/8/8/8/8/8/k6K w - - 0 1", depth=4)
        reply = opponent_move(engine, ["e2e4", "e7e5"], depth=2)
    finally:
        engine.quit()
    assert len(moves) == 20 and all(0 < p < 1 for p in probability)
    assert mate_probability[mate_moves.index("a1a8")] == 1.0 and len(mate_moves) == len(playable_moves(chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")))
    assert "a7a8q" in promotion and "a7a8n" not in promotion
    assert chess.Move.from_uci(reply) in chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2").legal_moves


def write_dataset(folder):
    rows = [(START, ["e2e4", "d2d4", "g1f3"], [0.5, 0.6, 0.55])] * 40
    folder.mkdir()
    for index in range(3):
        pq.write_table(pa.table({"fen": [r[0] for r in rows], "moves": [r[1] for r in rows],
                                 "p_win": [r[2] for r in rows]}), folder / f"{index:04d}.parquet")
    (folder / "download-manifest.json").write_text(json.dumps({"shards": [{"name": f"{i:04d}.parquet"}
                                                                          for i in range(3)]}))


@needs_stockfish
def test_play_label_train_and_resume_on_cpu(tmp_path):
    data = tmp_path / "data"
    write_dataset(data)
    torch.manual_seed(0)  # A fixed model, so no game can end before its six plies.
    model = GatedExpertValue()
    init = tmp_path / "init.pt"
    torch.save({"model": model.state_dict(), "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
                "cursor": dict(pass_index=0, shard=0, chunk=0, offset=5, positions=1000, step=10),
                "setup": {"architecture": ARCHITECTURE, "dataset": str(data), "seed": 1, "batch_size": 8,
                          "score_weight": 0.5}}, init)
    output = tmp_path / "rl"
    arguments = dict(init=init, output=output, data=None, stockfish=STOCKFISH, opponents=["1:1:1725"], label_depth=1,
                     win_scale=0.0024, games=2, label_workers=1, opponent_workers=1, opening_plies=0,
                     max_plies=6, min_regret=0.0, mistake_slots=4, position_slots=4, replay_ratio=2, best_games=2, elo_k=16, batch_size=8,
                     game_fraction=0.5, lr=1e-4, holdout_every=2, game_holdout=2, eval_seconds=1e9,
                     device="cpu", seed=3)
    assert train_stockfish_rl(SimpleNamespace(**arguments, max_games=2, resume=False)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    assert progress["games_played"] == 2 and progress["labelled_moves"] == 6  # Three model moves per game.
    # The trained game's three positions (all mistakes at min_regret 0) earn 2 x 3 game pairs: one step of 4.
    assert progress["cycles_completed"] == 1 and progress["cycle_mistakes"] == 3 and progress["rl_steps"] == 1
    assert progress["positions_trained"] == 1000 + 8 and 0 <= progress["window_mistakes_fixed"] <= 1
    assert progress["buffer_mistakes"] == 3 and progress["buffer_positions"] == 0
    assert progress["game_holdout_size"] == 2 and np.isfinite(progress["game_holdout_regret"])
    labels = pq.read_table(output / "labels/part-00000.parquet").to_pylist()
    assert len(labels) == 6 and {row["holdout"] for row in labels} == {True, False}
    assert all(row["chosen"] in row["moves"] and row["regret"] >= 0 for row in labels)
    games = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert [game["termination"] for game in games] == ["max plies"] * 2
    assert all(game["opponent_depth"] == 1 and game["opponent_elo"] == 1725 for game in games)
    assert progress["game_opponents"] == {"1": {"games": 2, "score": pytest.approx(np.mean([g["score"] for g in games]))}}
    config = json.loads((output / "config.json").read_text())
    assert config["architecture"] == "expert-stockfish-rl" and "base_game_holdout" in config

    rating = 1725
    for game in games:
        rating = elo_update(rating, game["score"])
        assert game["elo"] == pytest.approx(rating)  # Updated after every game.
    assert progress["elo"] == pytest.approx(rating)
    [highest] = output.glob("highest_new_elo_*.pt")  # Saved once best_games games have been rated.
    assert highest.name == f"highest_new_elo_{round(rating)}.pt" and progress["best_file"] == highest.name
    best = torch.load(highest, weights_only=True)
    assert best["setup"]["architecture"] == ARCHITECTURE and best["setup"]["best"]["games_played"] == 2
    assert progress["best_elo"] == best["setup"]["best"]["elo"] == pytest.approx(rating) and "optimizer" not in best
    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["setup"]["architecture"] == ARCHITECTURE  # The play demo loads it as an expert system.
    # Make the record an easy one to beat, so the resumed run sets a new record beside it.
    earlier = output / "highest_new_elo_1000.pt"
    best["setup"]["best"].update(elo=1000.0, file=earlier.name)
    torch.save(best, earlier)
    highest.unlink()
    saved["setup"]["best"] = best["setup"]["best"]
    torch.save(saved, output / "last.pt")
    assert train_stockfish_rl(SimpleNamespace(**arguments, max_games=4, resume=True)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    assert progress["games_played"] == 4 and progress["labelled_moves"] == 12 and progress["cycles_completed"] == 2
    assert {row["cycle"] for row in pq.read_table(output / "labels/part-00001.parquet").to_pylist()} == {2}
    cycles = [json.loads(line) for line in (output / "cycles.jsonl").read_text().splitlines()]
    assert [row["cycles_completed"] for row in cycles] == [1, 2] and all("elo" in row for row in cycles)
    # Every record holder is kept, each named by its own rounded rating; the newest is the highest.
    records = sorted(output.glob("highest_new_elo_*.pt"), key=lambda path: int(path.stem.split("_")[-1]))
    assert len(records) >= 2 and records[0] == earlier and progress["best_file"] == records[-1].name
    elos = [torch.load(path, weights_only=True)["setup"]["best"]["elo"] for path in records]
    assert [int(path.stem.split("_")[-1]) for path in records] == [round(elo) for elo in elos]
    assert elos[0] == 1000.0 and elos == sorted(elos) and progress["best_elo"] == pytest.approx(elos[-1])

    # A fresh run seeded with these labels starts with a full buffer and the same held-out positions.
    seeded = tmp_path / "seeded"
    assert train_stockfish_rl(SimpleNamespace(**{**arguments, "output": seeded}, max_games=1, resume=False,
                                              seed_labels=output / "labels")) == "completed"
    progress = json.loads((seeded / "progress.json").read_text())
    assert progress["buffer_mistakes"] == 4 and progress["game_holdout_size"] == 2
    assert len(list((output / "labels").glob("part-*.parquet"))) == 2

    # New opponent ratings: the records so far stay as old-rating files, untouched; the current rating is
    # replayed from the games under the new ratings, and a new record list starts.
    for path in records:
        path.rename(path.with_name(path.name.replace("highest_new_elo_", "highest_elo_")))
    old_files = sorted(output.glob("highest_elo_*.pt"))
    played = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    rerated = 1725.0
    for game in played[:4]:
        rerated = elo_update(rerated, game["score"], anchor=1600)
    assert train_stockfish_rl(SimpleNamespace(**{**arguments, "opponents": ["1:1:1600"]}, max_games=5,
                                              resume=True)) == "completed"
    config = json.loads((output / "config.json").read_text())
    [change] = config["rating_changes"]
    assert change["games"] == 4 and change["from"] == {"1": 1725.0} and change["to"] == {"1": 1600.0}
    assert change["elo"] == pytest.approx(rerated)
    fifth = json.loads((output / "games.jsonl").read_text().splitlines()[4])
    assert fifth["opponent_elo"] == 1600 and fifth["elo"] == pytest.approx(elo_update(rerated, fifth["score"], anchor=1600))
    assert sorted(output.glob("highest_elo_*.pt")) == old_files  # The old records are kept as they were.
    [new_record] = output.glob("highest_new_elo_*.pt")  # The first record under the new ratings.
    assert new_record.name == f"highest_new_elo_{round(fifth['elo'])}.pt"
    progress = json.loads((output / "progress.json").read_text())
    assert progress["best_file"] == new_record.name and progress["best_elo"] == pytest.approx(fifth["elo"])


def test_epoch_draws_each_pair_by_its_weight():
    mistakes, positions = PairBuffer(4), PairBuffer(4)
    mistakes.add(np.zeros((2, 2, 65), dtype=np.uint8), np.zeros((2, 2), dtype=np.float32), np.array([3, 5]))
    positions.add(np.zeros((3, 2, 65), dtype=np.uint8), np.zeros((3, 2), dtype=np.float32))
    order = weighted_epoch(np.random.default_rng(0), mistakes, positions)
    # Mistake x3, blunder x5, then three good decisions once each: slots laid end to end.
    assert np.bincount(order).tolist() == [3, 5, 1, 1, 1]
    positions.add(np.zeros((2, 2, 65), dtype=np.uint8), np.zeros((2, 2), dtype=np.float32), np.array([3, 3]))
    assert np.bincount(weighted_epoch(np.random.default_rng(0), mistakes, positions)).tolist() == [3, 5, 3, 1, 1, 3]


@needs_stockfish
def test_bin_model_plays_and_injects_game_pairs_into_dataset_training(tmp_path):
    from chess_tiny.expert_value import BINS_ARCHITECTURE, ResidualExpertBins

    data = tmp_path / "data"
    write_dataset(data)
    torch.manual_seed(0)
    model = ResidualExpertBins()
    init = tmp_path / "init.pt"
    torch.save({"model": model.state_dict(), "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
                "cursor": dict(pass_index=0, shard=0, chunk=0, offset=5, positions=1000, step=10),
                "setup": {"architecture": BINS_ARCHITECTURE, "dataset": str(data), "seed": 1, "batch_size": 8,
                          "score_weight": 0.5, "pair_weight": 1000.0, "balance_weight": 0.1, "nudge": 0.08}}, init)
    output = tmp_path / "rl"
    arguments = dict(init=init, output=output, data=None, stockfish=STOCKFISH, opponents=["1:1:1725"], label_depth=1,
                     win_scale=0.0024, games=2, label_workers=1, opponent_workers=1, opening_plies=0,
                     max_plies=6, min_regret=0.0, mistake_slots=4, position_slots=4, replay_ratio=1, best_games=2,
                     elo_k=16, batch_size=8, game_fraction=0.5, lr=1e-4, holdout_every=2, game_holdout=2,
                     eval_seconds=1e9, device="cpu", seed=3, mistake_oversample=3, blunder_oversample=5,
                     inject=True, unique_positions=True)
    assert train_stockfish_rl(SimpleNamespace(**arguments, max_games=2, resume=False)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    config = json.loads((output / "config.json").read_text())
    assert config["model_architecture"] == BINS_ARCHITECTURE and config["inject"] is True
    assert config["regret_oversample"] == {"mistake": 3, "blunder": 5}
    # Training ran in its own thread whether or not game pairs were earned: every step trains a full batch,
    # and positions counts the dataset pairs only, as in the base run.
    assert progress["rl_steps"] >= 2 and progress["game_pairs_trained"] >= 1
    assert progress["positions_trained"] + progress["game_pairs_trained"] == 1000 + 8 * progress["rl_steps"]
    assert 0 <= progress["game_share"] <= 0.5
    # Three model moves per game: each one is labelled unless its position was labelled before.
    assert progress["labelled_moves"] + progress["repeats_skipped"] == 6
    labels = pq.read_table(output / "labels/part-00000.parquet").to_pylist()
    keys = [" ".join(row["fen"].split()[:4]) for row in labels]
    assert len(keys) == len(set(keys)) == progress["labelled_moves"]
    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["setup"]["architecture"] == BINS_ARCHITECTURE
    [early] = output.glob("highest_new_elo_*.pt")
    # Once the rating settles, the highest restarts from the next game; the early file is kept aside.
    assert train_stockfish_rl(SimpleNamespace(**arguments, max_games=3, resume=True, reset_best=True)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    [highest] = output.glob("highest_new_elo_*.pt")
    assert (output / f"before-reset-{early.name}").is_file()
    best = torch.load(highest, weights_only=True)["setup"]["best"]
    assert best["games_played"] == 3 and best["elo"] == pytest.approx(progress["elo"])
    assert progress["best_file"] == highest.name
    # With a dataset budget the run completes once that many dataset positions are trained.
    budget = progress["positions_trained"] + 80
    assert train_stockfish_rl(SimpleNamespace(**arguments, max_games=0, positions=budget, resume=True)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    assert budget <= progress["positions_trained"] < budget + 8 and progress["position_budget"] == budget
    # A completed run continues with a larger budget and a new learning rate.
    budget = progress["positions_trained"] + 80
    resumed = {**arguments, "lr": 3e-5}
    assert train_stockfish_rl(SimpleNamespace(**resumed, max_games=0, positions=budget, resume=True)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    assert budget <= progress["positions_trained"] < budget + 8 and progress["position_budget"] == budget
    assert progress["effective_lr"] == pytest.approx(3e-5)
    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["optimizer"]["param_groups"][0]["lr"] == pytest.approx(3e-5)
    assert saved["setup"]["rl_lr"] == pytest.approx(3e-5) and saved["setup"]["dataset_budget"] == budget



def test_seen_positions_ignore_move_counters_and_forget_the_oldest():
    seen = SeenPositions(window=2)
    assert seen.add(START) and not seen.add(START.replace(" 0 1", " 4 9"))  # Same position, later in a game.
    assert seen.add(START.replace(" w ", " b "))  # Other side to move: a different position.
    assert seen.add("8/8/8/8/8/8/8/K6k w - - 0 1")  # A third position pushes the first out of the window.
    assert seen.add(START)


def test_each_position_pairs_the_best_move_with_rejected_alternatives(encoder):
    moves = ["e2e4", "d2d4", "g1f3", "c2c4", "b1c3"]
    scores = [0.50, 0.60, 0.55, 0.58, 0.45]
    blunder = {"fen": START, "moves": moves, "p_win": scores, "chosen": "b1c3", "regret": 0.15}
    best = {**blunder, "chosen": "d2d4", "regret": 0.0}
    boards, values, mistakes, regrets = game_pairs(encoder, [blunder, best], 0.05, np.random.default_rng(0),
                                                   alternatives=10)
    # Five moves: the best against all four others in each row, the chosen move first.
    assert len(boards) == 8 and mistakes.tolist() == [True] + [False] * 7
    assert regrets.tolist() == pytest.approx([0.15] + [0.0] * 7)  # Only the model's own move is oversampled.
    assert all(pair[0] == pytest.approx(0.6) for pair in values)
    assert sorted(round(float(pair[1]), 2) for pair in values[:4]) == [0.45, 0.5, 0.55, 0.58]
    assert sorted(round(float(pair[1]), 2) for pair in values[4:]) == [0.45, 0.5, 0.55, 0.58]
    # Fewer alternatives than moves: the chosen move plus random others.
    boards, _, mistakes, _ = game_pairs(encoder, [blunder], 0.05, np.random.default_rng(0), alternatives=2)
    assert len(boards) == 2 and mistakes.tolist() == [True, False]


def test_alternatives_follow_the_models_own_ranking(encoder):
    moves = ["e2e4", "d2d4", "g1f3", "c2c4", "b1c3"]
    row = {"fen": START, "moves": moves, "p_win": [0.50, 0.60, 0.55, 0.58, 0.45], "chosen": "e2e4", "regret": 0.1,
           # The model liked e2e4 (played), then b1c3 and g1f3; c2c4 it never scored.
           "model_values": [0.9, 0.2, 0.5, float("nan"), 0.7]}
    _, values, mistakes, _ = game_pairs(encoder, [row], 0.05, np.random.default_rng(0), alternatives=3)
    # The chosen move, then the rejected moves the model rated highest: b1c3 (0.45), g1f3 (0.55).
    assert [round(float(pair[1]), 2) for pair in values] == [0.5, 0.45, 0.55] and mistakes.tolist() == [True, False, False]
