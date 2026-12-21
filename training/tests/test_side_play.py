import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")
chess = pytest.importorskip("chess")

from chess_tiny.expert_value import TopExpertsWithMoves
from chess_tiny.king_capture import compile_generator
from chess_tiny.side_play import (SidePlay, SideValuePlayer, backfill_elo_history, decision_stats, game_pairs,
                                  join_side_rows, label_choice, parse_top, performance_rating, read_games,
                                  training_rows)
from chess_tiny.stockfish_rl import STOCKFISH, UCIEngine
from chess_tiny.train_expert_value import train_expert_value
from chess_tiny.train_side_moves import MoveListEncoder, take_rows, train_side_moves
from test_expert_value import ROWS, table

needs_stockfish = pytest.mark.skipif(not STOCKFISH.exists(), reason="Stockfish 14.1 is not installed")
ITALIAN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    library = tmp_path_factory.mktemp("play") / "expert_pairs.so"
    compile_generator(library, Path("chess_tiny/expert_pairs.c"))
    return MoveListEncoder(library)


def small(seed=0):
    torch.manual_seed(seed)
    return TopExpertsWithMoves(experts=8, embedding=16, width=8, layers=3, bins=8, move_width=6, taps=2,
                               hidden=4).eval()


def test_the_player_takes_the_side_top_then_the_value_nets_best_of_five(encoder):
    model = small(3)
    board = chess.Board(ITALIAN)
    choice = SideValuePlayer(model, encoder).choose([board, chess.Board()])[0]
    moves = [move.uci() for move in board.legal_moves]
    bundle = encoder(table([(ITALIAN, moves, [0.5] * len(moves))]))[0]
    tensors = [torch.from_numpy(bundle[key]) for key in ("parents", "children")]
    with torch.no_grad():
        q = model.move_values(*tensors, torch.from_numpy(bundle["groups"].astype(np.int64))).numpy()
        order = np.argsort(-q, kind="stable")
        value = 1 - model.values(tensors[1][order[:5]]).numpy()
    assert choice["moves"] == [moves[i] for i in order[:10]] and choice["value_moves"] == choice["moves"][:5]
    assert choice["side_q"] == pytest.approx(q[order[:10]].tolist(), abs=1e-6)
    assert choice["value_q"] == pytest.approx(value.tolist(), abs=1e-6)
    assert choice["chosen"] == choice["value_moves"][int(np.argmax(value))]


def test_each_game_has_its_own_side_and_value_tops(encoder):
    assert parse_top("1-16") == [1, 16] and parse_top(10) == [10, 10] and parse_top([3, 4]) == [3, 4]
    with pytest.raises(ValueError):
        parse_top("0-4")
    model = small(3)
    boards = [chess.Board(ITALIAN), chess.Board(), chess.Board(ITALIAN)]
    wide, narrow, one = SideValuePlayer(model, encoder).choose(boards, [(2, 6), (7, 1), (1, 1)])
    full = SideValuePlayer(model, encoder, side_top=16, value_top=16).choose(boards[:1])[0]
    # Labelled: the side net's best max(side_top, value_top); the value net chooses from its best value_top.
    assert wide["moves"] == full["moves"][:6] and wide["value_moves"] == full["moves"][:6]
    assert (wide["side_top"], wide["value_top"]) == (2, 6)
    assert len(narrow["moves"]) == 7 and narrow["value_moves"] == narrow["moves"][:1] == [narrow["chosen"]]
    assert one["moves"] == [one["chosen"]] == full["moves"][:1]
    labels = {move: 0.5 + 0.01 * i for i, move in enumerate(wide["moves"])}
    row = training_rows(encoder, [(wide, labels)])[0]
    assert len(row["children"]) == 2 and len(row["pair_boards"]) == 10  # Side: its 2; value: best of 6 vs 5.
    import chess_tiny.train_side_moves as trainer
    cursor = {"play": {"games": 9}, "best_elo": 1300.0, "best_elo_games": 9, "positions": 5}
    assert trainer.switch_play_folder(cursor, "play") == "play" and cursor["best_elo"] == 1300.0
    trainer.switch_play_folder(cursor, "play-random-tops")
    assert cursor == {"positions": 5, "play_folder": "play-random-tops"}  # A fresh rating and records.
    cursor.update(best_elo=1290.0, best_elo_games=900)
    assert trainer.switch_records(cursor, "best-elo") == "best-elo" and cursor["best_elo"] == 1290.0
    trainer.switch_records(cursor, "best-elo-2026-12-01")  # A new top 10 from the next report's game count.
    assert "best_elo" not in cursor and cursor["records_from_games"] is None
    trainer.switch_records(cursor, "best-elo-2026-12-01")
    assert cursor["records_from_games"] is None and cursor["records_folder"] == "best-elo-2026-12-01"


def test_decisions_give_side_rows_and_value_pairs(encoder):
    choice = {"fen": ITALIAN, "moves": ["b1c3", "f1b5", "c2c3", "d2d4", "d2d3", "f1c4"],
              "value_moves": ["b1c3", "f1b5", "c2c3"], "chosen": "f1b5"}
    labels = {"b1c3": 0.55, "f1b5": 0.52, "c2c3": 0.6, "d2d4": 0.7, "f1c4": 0.4}  # d2d3 missing: dropped.
    stats = decision_stats(choice, labels)
    assert stats["play_regret"] == pytest.approx(0.18) and stats["play_side_regret"] == pytest.approx(0.15)
    assert stats["play_value_regret"] == pytest.approx(0.08) and stats["play_best_chosen"] == 0.0
    assert stats["play_best_in_value_moves"] == 0.0
    row = training_rows(encoder, [(choice, labels)])[0]
    assert len(row["children"]) == 5 and row["values"].tolist() == pytest.approx([0.55, 0.52, 0.6, 0.7, 0.4])
    # Value pairs: Stockfish's best of the value net's 3 (c2c3) first, then each other one.
    assert row["pair_values"].tolist() == pytest.approx([0.6, 0.55, 0.6, 0.52])
    expected = encoder(table([(ITALIAN, ["c2c3", "b1c3"], [0.6, 0.55])]))[0]["children"]
    assert np.array_equal(row["pair_boards"][:2], expected)
    dataset = encoder(table([ROWS[0], ROWS[1]]))[0]
    joined = join_side_rows(take_rows(dataset, 0, 2), [row, row])
    assert len(joined["parents"]) == 4 and joined["groups"][-1] == 3 and len(joined["values"]) == len(joined["groups"])
    boards, values, decisions = game_pairs([row, row])
    assert boards.shape == (8, 65) and len(values) == 8 and decisions.tolist() == [0, 0, 1, 1]


@needs_stockfish
def test_stockfish_scores_every_side_move_not_only_the_best():
    engine = UCIEngine(STOCKFISH, 16)
    try:
        choice = {"fen": ITALIAN, "moves": ["b1c3", "f1b5", "c2c3", "d2d4", "d2d3", "f1c4", "a2a3", "h2h3",
                                            "a2a4", "f1d3"]}
        labels = label_choice(engine, choice, movetime=10)
        assert set(labels) == set(choice["moves"])
        assert all(0 < value < 1 for value in labels.values())
        # The engine's MultiPV follows the list: a shorter list next time still scores every move.
        labels = label_choice(engine, {"fen": chess.Board().fen(), "moves": ["e2e4", "a2a3"]}, movetime=10)
        assert set(labels) == {"e2e4", "a2a3"} and labels["e2e4"] > labels["a2a3"]
    finally:
        engine.quit()


@needs_stockfish
def test_games_fill_a_paced_buffer_and_rate_the_player(encoder, tmp_path):
    play = SidePlay(lambda: small(4), encoder, tmp_path / "play", games=2, label_workers=1, opponent_workers=1,
                    replay=2.0, capacity=100, max_plies=8, opening_plies=2, seed=5)
    play.start()
    try:
        deadline = time.monotonic() + 60
        while play.stats()["play_games"] < 3 and time.monotonic() < deadline:
            time.sleep(0.2)
        stats = play.stats()
        assert stats["play_games"] >= 3 and stats["play_labelled"] >= 3 and "play_regret" in stats
        assert stats["play_elo"] != 1725 and stats["play_elo_running"] != 1725
        with play.lock:
            credit, size = play.credit, len(play.buffer)
        drawn = play.take(10 ** 6)
        assert len(drawn) == min(int(credit), size)  # Paced: never more than the credit allows.
        assert {"parent", "children", "values", "pair_boards", "pair_values"} <= set(drawn[0])
        play.sync(small(9))
        assert torch.equal(play.model.read[0].weight, small(9).read[0].weight)
    finally:
        play.close()
    games = [json.loads(line) for line in (tmp_path / "play" / "games.jsonl").read_text().splitlines()]
    assert len(games) >= 3 and all("elo" in game and "window_elo" in game and game["moves"] for game in games)
    again = SidePlay(lambda: small(4), encoder, tmp_path / "play", games=1, label_workers=1, opponent_workers=1, seed=6)
    try:  # A restart keeps the window of finished games.
        assert again.stats()["play_recent_games"] == len(games)
    finally:
        again.close()
    labels = pq.read_table(tmp_path / "play" / "labels").to_pylist()
    assert labels and all(len(row["moves"]) == len(row["p_win"]) for row in labels)


@needs_stockfish
def test_the_trainer_mixes_games_into_the_joint_phase(tmp_path, monkeypatch):
    import chess_tiny.train_side_moves as trainer
    monkeypatch.setattr(trainer, "RECENT_GAMES", 1)  # Records from the first finished game on.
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
    output = tmp_path / "side"
    play = dict(play_from=8, play_games=2, play_label_workers=1, play_opponent_workers=1, play_movetime=5,
                play_side_top="1-16", play_value_top="1-16", play_folder="play-random", play_opponents=["1:1:1675"], play_elo_k=16, play_replay=4,
                play_share=0.5, play_capacity=100)
    arguments = dict(data=data, init=pretrain / "last.pt", output=output, frozen_positions=8, joint_positions=4000,
                     side_batch=4, side_lr=1e-3, joint_lr=None, terminal_lr=1e-4, pair_weight=1000.0, device="cpu",
                     seed=7, eval_seconds=1e9, resume=False, rank_share=0.05, pick_share=0.2, **play)
    assert train_side_moves(SimpleNamespace(**arguments)) == "completed"
    progress = json.loads((output / "progress.json").read_text())
    config = json.loads((output / "config.json").read_text())
    saved = torch.load(output / "last.pt", weights_only=True)
    assert config["play"]["from"] == 8 and config["play"]["value_top"] == [1, 16]
    assert progress["play_started_at"] >= 8 and progress["play_labelled"] > 0
    assert saved["cursor"]["play"]["labelled"] > 0 and saved["cursor"]["play"]["games"] >= 0
    assert pq.read_table(output / "play-random" / "labels").num_rows > 0  # Flushed on close.
    played = [json.loads(line) for line in (output / "play-random" / "games.jsonl").read_text().splitlines()]
    assert all(1 <= game["side_top"] <= 16 and 1 <= game["value_top"] <= 16 for game in played)
    assert config["rank_share"] == 0.05 and config["pick_share"] == 0.2 and saved["cursor"]["rank"]["side"]["hinge"] is not None
    records = [json.loads(line) for line in (output / "play-random" / "best-elo" / "records.jsonl").read_text().splitlines()]
    elos = [record["elo"] for record in records]
    assert elos == sorted(elos) and len(set(elos)) == len(elos)  # Only new highs are saved.
    kept = sorted((output / "play-random" / "best-elo").glob("elo-*.pt"))
    assert 1 <= len(kept) <= trainer.RECORDS_KEPT and saved["cursor"]["best_elo"] == elos[-1]
    best = torch.load(output / "play-random" / "best-elo" / f"elo-{elos[-1]:.0f}-games-{records[-1]['games']}.pt", weights_only=True)
    assert best["record"]["elo"] == elos[-1] and set(best["model"]) == set(saved["model"])
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert any("side_rank_share" in event for event in events) and "side_holdout_top4" in progress
    # A resume can extend the run: the new budget is kept and training continues to it.
    longer = {**arguments, "resume": True, "position_budget": 4400}
    assert train_side_moves(SimpleNamespace(**longer)) == "completed"
    again = torch.load(output / "last.pt", weights_only=True)
    assert again["setup"]["position_budget"] == 4400 and again["setup"]["joint_positions"] == 4400 - 8
    assert again["cursor"]["positions"] >= 4400 > saved["cursor"]["positions"]


def test_the_rating_is_the_performance_over_the_window(tmp_path):
    # Half the points against 1725 is 1725; 4 wins in 500 against 1725 is about 1725 - 400 log10(124).
    assert performance_rating([1, 0] * 10, [1725] * 20) == pytest.approx(1725, abs=0.01)
    assert performance_rating([1] * 4 + [0] * 496, [1725] * 500) == pytest.approx(1725 - 400 * np.log10(124), abs=0.01)
    assert performance_rating([0] * 5, [1725] * 5) == pytest.approx(0, abs=0.01) and performance_rating([], []) is None
    folder = tmp_path / "play"
    folder.mkdir()
    lines = [json.dumps({"score": float(i % 2), "opponent_elo": 1700, "opening_plies": 2, "moves": ["e2e4"] * 10})
             for i in range(250)]
    (folder / "games.jsonl").write_text("\n".join(lines) + "\n" + '{"score": 1, "cut')  # Last line cut by a crash.
    assert len(read_games(folder / "games.jsonl")) == 250 and read_games(folder / "games.jsonl", 3)[0]["plies"] == 8
    backfill_elo_history(folder, window=150, every=100)
    history = [json.loads(line) for line in (folder / "elo-history.jsonl").read_text().splitlines()]
    assert [row["games"] for row in history] == [100, 200] and history[1]["window"] == 150
    assert history[0]["elo"] == pytest.approx(1700, abs=0.01)
