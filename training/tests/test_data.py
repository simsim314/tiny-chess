import json

import chess
import numpy as np
import pytest

from chess_tiny.data import decode_board, encode_board, parse_pgns


def write_pgn(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.mark.parametrize("fen", [
    chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 49 127",
    "7k/8/8/8/8/8/8/N6K b - - 12 3",
    "7k/8/8/1pP5/8/8/8/7K w - b6 0 41",
])
def test_all_fen_fields_round_trip(fen):
    board = chess.Board(fen)
    assert board.is_valid()
    assert decode_board(encode_board(board)).fen(en_passant="fen") == fen


def test_only_player_moves_and_no_duplicate_games(tmp_path):
    text = '''[Event "White game"]
[Site "https://lichess.org/abcdefgh"]
[Date "2026.11.19"]
[White "SimSim314"]
[Black "Other"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *

[Event "Black game"]
[Site "https://lichess.org/ijklmnop"]
[Date "2026.11.19"]
[White "Other"]
[Black "simsim314"]
[Result "*"]

1. d4 d5 2. c4 e6 *
'''
    first = write_pgn(tmp_path, "first.pgn", text)
    second = write_pgn(tmp_path, "second.pgn", text)
    output = tmp_path / "data.npz"
    report = parse_pgns([first, second], output)
    assert report["counts"]["duplicate_games"] == 2
    assert report["counts"]["unique_games"] == 2
    with np.load(output, allow_pickle=False) as rows:
        assert rows["turn"].tolist() == [0, 0, 1, 1]
        assert rows["from_square"].tolist() == [chess.E2, chess.G1, chess.D7, chess.E7]
        assert rows["to_square"].tolist() == [chess.E4, chess.F3, chess.D5, chess.E6]
        assert decode_board({key: rows[key][1] for key in encode_board(chess.Board())}).piece_at(chess.E5) == chess.Piece(chess.PAWN, chess.BLACK)
        assert json.loads(str(rows["metadata"]))["player"] == "simsim314"


def test_underpromotion_skips_only_target_and_replays_actual_piece(tmp_path):
    text = '''[Event "Underpromotion"]
[White "simsim314"]
[Black "Other"]
[SetUp "1"]
[FEN "7k/P7/8/8/8/8/8/7K w - - 0 1"]
[Result "*"]

1. a8=N Kh7 2. Nc7 Kh6 3. Ne6 *

[Event "Opponent underpromotion"]
[White "simsim314"]
[Black "Other"]
[SetUp "1"]
[FEN "7k/8/8/8/8/8/p7/7K b - - 0 1"]
[Result "*"]

1... a1=N 2. Kh2 Kh7 3. Kh3 *

[Event "Queen promotion"]
[White "simsim314"]
[Black "Other"]
[SetUp "1"]
[FEN "7k/P7/8/8/8/8/8/7K w - - 0 1"]
[Result "*"]

1. a8=Q+ *
'''
    output = tmp_path / "data.npz"
    report = parse_pgns([write_pgn(tmp_path, "games.pgn", text)], output)
    assert report["counts"]["unique_games"] == 3
    assert report["counts"]["underpromotion_moves"] == 2
    assert report["counts"]["player_underpromotions_skipped"] == 1
    with np.load(output) as rows:
        assert len(rows["turn"]) == 5
        assert rows["from_square"].tolist() == [chess.A8, chess.C7, chess.H1, chess.H2, chess.A7]
        assert rows["pieces"][0, chess.A8] == chess.KNIGHT
        assert rows["pieces"][1, chess.C7] == chess.KNIGHT
        assert rows["pieces"][2, chess.A1] == 6 + chess.KNIGHT
        assert rows["promotion"].tolist() == [0, 0, 0, 0, chess.QUEEN]


def test_same_replay_different_lichess_ids_are_distinct_games(tmp_path):
    text = '''[Site "https://lichess.org/abcdefgh"]
[White "simsim314"]
[Black "Other"]

1. e4 e5 *

[Site "https://lichess.org/ijklmnop"]
[White "simsim314"]
[Black "Other"]

1. e4 e5 *
'''
    report = parse_pgns([write_pgn(tmp_path, "games.pgn", text)], tmp_path / "data.npz")
    assert report["counts"]["unique_games"] == 2


