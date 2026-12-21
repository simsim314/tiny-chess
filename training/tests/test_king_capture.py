from random import Random

import chess
import pytest

from chess_tiny.king_capture import KingCapture, compile_generator


def move_id(uci):
    move = chess.Move.from_uci(uci)
    return move.from_square * 64 + move.to_square


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    library = tmp_path_factory.mktemp("king-capture") / "engine.so"
    compile_generator(library)
    return KingCapture(library)


def test_king_capture_appears_alongside_other_moves(engine):
    fen = "8/8/8/4k3/4K3/8/P7/8 w - - 0 1"
    capture = move_id("e4e5")
    taken = list(engine.rollout(fen, 3, Random(0), miss_rate=0))
    assert capture in taken[0].moves
    assert move_id("a2a3") in taken[0].moves
    assert taken[0].played_move == capture
    assert taken[0].kings_touching
    assert taken[1].moves == ()
    assert len(taken) == 2
    assert "k" not in taken[1].fen.split()[0]

    missed = list(engine.rollout(fen, 1, Random(0), miss_rate=1))
    assert missed[0].missed_king_capture
    assert capture in missed[0].moves
    assert missed[0].played_move != capture
    assert "k" in missed[1].fen.split()[0]


@pytest.mark.parametrize(("fen", "uci", "result"), [
    ("k3r3/8/8/8/8/8/P7/4K3 w - - 0 1", "a2a3", "k3r3/8/8/8/8/P7/8/4K3 b - - 0 1"),
    ("4k2r/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1c1", "4k2r/8/8/8/8/8/8/2KR3R b - - 1 1"),
    ("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", "k3r3/8/3P4/8/8/8/8/4K3 b - - 0 1"),
    ("1k6/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8", "1Q6/8/8/8/8/8/8/4K3 b - - 0 1"),
])
def test_special_moves(engine, fen, uci, result):
    board = engine.parse(fen)
    move = move_id(uci)
    assert engine.moves(board).count(move) == 1
    assert engine.format(engine.play(board, move)) == result


@pytest.mark.parametrize(("fen", "castles"), [
    ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),
    ("4k3/8/8/8/8/8/8/R3K2R b KQ - 0 1", set()),  # Black has no rights here.
    ("4k3/8/8/8/1b6/8/8/R3K2R w KQ - 0 1", set()),  # Bishop checks: no castling out of check.
    ("4k3/8/8/8/8/3n4/8/R3K2R w KQ - 0 1", set()),  # Knight check.
    ("4k3/8/8/8/8/8/5p2/R3K2R w KQ - 0 1", set()),  # Pawn check.
    ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),
    ("4k3/8/8/8/8/8/4r3/R3K2R w KQ - 0 1", set()),  # Rook check from next door.
    ("4k3/8/8/8/8/8/3P4/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),  # A white pawn does not check its own king.
    ("4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1c1"}),  # Rook hits f1: no castling through attack.
    ("4k1r1/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1c1"}),  # Rook hits g1: no castling into attack.
    ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),
    ("3rk3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1"}),  # Rook hits d1.
    ("2r1k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1"}),  # Rook hits c1.
    ("1r2k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),  # Only b1 attacked: queenside is fine.
    ("4k3/8/8/8/8/8/6p1/R3K2R w KQ - 0 1", {"e1c1"}),  # Pawn on g2 hits f1.
    ("4k3/8/8/8/8/4n3/8/R3K2R w KQ - 0 1", set()),  # Knight on e3 hits d1 and f1.
    ("4k3/8/b7/8/8/8/8/R3K2R w KQ - 0 1", {"e1c1"}),  # Bishop on a6 hits f1.
    ("4k3/8/8/7b/8/8/8/R3K2R w KQ - 0 1", {"e1g1"}),  # Bishop on h5 hits d1.
    ("4k3/8/7b/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1"}),  # Bishop on h6 hits c1.
    ("4k3/8/b7/8/8/8/4P3/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),  # The bishop is blocked on e2.
    ("4k3/8/1q6/8/8/8/8/R3K2R w KQ - 0 1", {"e1c1"}),  # Queen on b6 hits g1 diagonally (b1 only).
    ("4k3/8/8/8/q7/8/8/R3K2R w KQ - 0 1", {"e1g1"}),  # Queen on a4 hits d1 diagonally.
    ("4kq2/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1c1"}),  # Queen on f8 hits f1 down the file.
    ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),
    ("8/8/8/8/8/8/6k1/R3K2R w KQ - 0 1", {"e1c1"}),  # Enemy king on g2 hits f1 and g1.
    ("r3k2r/8/8/8/8/B7/8/6K1 b kq - 0 1", {"e8c8"}),  # Bishop on a3 hits f8.
    ("r3k2r/8/8/Q7/8/8/8/6K1 b kq - 0 1", {"e8g8"}),  # Queen on a5 hits d8 diagonally.
    ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),
    ("r3k2r/8/8/8/8/8/8/5RK1 b kq - 0 1", {"e8c8"}),  # Rook on f1 hits f8.
    ("r3k2r/8/8/8/8/8/8/3R2K1 b kq - 0 1", {"e8g8"}),  # Rook on d1 hits d8.
    ("k3r3/8/8/8/8/8/4N3/R3K2R w KQ - 0 1", {"e1g1", "e1c1"}),  # The check is blocked.
    ("r3k2r/8/8/8/8/8/8/4R1K1 b kq - 0 1", set()),  # Black in check.
    ("r3k2r/8/8/8/8/8/8/6K1 b kq - 0 1", {"e8g8", "e8c8"}),
])
def test_regular_castling_rules(engine, fen, castles):
    king = chess.Board(fen).king(chess.Board(fen).turn)
    moves = {move for move in engine.moves(engine.parse(fen)) if move // 64 == king}
    assert {uci for uci in ("e1g1", "e1c1", "e8g8", "e8c8") if move_id(uci) in moves} == castles
    standard = {move.uci() for move in chess.Board(fen).legal_moves if chess.Board(fen).is_castling(move)}
    assert standard == castles  # Same answer as regular chess.


class ReferenceBoard(chess.Board):
    """python-chess pseudo-legal moves: check is ignored, but castling keeps the regular rules."""


def test_move_lists_against_reference(engine):
    rng = Random(42)
    for _ in range(20):
        game = chess.Board()
        for _ in range(50):
            fen = game.fen(en_passant="fen")
            for position in engine.rollout(fen, rng.randint(1, 3), rng, seek_contact=True):
                reference = ReferenceBoard(position.fen)
                expected = set()
                if reference.king(chess.WHITE) is not None and reference.king(chess.BLACK) is not None:
                    expected = {move.from_square * 64 + move.to_square for move in reference.pseudo_legal_moves
                                if move.promotion in (None, chess.QUEEN)}
                assert len(position.moves) == len(expected)
                assert set(position.moves) == expected, position.fen
            standard_moves = list(game.legal_moves)
            if not standard_moves:
                break
            game.push(rng.choice(standard_moves))
