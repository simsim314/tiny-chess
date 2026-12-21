from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from random import Random

from chess_tiny.experiments.beam_engine import BeamEngine, Expander, OPEN, MATED, DRAWN
from chess_tiny.king_capture import compile_generator
from chess_tiny.train_expert_value import ChildEncoder

# Token values: 1-6 white P N B R Q K, 7-12 black, 13 en passant, 14/15 castling rooks.
WORTH = torch.tensor([0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0, 0, 5, -5], dtype=torch.float32)


class Material(torch.nn.Module):
    """A stand-in value model: the side to move's material lead, squashed to a win probability."""

    def values(self, positions):
        white_lead = WORTH[positions[:, :64].long()].sum(dim=1)
        lead = torch.where(positions[:, 64].bool(), -white_lead, white_lead)
        return torch.sigmoid(0.5 * lead)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    library = tmp_path_factory.mktemp("beam") / "beam_moves.so"
    compile_generator(library, Path("chess_tiny/experiments/beam_moves.c"))
    return library


@pytest.fixture(scope="module")
def engine(library):
    return BeamEngine(Material(), library, "cpu", beam=50, iterations=6)


def test_expander_matches_python_chess_and_the_training_encoder(library, tmp_path):
    """Legal moves as python-chess has them (queen promotions only), tokens as the training encoder writes them."""
    compile_generator(tmp_path / "pairs.so", Path("chess_tiny/expert_pairs.c"))
    encoder, expander, rng = ChildEncoder(tmp_path / "pairs.so"), Expander(library), Random(7)
    import pyarrow as pa
    fens = ["r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1",  # Castling rules.
            "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1",  # En passant would expose the king: illegal.
            "1k6/P7/8/8/8/8/8/4K3 w - - 0 1", "7k/8/8/8/8/8/8/6RK b - - 0 1"]
    for _ in range(40):  # And positions from random games.
        board = chess.Board()
        for _ in range(rng.randint(1, 120)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        fens.append(board.fen())
    checked = 0
    for fen in fens:
        board = chess.Board(fen)
        legal = sorted(m.from_square * 64 + m.to_square for m in board.legal_moves if m.promotion in (None, chess.QUEEN))
        grown = expander(expander.board(fen)[None])
        tokens, moves, status = grown["tokens"], grown["moves"], grown["status"]
        assert sorted(moves.tolist()) == legal, fen
        if not legal:
            assert status[0] == (MATED if board.is_checkmate() else DRAWN), fen
            continue
        assert status[0] == (DRAWN if board.is_insufficient_material() else OPEN), fen
        if status[0] != OPEN:
            continue
        ucis = [chess.Move(m // 64, m % 64, promotion=chess.QUEEN if board.piece_type_at(m // 64) == chess.PAWN
                           and chess.square_rank(m % 64) in (0, 7) else None).uci() for m in moves.tolist()]
        reference, _, _ = encoder(pa.table({"fen": [fen], "moves": [ucis], "p_win": [[0.0] * len(ucis)]}))
        assert (reference == tokens).all(), fen
        checked += 1
    assert checked > 30


def test_back_up_is_minimax_for_each_side_with_path_regret():
    # Root -> A, B (root's side moves); A -> a1, a2 and B -> b1, b2 (the opponent moves).
    tree = {"parent": np.array([-1, 0, 0, 1, 1, 2, 2]), "depth": np.array([0, 1, 1, 2, 2, 2, 2]),
            "value": np.array([0.5, 0.8, 0.4, 0.9, 0.2, 0.6, 0.7], dtype=np.float32),
            "child_start": np.array([1, 3, 5, 0, 0, 0, 0]), "child_count": np.array([2, 2, 2, 0, 0, 0, 0])}
    backed, regret = BeamEngine.back_up(tree)
    # The opponent picks its best reply (lowest for the root): A is worth 0.2, B 0.6; the root picks B.
    assert backed[1:3] == pytest.approx([0.2, 0.6]) and backed[0] == pytest.approx(0.6)
    assert regret == pytest.approx([0, 0.4, 0, 0.4 + 0.7, 0.4, 0, 0.1])


@pytest.mark.parametrize(("fen", "trap"), [
    ("6k1/8/4p3/3r4/8/8/8/3Q2K1 w - - 0 1", "d1d5"),  # Qxd5 exd5 loses the queen for a rook.
    ("3q2k1/8/8/8/3R4/4P3/8/6K1 b - - 0 1", "d8d4"),  # The same for Black: ...Qxd4 exd4.
])
def test_each_side_expects_the_best_reply(engine, fen, trap):
    board = chess.Board(fen)
    result = engine.search(board)
    # One ply alone grabs the rook; the search sees the recapture, as the side to move chooses its own best.
    greedy = max(board.legal_moves, key=lambda move: material_after(board, move))
    assert greedy.uci() == trap and result["move"] != trap
    assert result["move"][:2] == trap[:2]  # The attacked queen steps away instead.
    assert result["win_probability"] > 0.7
    captured = next(entry for entry in result["root_moves"] if entry["san"] == board.san(chess.Move.from_uci(trap)))
    assert captured["win_probability"] < 0.5


def material_after(board, move):
    board = board.copy()
    board.push(move)
    worth = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    side = not board.turn
    return sum(worth[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())


@pytest.mark.parametrize(("fen", "mate"), [
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"),
    ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),
])
def test_finds_mate_for_either_side(engine, fen, mate):
    result = engine.search(chess.Board(fen))
    assert result["move"] == mate and result["win_probability"] == 1.0 and result["reason"] == "won"
    assert result["mate_in"] == 1 and result["iterations"] == 1  # Seen as the checking move is generated.
    assert result["line"][0].endswith("#")


def test_beam_converges_on_the_revealed_move(engine):
    result = engine.search(chess.Board("6k1/8/4p3/3r4/8/8/8/3Q2K1 w - - 0 1"))
    if result["reason"] == "converged":
        assert list(result["beam_first_moves"]) == [result["san"]]
    assert result["iterations"] <= 6 and result["nodes"] > 1


def test_single_legal_move_and_no_moves(engine):
    only = chess.Board("7k/8/8/8/8/8/8/6RK b - - 0 1")  # The rook takes g8 and g7: Kh7 is the only move.
    assert [move.uci() for move in only.legal_moves] == ["h8h7"]
    result = engine.search(only)
    assert result["move"] == "h8h7" and result["reason"] == "converged" and result["iterations"] == 1
    assert engine.search(chess.Board("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1")) is None  # Checkmated: nothing to search.


def test_mate_distance_prefers_the_shortest_mate_and_the_longest_defence(engine):
    # Rh8 mates at once; many other moves mate in two. The nearer mate is worth more.
    result = engine.search(chess.Board("k7/8/1K6/8/8/8/8/7R w - - 0 1"))
    assert result["move"] == "h1h8" and result["mate_in"] == 1
    # No mate in one here: the search finds a mate in two (Kc7 or Kb6, then a rook mate).
    result = engine.search(chess.Board("k7/8/2K5/8/8/8/8/7R w - - 0 1"))
    assert result["reason"] == "won" and result["mate_in"] == 2 and result["move"] in {"c6c7", "c6b6"}
    assert result["line"][-1].endswith("#") and len(result["line"]) == 3
    # The side being mated knows it: after Kb8 or d4, Rh8 mates.
    result = engine.search(chess.Board("k7/8/1K6/3p4/8/8/8/7R b - - 0 1"))
    assert result["reason"] == "lost" and result["mate_in"] == -1 and result["move"] in {"a8b8", "d5d4"}
    assert result["win_probability"] == 0.0


def queen_shuffle(plies):
    board = chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")
    for uci in ["a1a2", "e8d8", "a2a1", "d8e8"][:plies]:
        board.push_uci(uci)
    return board


def test_the_side_ahead_avoids_a_repetition(engine):
    board = queen_shuffle(4)  # Back to the start: Qa2 would repeat the position after White's first move.
    result = engine.search(board)
    values = {entry["san"]: entry["win_probability"] for entry in result["root_moves"]}
    assert values["Qa2"] == 0.5 and result["san"] != "Qa2" and result["win_probability"] > 0.9


def test_the_side_behind_heads_for_a_repetition(engine):
    board = queen_shuffle(3)  # Black to move, a queen down: Ke8 repeats the starting position.
    result = engine.search(board)
    assert result["move"] == "d8e8" and result["win_probability"] == 0.5
    # Without the game's history the same position is just lost.
    alone = engine.search(chess.Board(board.fen()))
    assert alone["win_probability"] < 0.1


def test_fifty_moves_make_every_quiet_move_a_draw(engine):
    result = engine.search(chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 99 80"))
    assert {entry["win_probability"] for entry in result["root_moves"]} == {0.5}


def test_max_depth_caps_the_search(library):
    """Positions at the depth cap are scored but never expanded: the search runs out of shallower positions."""
    board = chess.Board("6k1/8/4p3/3r4/8/8/8/3Q2K1 w - - 0 1")
    free = BeamEngine(Material(), library, "cpu", beam=50, iterations=20).search(board)
    capped = BeamEngine(Material(), library, "cpu", beam=50, iterations=20, max_depth=3).search(board)
    assert free["depth"] > 3
    assert capped["depth"] == 3 and capped["reason"] in ("capped", "converged")


class Jittered(Material):
    """Material plus a tiny fixed position-dependent term: no exact ties, as with a real network."""

    weights = torch.randn(65, 16, generator=torch.Generator().manual_seed(7))

    def values(self, positions):
        jitter = torch.sin(self.weights[torch.arange(65), positions.long() % 16].sum(dim=1)) * 1e-3
        return (super().values(positions) + jitter).clamp(0, 1)


def test_full_depth_reads_the_main_line_to_the_cap(library):
    """A small beam converges early; with full_depth it reads on, and converges only with its line at the cap."""
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    for cap in (3, 4, 5):
        quick = BeamEngine(Jittered(), library, "cpu", beam=2, iterations=30, max_depth=cap).search(board)
        full = BeamEngine(Jittered(), library, "cpu", beam=2, iterations=30, max_depth=cap, full_depth=True).search(board)
        assert full["nodes"] > quick["nodes"] and full["depth"] >= min(cap, 4)
        if full["reason"] == "converged":
            assert len(full["line"]) == cap
