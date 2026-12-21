from argparse import Namespace
import json

import chess
import pytest

from chess_tiny.experiments.beam_engine import BeamEngine
from chess_tiny.experiments.beam_play import Player, legal_targets, outcome
from test_beam_engine import Material, library  # noqa: F401 (fixture)

FOOLS_MATE = ["f2f3", "e7e5", "g2g4", "d8h4"]
SETUPS = [{"key": "1ply", "beam": 2, "depth": 1, "elo": 1290, "margin": 130, "games": 102, "source": "t"},
          {"key": "3x3", "beam": 3, "depth": 3, "elo": 1773, "margin": 80, "games": 101, "source": "t"},
          {"key": "beam100", "beam": 100, "depth": None, "elo": 1995, "margin": 130, "games": 40, "source": "t"}]


@pytest.fixture
def player(tmp_path):
    setups = tmp_path / "setups.json"
    setups.write_text(json.dumps({"checkpoint": str(tmp_path / "x.pt"), "setups": SETUPS}))
    args = Namespace(setups=setups, iterations=6, device="cpu", scratch=tmp_path)
    return Player(args, model=Material())


def test_the_engine_replies_only_on_its_turn(player):
    first = player.state({"moves": ["e2e4"], "human": "white", "setup": "3x3"})
    assert len(first["moves"]) == 2 and first["turn"] == "white" and first["engine"]["setup"] == "3x3"
    assert first["san"][0] == "e4" and first["last"] == [first["moves"][1][:2], first["moves"][1][2:4]]
    assert "level" not in first and "rated" not in first  # No adapting level any more.
    quiet = player.state({"moves": ["e2e4"], "human": "white", "think": False})
    assert quiet["moves"] == ["e2e4"] and quiet["engine"] is None and quiet["turn"] == "black"
    opening = player.state({"moves": [], "human": "black"})
    assert len(opening["moves"]) == 1 and opening["engine"]["setup"] == "3x3"  # The default: nearest 1700.


def test_each_setup_searches_as_rated(player):
    assert player.engine("1ply").max_depth == 1
    assert (player.engine("3x3").beam, player.engine("3x3").max_depth, player.engine("3x3").full_depth) == (3, 3, True)
    wide = player.engine("beam100")
    assert (wide.beam, wide.max_depth, wide.full_depth) == (100, None, False)
    one = player.state({"moves": ["e2e4"], "human": "white", "setup": "1ply"})["engine"]
    assert one["depth"] == 1
    unknown = player.state({"moves": ["e2e4"], "human": "white", "setup": "nope"})["engine"]
    assert unknown["setup"] == "3x3"


def test_illegal_moves_resignation_and_endings(player):
    with pytest.raises(ValueError):
        player.state({"moves": ["e2e5"], "human": "white"})
    mate = player.state({"moves": FOOLS_MATE, "human": "black"})
    assert mate["outcome"] == {"winner": "black", "reason": "checkmate"} and mate["engine"] is None
    resigned = player.state({"moves": ["e2e4"], "human": "white", "resign": True, "think": False})
    assert resigned["outcome"] == {"winner": "black", "reason": "resignation"} and resigned["legal"] == {}
    assert legal_targets(chess.Board())["g1"] == ["f3", "h3"] and outcome(chess.Board()) is None


def test_a_two_ply_search_sees_the_recapture(library):
    """Alone, Qxd5 wins a pawn; two plies deep the rook takes the queen, so another move is chosen."""
    board = chess.Board("3rk3/8/8/3p4/8/8/8/3QK3 w - - 0 1")
    assert BeamEngine(Material(), library, "cpu", beam=2, iterations=30, max_depth=1).search(board)["san"] == "Qxd5"
    for beam in (2, 3):
        result = BeamEngine(Material(), library, "cpu", beam=beam, iterations=30, max_depth=2).search(board)
        assert result["san"] != "Qxd5" and result["depth"] == 2


def test_beam_width_still_matters_under_a_depth_cap(library):
    """Capped positions hold their place in the beam, so a narrow beam converges early and a wider one looks further."""
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    narrow = BeamEngine(Material(), library, "cpu", beam=2, iterations=30, max_depth=2).search(board)
    wide = BeamEngine(Material(), library, "cpu", beam=3, iterations=30, max_depth=2).search(board)
    full = len(list(board.legal_moves))
    assert narrow["reason"] in ("converged", "capped") and narrow["iterations"] < full
    assert wide["nodes"] >= narrow["nodes"]


def test_the_network_can_be_chosen(player, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    for name in ("highest_new_elo_1408.pt", "highest_new_elo_1406.pt", "last.pt"):
        (run / name).write_bytes(b"")
    player.run = run
    networks = player.networks()
    assert list(networks)[:4] == ["rated", "best", "latest", "elo-1406"]
    assert networks["best"][1] == run / "highest_new_elo_1408.pt"
    chosen = player.state({"moves": ["e2e4"], "human": "white", "setup": "3x3", "network": "elo-1406"})["engine"]
    assert chosen["network"] == "elo-1406" and "1406" in chosen["network_label"] and chosen["setup"] == "3x3"
    unknown = player.state({"moves": ["e2e4"], "human": "white", "network": "nope"})["engine"]
    assert unknown["network"] == "rated" and "rated with it" in unknown["network_label"]
