import json
from pathlib import Path

import chess
import pytest

pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")

from chess_tiny import permissive_policy
from chess_tiny.king_capture import compile_generator
from chess_tiny.experiments.play_demo import Demo
from chess_tiny.value_delta import BinnedPieceValueEvaluator, SuccessorEncoder
from chess_tiny.value_play import (MATERIAL_FIELDS, MaterialClusterValues, PieceCountValues,
                                   ValueModelUnavailable, board_specialist, rank_specialists)
from chess_tiny.king_capture import KingCapture


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("play-demo")
    library = folder / "demo.so"
    compile_generator(library, Path(permissive_policy.__file__).with_suffix(".c"))
    model = permissive_policy.OneHotPolicy(deep=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    checkpoint = folder / "model.pt"
    torch.save({"setup": {"architecture": permissive_policy.DEEP_ONE_HOT_ARCHITECTURE,
                          "auxiliary_logit_inputs": True},
                "model": model.state_dict(), "cursor": {"positions": 0}}, checkpoint)
    return Demo(checkpoint, library, policy="auxiliary")


@pytest.mark.parametrize(("source", "target", "violation", "piece"), [
    (chess.H1, chess.H2, "source", "R"),
    (chess.E2, chess.F2, "destination", "P"),
    (chess.E2, chess.E4, None, "P"),
])
def test_demo_attempts_the_highest_own_source_and_unfiltered_destination(demo, source, target, violation, piece):
    with torch.no_grad():
        source_bias = demo.model.source_auxiliary[-1].bias.zero_()
        source_bias[chess.A8] = 20  # Opponent piece.
        source_bias[chess.C4] = 19  # Empty square.
        source_bias[source] = 10
        demo.model.destination_auxiliary[-1].bias.zero_()[target] = 10

    game = demo.turn({"side": "black"}, new=True)

    assert game["modelMove"] == (source, target)
    assert game["modelIllegal"] == violation
    assert game["pieces"][target] == piece
    assert game["pieces"][source] == "."
    if violation:
        assert game["outcome"] == "illegal" and game["legal"] == {}
        assert game["fen"] == chess.STARTING_FEN
    else:
        assert game["outcome"] is None and game["turn"] == "black"


@pytest.fixture(scope="module")
def value_library(tmp_path_factory):
    folder = tmp_path_factory.mktemp("value-play")
    library = folder / "demo.so"
    source = Path(__file__).resolve().parents[2] / "chess_tiny" / "value_delta.c"
    compile_generator(library, source)
    return library


@pytest.mark.parametrize("policy", ["piece-count", "material-cluster"])
def test_a_capture_changes_specialist_only_after_the_move(value_library, tmp_path, monkeypatch, policy):
    engine = KingCapture(value_library)
    chess_board = chess.Board()
    chess_board.remove_piece_at(chess.A7)
    chess_board.push_uci("e2e4")
    chess_board.push_uci("d7d5")
    board = engine.parse(chess_board.fen())
    capture = 64 * chess.E4 + chess.D5
    moves = engine.moves(board)
    assert capture in moves
    child = engine.play(board, capture)
    positions = SuccessorEncoder(value_library)(board, moves)

    if policy == "piece-count":
        evaluator = PieceCountValues(tmp_path)
        first, second = (30, 32), (28, 30)
        first_label, second_label = "32–30 pieces", "30–28 pieces"
    else:
        rules = tmp_path / "rules.json"
        rules.write_text(json.dumps({"cluster_count": 2,
                                     "feature_formulae": {"pieces": {"sum_of": dict.fromkeys(MATERIAL_FIELDS, 1)}},
                                     "clusters": [{"cluster": 1, "criteria": [{"feature": "pieces", "min": 31, "max": None}]},
                                                  {"cluster": 2, "criteria": [{"feature": "pieces", "min": None, "max": 30}]}]}))
        evaluator = MaterialClusterValues(tmp_path, rules)
        first, second = 1, 2
        first_label, second_label = "Material cluster 1", "Material cluster 2"

    calls = []

    def record(key):
        def score(batch):
            counts = ((batch[:, :64] != 0) & (batch[:, :64] != 13)).sum(1).tolist()
            calls.append((key, counts))
            return torch.full((len(batch),), .5)
        return score, {"pairs": 100}

    monkeypatch.setattr(evaluator.pool, "get", record)
    ranked, details = rank_specialists(evaluator, positions, moves)
    assert len(ranked) == len(moves) and details["specialist"] == first_label
    assert len(calls) == 1 and calls[0][0] == first and 30 in calls[0][1] and 31 in calls[0][1]
    assert board_specialist(evaluator, child) == second_label
    replies = engine.moves(child)
    rank_specialists(evaluator, SuccessorEncoder(value_library)(child, replies), replies)
    assert len(calls) == 2 and calls[1][0] == second


def test_material_page_loads_new_checkpoint_without_restart(value_library, tmp_path):
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({"cluster_count": 1,
                                 "feature_formulae": {"pieces": {"sum_of": dict.fromkeys(MATERIAL_FIELDS, 1)}},
                                 "clusters": [{"cluster": 1, "criteria": [{"feature": "pieces", "min": 0, "max": None}]}]}))
    demo = Demo(tmp_path, value_library, policy="material-cluster", material_rules=rules)
    assert demo.turn({"side": "white"}, new=True)["model"]["available"] == 0
    with pytest.raises(ValueModelUnavailable, match="cluster-01/last.pt"):
        demo.turn({"side": "black"}, new=True)
    model = BinnedPieceValueEvaluator()
    folder = tmp_path / "cluster-01"
    folder.mkdir()
    torch.save({"setup": {"architecture": model.architecture, "material_cluster": 1},
                "model": model.state_dict(), "cursor": {"pairs": 123}}, folder / "last.pt")
    result = demo.turn({"side": "black"}, new=True)
    assert result["model"]["specialist"] == "Material cluster 1"
    assert result["model"]["pairs"] == 123 and result["model"]["available"] == 1
    assert len(result["modelCandidates"]) == 20
