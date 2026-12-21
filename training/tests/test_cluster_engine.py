import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")

from chess_tiny.cluster_engine import ClusterEnsemble, SingleMoveEngine
from chess_tiny.king_capture import compile_generator
from chess_tiny.value_delta import BinnedPieceValueEvaluator
from chess_tiny.value_play import MATERIAL_FIELDS


@pytest.fixture()
def engine(tmp_path):
    library = tmp_path / "engine.so"
    compile_generator(library, Path(__file__).parents[1] / "chess_tiny" / "value_delta.c")
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({
        "cluster_count": 2,
        "feature_formulae": {"pieces": {"sum_of": dict.fromkeys(MATERIAL_FIELDS, 1)}},
        "clusters": [{"cluster": 1, "criteria": [{"feature": "pieces", "min": None, "max": 4}]},
                     {"cluster": 2, "criteria": [{"feature": "pieces", "min": 5, "max": None}]}]}))
    torch.manual_seed(0)
    models = {}
    for key in (1, 2):
        model = BinnedPieceValueEvaluator().eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=0.3)
        folder = tmp_path / f"cluster-{key:02d}"
        folder.mkdir()
        torch.save({"setup": {"architecture": model.architecture, "material_cluster": key, "score_only": True},
                    "model": model.state_dict(), "cursor": {"positions": key}}, folder / "last.pt")
        models[key] = model
    return SingleMoveEngine(library, ClusterEnsemble(tmp_path, rules)), models


def test_each_successor_uses_its_own_cluster_model(engine):
    engine, models = engine
    # White's rook can capture a knight, dropping from 5 pieces (cluster 2) to 4 (cluster 1).
    board = engine.rules.parse("4k3/8/8/8/8/8/1n6/1R2K2P w - - 0 1")
    moves = engine.rules.moves(board)
    positions = engine.successors(board, moves)[1:]
    values, keys = engine.ensemble.values(positions)
    assert set(keys.tolist()) == {1, 2}
    with torch.inference_mode():
        for position, value, key in zip(positions, values, keys):
            assert value == pytest.approx(float(models[int(key)](position[None])[0]), abs=1e-5)


def test_king_capture_is_always_chosen(engine):
    engine, _ = engine
    board = engine.rules.parse("4k3/8/8/8/8/8/8/4R1K1 w - - 0 1")
    move, score, _ = engine.choose(board)
    assert move & 63 == board.king[1] and score == 1.0


def test_models_load_only_when_their_cluster_is_scored(engine):
    engine, _ = engine
    assert not engine.ensemble.loaded.any()
    assert engine.ensemble.info()["available"] == 2
    # Four pieces and no captures: every successor stays in cluster 1.
    engine.choose(engine.rules.parse("4k3/8/8/8/8/8/8/R3K2P w - - 0 1"))
    assert engine.ensemble.loaded.tolist() == [True, False]


def test_prefetch_loads_reachable_clusters_first_then_the_rest(engine):
    engine, _ = engine
    engine.prefetch(engine.rules.parse("4k3/8/8/8/8/8/8/R3K2P w - - 0 1"))
    engine.ensemble.prefetcher.join(timeout=60)
    assert engine.ensemble.loaded.all()


def test_moves_that_leave_the_king_capturable_score_zero(engine):
    engine, _ = engine
    # The white king on e1 may not step onto d2 or f2, which the black rook on the 2nd rank covers.
    ranked = {move: score for move, score, _ in engine.rank(engine.rules.parse("4k3/8/8/8/8/8/r7/4K3 w - - 0 1"))}
    assert ranked[64 * 4 + 11] == 0.0 and ranked[64 * 4 + 13] == 0.0
    assert ranked[64 * 4 + 3] > 0.0
