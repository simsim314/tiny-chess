import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("torch")

from chess_tiny.experiments.train_material_value import (extract_all_cluster_caches, extract_cluster_cache, load_cluster_cache,
                                             train_material_value)
from chess_tiny.value_play import MATERIAL_FIELDS, MaterialRules


ROWS = [  # fen, moves, p_win; rooks decide the split half.
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", ["e2e4", "d2d4"], [0.5, 0.55]),  # 4 rooks
    ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", ["a1a8"], [0.9]),                                        # 1 rook
    ("r3k3/8/8/8/8/8/8/R3K3 w - - 0 1", ["a1a8"], [0.8]),                                       # 2 rooks
    ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", ["e1e2"], [0.5]),                                        # 2 pieces
]
FEATURES = {"pieces": {"description": "Total pieces", "sum_of": dict.fromkeys(MATERIAL_FIELDS, 1)},
            "rooks": {"description": "Total rooks", "sum_of": {"white_rook": 1, "black_rook": 1}}}
PARENT = {"feature": "pieces", "min": 3, "max": None}
SMALL = {"cluster": 2, "criteria": [{"feature": "pieces", "min": None, "max": 2}]}


def write_rules(path, clusters):
    path.write_text(json.dumps({"cluster_count": len(clusters), "feature_formulae": FEATURES, "clusters": clusters}))
    return path


@pytest.fixture()
def setup(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    pq.write_table(pa.table({"fen": [row[0] for row in ROWS], "moves": [row[1] for row in ROWS],
                             "p_win": [row[2] for row in ROWS]}), data / "0000.parquet")
    (data / "download-manifest.json").write_text(json.dumps({"shards": [{"name": "0000.parquet"}]}))
    parent = write_rules(tmp_path / "parent.json", [{"cluster": 1, "criteria": [PARENT]}, SMALL])
    split = write_rules(tmp_path / "split.json", [
        {"cluster": "1.A", "criteria": [PARENT, {"feature": "rooks", "min": None, "max": 1}]},
        {"cluster": "1.B", "criteria": [PARENT, {"feature": "rooks", "min": 2, "max": None}]}, SMALL])
    cache = tmp_path / "cache"
    meta = extract_cluster_cache(SimpleNamespace(rules=parent, cluster=1, data=data, variants=None, seed=314,
                                                 output=cache, index_directory=None))
    return SimpleNamespace(data=data, split=split, cache=cache, meta=meta, tmp=tmp_path)


def test_cache_holds_the_parent_and_serves_only_subsets(setup):
    assert setup.meta["positions"] == 3  # The two-piece board belongs to cluster 2.
    rules = MaterialRules(setup.split)
    low = load_cluster_cache(setup.cache, rules, "1.A")
    high = load_cluster_cache(setup.cache, rules, "1.B")
    assert sorted(low[1].tolist()) == pytest.approx([0.9])
    assert sorted(high[1].tolist()) == pytest.approx([0.55, 0.8])
    assert load_cluster_cache(setup.cache, rules, 2) is None  # Cluster 2 lacks the cached test.


def test_split_half_trains_from_the_cache(setup):
    output = setup.tmp / "cluster-1.B"
    status = train_material_value(SimpleNamespace(
        data=setup.data, variants=None, rules=setup.split, cluster="1.B", output=output, positions=64,
        batch_size=16, lr=0.001, terminal_lr=0.0001, device="cpu", seed=314, resume=False, cache=setup.cache))
    progress = json.loads((output / "progress.json").read_text())
    assert status == "completed" and progress["positions_trained"] == 64
    assert progress["cached_positions"] == 2 and progress["active_file"] == "Shuffled in-memory replay"


def test_one_pass_writes_every_cluster_cache(setup):
    output = setup.tmp / "all"
    counts = extract_all_cluster_caches(SimpleNamespace(rules=setup.split, data=setup.data, variants=None, seed=314,
                                                        output=output))
    assert counts == {"1.A": 1, "1.B": 2, 2: 1}
    rules = MaterialRules(setup.split)
    # Each cluster directory serves its own cluster, like a single-cluster cache.
    assert sorted(load_cluster_cache(output / "cluster-1.B", rules, "1.B")[1].tolist()) == pytest.approx([0.55, 0.8])
    assert load_cluster_cache(output / "cluster-02", rules, 2)[1].tolist() == pytest.approx([0.5])


def test_scanning_run_reads_ahead_with_worker_processes(setup):
    output = setup.tmp / "scan-1.B"
    status = train_material_value(SimpleNamespace(
        data=setup.data, variants=None, rules=setup.split, cluster="1.B", output=output, positions=64,
        batch_size=16, lr=0.001, terminal_lr=0.0001, device="cpu", seed=314, resume=False))
    progress = json.loads((output / "progress.json").read_text())
    assert status == "completed" and progress["positions_trained"] == 64 and progress["cached_positions"] == 2


def test_split_half_fine_tunes_from_its_parent(setup):
    import torch
    from chess_tiny.value_delta import BinnedPieceValueEvaluator

    parent_run = setup.tmp / "parent-run"
    (parent_run / "cluster-01").mkdir(parents=True)
    parent = BinnedPieceValueEvaluator()
    torch.save({"model": parent.state_dict(), "setup": {"architecture": parent.architecture}, "cursor": {}},
               parent_run / "cluster-01" / "last.pt")
    output = setup.tmp / "fine-1.A"
    train_material_value(SimpleNamespace(
        data=setup.data, variants=None, rules=setup.split, cluster="1.A", output=output, positions=16,
        batch_size=16, lr=1e-12, terminal_lr=1e-12, device="cpu", seed=314, resume=False, init_run=parent_run))
    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["setup"]["init_from"] == str(parent_run / "cluster-01" / "last.pt")
    # With a negligible learning rate the half still holds its parent's weights.
    assert torch.allclose(saved["model"]["network.weight"], parent.state_dict()["network.weight"], atol=1e-6)


def test_scan_writes_caches_that_the_next_half_trains_from(setup):
    caches = setup.tmp / "caches"
    first = train_material_value(SimpleNamespace(
        data=setup.data, variants=None, rules=setup.split, cluster="1.A", output=setup.tmp / "w-1.A", positions=16,
        batch_size=16, lr=0.001, terminal_lr=0.0001, device="cpu", seed=314, resume=False,
        write_cache=caches, cache_rules=setup.tmp / "parent.json"))
    assert first == "completed"
    meta = json.loads((caches / "cluster-01" / "meta.json").read_text())
    assert meta["positions"] == 3 and json.loads((caches / "progress.json").read_text())["status"] == "completed"
    second = setup.tmp / "w-1.B"
    train_material_value(SimpleNamespace(
        data=setup.data, variants=None, rules=setup.split, cluster="1.B", output=second, positions=16,
        batch_size=16, lr=0.001, terminal_lr=0.0001, device="cpu", seed=314, resume=False,
        cache=caches / "cluster-01", write_cache=caches, cache_rules=setup.tmp / "parent.json"))
    progress = json.loads((second / "progress.json").read_text())
    assert progress["cached_positions"] == 2 and "cache" in torch_setup(second)


def torch_setup(folder):
    import torch
    return torch.load(folder / "last.pt", weights_only=True)["setup"]
