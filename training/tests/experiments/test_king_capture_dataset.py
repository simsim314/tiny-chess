import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from chess_tiny.king_capture import KingCapture
from chess_tiny.experiments.king_capture_dataset import MoveCodec, build_codec, yield_move_lists


pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

ADJACENT = "8/8/8/4k3/4K3/8/P7/8 w - - 0 1"
TERMINAL = "8/8/8/4K3/8/8/P7/8 b - - 0 1"
LONG_LIST = "Q7/3QQ3/1Q6/4Q3/3K1QQQ/1Q6/2Q2Q2/Q3k3 w - - 0 1"


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    library = tmp_path_factory.mktemp("move-codec") / "codec.so"
    build_codec(library)
    return MoveCodec(library), KingCapture(library)


def assert_lists(codec, reference, path, fens):
    expected_offsets, expected_moves, _ = reference.labels(pa.array(fens))
    index = 0
    for offsets, moves in yield_move_lists(path, codec):
        end = index + len(offsets) - 1
        first_move = expected_offsets[index]
        np.testing.assert_array_equal(offsets, expected_offsets[index:end + 1] - first_move)
        np.testing.assert_array_equal(moves, expected_moves[first_move:expected_offsets[end]])
        index = end
    assert index == len(fens)


def test_codec_keeps_order_counts_and_padding(libraries):
    codec, reference = libraries
    fens = pa.array([ADJACENT, TERMINAL, LONG_LIST, ADJACENT]).slice(1)
    bits, (moves, escapes, longest) = codec.pack(fens)
    offsets, decoded = codec.unpack(len(fens), bytes(bits))
    expected_offsets, expected_moves, _ = reference.labels(fens)
    assert escapes == 1
    assert longest == 182
    assert moves == len(expected_moves)
    assert len(bits) == (6 * len(fens) + 12 * (moves + escapes) + 7) // 8
    np.testing.assert_array_equal(offsets, expected_offsets)
    np.testing.assert_array_equal(decoded, expected_moves)
    with pytest.raises(ValueError, match="Invalid packed"):
        codec.unpack(1, b"\x80")
    with pytest.raises(ValueError, match="Invalid packed"):
        codec.unpack(len(fens), bytes(bits[:-1]))


def test_deferred_packing_preserves_rollout_fens(libraries):
    codec, _ = libraries
    fens = pa.array([ADJACENT] * 64)
    roots = np.arange(len(fens), dtype=np.int32)
    ordinary, moves, stats = codec.rollouts(fens, roots, seed=314, miss_per_mille=100)
    deferred, empty, deferred_stats = codec.rollouts(fens, roots, seed=314, miss_per_mille=100, pack_moves=False)
    assert ordinary and moves
    assert ordinary == deferred and stats == deferred_stats
    assert not empty


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd CLI unavailable")
def test_generation_keeps_paired_files_and_original_shard_rows(tmp_path, libraries):
    codec, reference = libraries
    source, destination = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    entries = []
    for index in range(2):
        name = f"{index:04}.parquet"
        fens = [ADJACENT, TERMINAL, LONG_LIST] * 20
        pq.write_table(pa.table({"fen": fens}), source / name)
        content = (source / name).read_bytes()
        entries.append({"name": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    (source / "download-manifest.json").write_text(json.dumps({"dataset": "fixture", "split": "train", "shards": entries}))
    command = [sys.executable, "-m", "chess_tiny", "generate-king-capture", str(source), str(destination),
               "--workers", "2", "--rollout-rate", "1", "--miss-rate", "1"]
    summary = json.loads(subprocess.check_output(command))
    assert summary["rows"] == 120 and summary["variant_shards"] == 2
    assert summary["variant_rows"] > 0
    manifest = json.loads((destination / "manifest.json").read_text())
    for shard in manifest["moves"]:
        original = pq.read_table(source / shard["source"])["fen"].to_pylist()
        assert_lists(codec, reference, destination / "moves" / shard["file"], original)
    for shard in manifest["variants"]:
        assert shard["after_missed_capture"] > 0
        with pa.CompressedInputStream(str(destination / "variants" / shard["fens"]), "zstd") as stream:
            fens = stream.read().decode("ascii").splitlines()
        assert len(fens) == shard["rows"]
        assert_lists(codec, reference, destination / "variants" / shard["moves"], fens)
    assert json.loads(subprocess.check_output(command)) == summary
