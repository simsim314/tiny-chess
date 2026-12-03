"""Writes tests/fixtures/net_reference.bin: the PyTorch network's outputs on dataset positions, the ground
truth for the engine's C++ and CUDA network. Test tooling only; the engine never runs Python.

Format (little-endian):
    b"HSNF", u32 version (1), u32 boards n, u32 moves m
    u8  parents[n][65]      the boards as the network reads them (training encoder)
    u8  children[m][65]     each playable move's child board (training encoder)
    i32 groups[m]           the parent of each move
    f32 v[n]                V: softmax(head) . centres, no rule overrides
    f32 q[m]                Q: sigmoid(side net), the mover's win probability after the move
    i32 chosen[n][3]        the gate's three experts, by weight

Usage: python3 tests/make_net_fixture.py [checkpoint] [boards]
"""

import os
import struct
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

# Needs the PyTorch training code (the chess-tiny project): CHESS_TINY=/path/to/chess-tiny, and a few shards of the
# chess-av-mates dataset: CHESS_AV_MATES=/path/to/parquet/shards. The shipped fixture was made from both.
ROOT = Path(__file__).resolve().parents[1]
TRAINING = Path(os.environ.get("CHESS_TINY", ROOT.parent / "chess-tiny"))
sys.path.insert(0, str(TRAINING))

from chess_tiny.expert_value import TopExpertsWithMoves  # noqa: E402
from chess_tiny.king_capture import compile_generator  # noqa: E402
from chess_tiny.stockfish_rl import playable_moves  # noqa: E402
from chess_tiny.train_side_moves import MoveListEncoder  # noqa: E402

CHECKPOINT = str(ROOT / "weights" / "tiny-chess-1305.pt")
DATASET = Path(os.environ.get("CHESS_AV_MATES", "chess-av-mates"))
OUTPUT = ROOT / "tests" / "fixtures" / "net_reference.bin"


def sample_fens(boards):
    """Boards spread over several shards and row groups, so openings, middlegames and endings all appear."""
    fens = [chess.STARTING_FEN]
    shards = sorted(DATASET.glob("*.parquet"))[:4]
    for shard in shards:
        file = pq.ParquetFile(shard)
        for group in range(min(file.num_row_groups, 2)):
            column = file.read_row_group(group, columns=["fen"]).column("fen").to_pylist()
            step = max(1, len(column) // (boards // (2 * len(shards)) + 1))
            fens.extend(column[::step])
    return fens[:boards]


@torch.no_grad()
def main():
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else CHECKPOINT
    boards = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    fens = sample_fens(boards)
    moves = [[move.uci() for move in playable_moves(chess.Board(fen))] for fen in fens]
    with tempfile.TemporaryDirectory() as scratch:
        library = Path(scratch) / "expert_pairs.so"
        compile_generator(library, ROOT / "tests" / "reference" / "expert_pairs.c")
        table = pa.table({"fen": fens, "moves": moves, "p_win": [[0.5] * len(row) for row in moves]})
        bundle = MoveListEncoder(library)(table)[0]
    model = TopExpertsWithMoves()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    model.eval()
    parents = torch.from_numpy(bundle["parents"])
    children = torch.from_numpy(bundle["children"])
    groups = torch.from_numpy(bundle["groups"].astype(np.int64))
    _, logits, chosen, streams = model.mixture(parents, taps=True)
    v = logits.softmax(dim=1) @ model.centers
    q = model.move_scores(parents, children, groups, chosen, streams).sigmoid()
    n, m = len(parents), len(children)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "wb") as out:
        out.write(b"HSNF" + struct.pack("<III", 1, n, m))
        out.write(bundle["parents"].astype(np.uint8).tobytes())
        out.write(bundle["children"].astype(np.uint8).tobytes())
        out.write(bundle["groups"].astype("<i4").tobytes())
        out.write(v.numpy().astype("<f4").tobytes())
        out.write(q.numpy().astype("<f4").tobytes())
        out.write(chosen.numpy().astype("<i4").tobytes())
    print(f"{OUTPUT}: {n} boards, {m} moves, V mean {v.mean():.4f}, Q mean {q.mean():.4f}")


if __name__ == "__main__":
    main()
