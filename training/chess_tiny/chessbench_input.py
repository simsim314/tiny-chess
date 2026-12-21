"""CPU-only ChessBench data preparation for the preprocessing workers."""

from hashlib import blake2b

import chess
import numpy as np

from .data import FEATURE_KEYS, encode_board, packed_move_masks


MOVE_IDS = {source + target: 64 * i + j for i, source in enumerate(chess.SQUARE_NAMES)
            for j, target in enumerate(chess.SQUARE_NAMES)}
FEN_PIECES = str.maketrans({**{piece: chr(i) for i, piece in enumerate(" PNBRQKpnbrqk") if i},
                           **{str(count): "\0" * count for count in range(1, 9)}, "/": None})
FILES = {file: index + 1 for index, file in enumerate("abcdefgh")}
def held_out(fen):
    return blake2b(fen.encode("ascii"), digest_size=1, person=b"chess-tiny-val").digest() == b"\0"


def board_features(fens):
    """Decode standard ChessBench FENs directly into the model's board arrays."""
    fields = [fen.split() for fen in fens]
    if all(len(parts) == 6 for parts in fields):
        placement, turns, rights, ep, halfmoves, fullmoves = zip(*fields)
        packed = [board.translate(FEN_PIECES) for board in placement]
        if (all(len(board) == 64 for board in packed)
                and all(set(castling) <= set("KQkq-") for castling in rights)):
            boards = np.frombuffer("".join(packed).encode("ascii"), dtype=np.uint8)
            if (boards <= 12).all():
                pieces = boards.reshape(-1, 8, 8)[:, ::-1, :].reshape(-1, 64)
                castling = np.asarray([[flag in value for flag in "KQkq"] for value in rights], dtype=np.uint8)
                # Match python-chess's standard castling-rights cleanup.
                castling &= (pieces[:, [7, 0, 63, 56]] == [4, 4, 10, 10])
                castling &= (pieces[:, [4, 4, 60, 60]] == [6, 6, 12, 12])
                return {"pieces": pieces, "turn": np.asarray([turn == "b" for turn in turns], dtype=np.uint8),
                        "castling": castling,
                        "ep_file": np.asarray([FILES[ep_square[0]] if ep_square != "-" else 0
                                               for ep_square in ep], dtype=np.uint8),
                        "halfmove": np.asarray(halfmoves, dtype=np.int32),
                        "fullmove": np.maximum(np.asarray(fullmoves, dtype=np.int32), 1)}
    boards = [encode_board(chess.Board(fen)) for fen in fens]
    return {key: np.asarray([board[key] for board in boards]) for key in FEATURE_KEYS}


def prepare_numpy(rows):
    features = board_features([row["fen"] for row in rows])
    targets = [np.fromiter((MOVE_IDS[move[:4]]
                            for move in row["moves"] if len(move) == 4 or move.endswith("q")),
                           dtype="<u2").tobytes() for row in rows]
    return {**features, "packed": packed_move_masks(targets)}
