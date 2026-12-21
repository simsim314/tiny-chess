"""Generate Stockfish games in CPU workers without loading the training model."""

from multiprocessing.util import Finalize
import random
import signal
from typing import NamedTuple

import chess
import chess.engine
import numpy as np

from .data import FEATURE_KEYS, encode_board


DEPTH = 2
OPENING_PLIES = 4
MAX_PLIES = 200
BOARD_DTYPE = np.dtype([("pieces", "u1", 64), ("turn", "u1"), ("castling", "u1", 4),
                       ("ep_file", "u1"), ("halfmove", "<i4"), ("fullmove", "<i4")])


class Position(NamedTuple):
    fen: str
    ply: int
    engine_move: str
    features: bytes
    legal_sources: bytes
    legal_moves: bytes


def encode_legal_moves(queen_only):
    return np.fromiter((move.from_square * 64 + move.to_square for move in queen_only), dtype="<u2").tobytes()


def selfplay_game(engine, seed, game_id):
    rng = random.Random(seed + game_id)
    board = chess.Board()
    for _ in range(OPENING_PLIES):
        board.push(rng.choice(list(board.legal_moves)))
    game = object()
    positions = []
    while board.ply() < MAX_PLIES and not board.is_game_over():
        legal = list(board.legal_moves)
        queen_only = [move for move in legal if move.promotion in (None, chess.QUEEN)]
        root_moves = queen_only if len(queen_only) != len(legal) else None
        move = engine.play(board, chess.engine.Limit(depth=DEPTH), game=game, root_moves=root_moves).move
        if move not in queen_only:
            raise RuntimeError(f"Stockfish selected an invalid move at {board.fen()}.")
        sources = 0
        for legal_move in queen_only:
            sources |= 1 << legal_move.from_square
        features = encode_board(board)
        packed = np.array([tuple(features[key] for key in FEATURE_KEYS)], dtype=BOARD_DTYPE).tobytes()
        positions.append(Position(board.fen(en_passant="fen"), board.ply(), move.uci(), packed,
                                  sources.to_bytes(8, "little"), encode_legal_moves(queen_only)))
        board.push(move)
    return positions


_engine = None


def start_worker(stockfish):
    global _engine
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _engine = chess.engine.SimpleEngine.popen_uci(stockfish)
    Finalize(None, _engine.quit, exitpriority=10)
    _engine.configure({"Threads": 1, "Hash": 16})


def generate_game(seed, game_id):
    return game_id, selfplay_game(_engine, seed, game_id)
