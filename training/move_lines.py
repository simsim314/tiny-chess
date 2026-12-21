"""Data for stage 2: ChessBench positions -> fixed-size binary records for the move head (every legal move).

The move head (train_movehead.py) learns to rank all legal moves of a position. Its targets come from ChessBench
(DeepMind's "Grandmaster-level chess without search" data, here the Hugging Face parquet re-export
Ramora0/chess-av-mates): for every position, every legal move with Stockfish's win probability for the mover after
that move. This script turns parquet rows into numpy records holding exactly what the head sees per move, so the
trainer never touches python-chess in its inner loop. It runs as several worker processes that stream records to
the trainer through a pipe.

Record (REC below, 1382 bytes): fen (100 bytes, NUL padded), n moves, parent violent flag, then MAXM move slots:
  piece 0..5 (P N B R Q K), from, to (side-to-move relative: ranks flipped when black moves), cap 0 none / 1..5
  (P N B R Q; en passant = P), promo 0 none / 1..4 (N B R Q), cvio (the child position is violent), p (ChessBench
  mover win probability of the move). Castling is the king's move (e1g1 / e1c1).
Violent = the PlentyChess rule: side to move in check, or a good capture available (victim >= attacker by
1/3/3/5/9, or the target undefended), or a promotion available (free push or capture).

  python3 move_lines.py --stream <seed> <dataset_dir>          endless: random row groups of training shards
  python3 move_lines.py --fixed <positions> <shard.parquet>    first <positions> rows of one shard (held-out)
Positions with more than MAXM legal moves are skipped (none in practice).
Shards 0804..0811 are held out of the stream; the held-out set of run m2 is the first 4000 positions of 0809:
  python3 move_lines.py --fixed 4000 data/chessbench/0809.parquet > data/val-moves-0809.bin
"""
import glob
import os
import sys

import chess
import numpy as np
import pyarrow.parquet as pq

HELD_OUT = {f"{i:04d}.parquet" for i in range(804, 812)}     # never streamed for training
MAXM = 128
MOVE = np.dtype([("piece", "u1"), ("frm", "u1"), ("to", "u1"), ("cap", "u1"), ("promo", "u1"), ("cvio", "u1"),
                 ("p", "<f4")])
REC = np.dtype([("fen", "S100"), ("n", "u1"), ("vio", "u1"), ("moves", MOVE, (MAXM,))])
VAL = [1, 3, 3, 5, 9, 100]


def violent(b: chess.Board) -> bool:
    """The PlentyChess rule; must match the loader patch (nnue/data_loader/cpp) and the engine."""
    if b.is_check():
        return True
    stm = b.turn
    for sq in chess.SquareSet(b.occupied_co[not stm] & ~b.kings):
        att = b.attackers(stm, sq)
        if not att:
            continue
        victim = VAL[b.piece_type_at(sq) - 1]
        if not b.is_attacked_by(not stm, sq):
            return True
        for a in att:
            if victim >= VAL[b.piece_type_at(a) - 1]:
                return True
    r7, d = (6, 8) if stm == chess.WHITE else (1, -8)
    for sq in chess.SquareSet(b.pawns & b.occupied_co[stm]):
        if sq // 8 != r7:
            continue
        to = sq + d
        if b.piece_at(to) is None:
            return True
        for df in (-1, 1):
            f = sq % 8 + df
            if 0 <= f <= 7:
                t = b.piece_at(to + df)
                if t is not None and t.color != stm:
                    return True
    return False


def record(fen, names, ps):
    if len(names) > MAXM:
        return None
    b = chess.Board(fen)
    r = np.zeros((), REC)
    r["fen"] = fen.encode()
    r["n"] = len(names)
    r["vio"] = violent(b)
    flip = 56 if b.turn == chess.BLACK else 0
    mv = r["moves"]
    for k, (u, p) in enumerate(zip(names, ps)):
        m = chess.Move.from_uci(u)
        piece = b.piece_type_at(m.from_square)
        if b.is_en_passant(m):
            cap = 1
        else:
            c = b.piece_type_at(m.to_square)
            cap = c if c is not None and b.color_at(m.to_square) != b.turn else 0
        b.push(m)
        cv = violent(b)
        b.pop()
        mv[k] = (piece - 1, m.from_square ^ flip, m.to_square ^ flip, cap, (m.promotion - 1) if m.promotion else 0,
                 cv, p)
    return r


def emit(t, out):
    fens = t.column("fen").to_pylist()
    moves = t.column("moves").to_pylist()
    pw = t.column("p_win").to_pylist()
    buf = []
    for f, m, p in zip(fens, moves, pw):
        r = record(f, m, p)
        if r is not None:
            buf.append(r)
    if buf:
        out.write(np.stack(buf).tobytes())
        out.flush()


def main():
    out = sys.stdout.buffer
    if sys.argv[1] == "--stream":
        rng = np.random.default_rng(int(sys.argv[2]))
        shards = [f for f in sorted(glob.glob(os.path.join(sys.argv[3], "*.parquet")))
                  if os.path.basename(f) not in HELD_OUT]
        while True:
            pf = pq.ParquetFile(shards[rng.integers(len(shards))])
            t = pf.read_row_group(int(rng.integers(pf.num_row_groups)), columns=["fen", "moves", "p_win"])
            t = t.take(rng.permutation(len(t)))
            for i in range(0, len(t), 256):
                emit(t.slice(i, 256), out)
    else:
        n, shard = int(sys.argv[2]), sys.argv[3]
        t = pq.ParquetFile(shard).read_row_group(0, columns=["fen", "moves", "p_win"]).slice(0, n)
        emit(t, out)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
