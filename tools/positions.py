"""A move-quality benchmark: positions from real games, every legal move graded by Stockfish 14.1 at full strength.

Takes the positions where the hybrid engine was to move in a games.pgn written by match.py (after the opening,
before the game was decided by more than --decided win probability for the engine's side), samples --count of
them, and grades every legal move with a MultiPV search to --depth. Grades are win probabilities for the side to
move, sigmoid(0.0024 cp) as in the training data (mate = 1 or 0).

  python3 tools/positions.py --pgn .../games.pgn --count 400 --output tools/data/positions.jsonl
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import subprocess

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
STOCKFISH = Path(os.environ.get("STOCKFISH", "stockfish"))  # any Stockfish binary; set STOCKFISH=/path
WIN_SCALE = 0.0024


class Stockfish:
    """A bare UCI client (line splitting only), full strength, one thread."""

    def __init__(self):
        self.process = subprocess.Popen([str(STOCKFISH)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci\nsetoption name Threads value 1\nsetoption name Hash value 64\nisready")
        self.until("readyok")
        self.multipv = 1

    def send(self, text):
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()

    def until(self, token):
        while line := self.process.stdout.readline():
            if line.startswith(token):
                return line
        raise RuntimeError("Stockfish exited")

    def grade(self, fen, depth):
        board = chess.Board(fen)
        moves = [m.uci() for m in board.legal_moves]
        if len(moves) != self.multipv:
            self.multipv = len(moves)
            self.send(f"setoption name MultiPV value {self.multipv}")
        self.send(f"position fen {fen}\ngo depth {depth}")
        found = {}
        while line := self.process.stdout.readline():
            if line.startswith("bestmove"):
                break
            if not line.startswith("info") or " pv " not in line or " score " not in line:
                continue
            tokens = line.split()
            at = tokens.index("score")
            if tokens[at + 3] in ("lowerbound", "upperbound"):
                continue
            kind, value = tokens[at + 1], int(tokens[at + 2])
            p = (1.0 if value > 0 else 0.0) if kind == "mate" else 1 / (1 + math.exp(-WIN_SCALE * value))
            found[tokens[tokens.index("pv") + 1]] = p
        return found

    def quit(self):
        self.send("quit")
        self.process.wait(timeout=5)


def candidates(pgn_paths, decided, opening_plies):
    """(fen, game index, ply) where the engine under test (the side that is not Stockfish) is to move."""
    out = []
    index = 0
    for pgn_path in pgn_paths:
        with open(pgn_path) as handle:
            while game := chess.pgn.read_game(handle):
                hybrid_white = not game.headers["White"].startswith("Stockfish")
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    if ply >= opening_plies and board.turn == (chess.WHITE if hybrid_white else chess.BLACK):
                        out.append((board.fen(), index, ply))
                    board.push(move)
                index += 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pgn", type=Path, nargs="+", required=True, help="games.pgn files written by match.py")
    parser.add_argument("--exclude", type=Path, help="a positions file whose positions are left out")
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--decided", type=float, default=0.15, help="skip positions whose best move is below this "
                        "or above 1 - this (already decided)")
    parser.add_argument("--opening-plies", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pool = candidates(args.pgn, args.decided, args.opening_plies)
    if args.exclude:
        seen = {json.loads(line)["fen"] for line in args.exclude.open()}
        pool = [item for item in pool if item[0] not in seen]
    unique = {}
    for item in pool:
        unique.setdefault(item[0], item)
    pool = list(unique.values())
    print(f"{len(pool)} candidate positions", flush=True)
    random.Random(args.seed).shuffle(pool)
    pool = pool[: args.count * 2]  # graded until --count undecided ones are found
    engines = [Stockfish() for _ in range(args.workers)]
    free = list(engines)

    import threading
    lock = threading.Lock()

    def grade(item):
        with lock:
            engine = free.pop()
        try:
            return item, engine.grade(item[0], args.depth)
        finally:
            with lock:
                free.append(engine)

    kept = []
    with ThreadPoolExecutor(args.workers) as executor:
        for (fen, game, ply), grades in executor.map(grade, pool):
            best = max(grades.values())
            if len(grades) < 2 or best < args.decided or best > 1 - args.decided:
                continue
            kept.append({"fen": fen, "game": game, "ply": ply, "grades": grades})
            if len(kept) >= args.count:
                break
    for engine in engines:
        engine.quit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row) + "\n")
    spread = sum(max(r["grades"].values()) - sorted(r["grades"].values())[-2] for r in kept) / len(kept)
    print(f"{len(kept)} positions from {len({r['game'] for r in kept})} games, depth {args.depth}; "
          f"mean gap between the best and second-best move {spread:.3f}")


if __name__ == "__main__":
    main()
