"""Why does the search pick bad moves? For every graded position (positions.py) where the hybrid engine's move
loses more than --threshold win probability, prints the engine's view (its top lines and scores, MultiPV 3) next to
Stockfish's (its best line, and its refutation of the engine's move: the line after that move), and classifies the
refutation's first reply: a capture of material, a check, or quiet. Then a summary.

  python3 tools/blunders.py --positions tools/data/positions.jsonl --nodes 100000
"""

import argparse
import os
import json
from pathlib import Path
import subprocess

import chess

ROOT = Path(__file__).resolve().parents[1]
HYBRID = ROOT / "tools/tiny-chess"
STOCKFISH = Path(os.environ.get("STOCKFISH", "stockfish"))  # any Stockfish binary; set STOCKFISH=/path
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


class Uci:
    def __init__(self, path, options):
        self.process = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.collect("uciok")
        for name, value in options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.collect("readyok")

    def send(self, text):
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()

    def collect(self, token):
        lines = []
        while line := self.process.stdout.readline():
            lines.append(line.rstrip("\n"))
            if line.startswith(token):
                return lines
        raise RuntimeError("engine exited")

    def go(self, fen, limit):
        self.send(f"position fen {fen}\ngo {limit}")
        return self.collect("bestmove")

    def quit(self):
        self.send("quit")
        self.process.wait(timeout=10)


def last_lines(lines):
    """multipv -> (score text, pv list) from the last info lines; and the info strings."""
    found, strings = {}, []
    for line in lines:
        if line.startswith("info string"):
            strings.append(line[12:])
        if not line.startswith("info") or " pv " not in line or " score " not in line:
            continue
        t = line.split()
        if t[t.index("score") + 3:t.index("score") + 4] in (["lowerbound"], ["upperbound"]):
            continue
        k = int(t[t.index("multipv") + 1]) if "multipv" in t else 1
        found[k] = (" ".join(t[t.index("score") + 1:t.index("score") + 3]), t[t.index("pv") + 1:])
    return found, strings


def san_line(fen, moves, limit=10):
    board = chess.Board(fen)
    out = []
    for uci in moves[:limit]:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            out.append(f"?{uci}")
            break
        out.append(board.san(move))
        board.push(move)
    return " ".join(out)


def material_swing(fen, moves, plies=6):
    """Material change for the side to move over the first plies of a line (positive: it gains)."""
    board = chess.Board(fen)
    side = board.turn
    swing = 0
    for uci in moves[:plies]:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            break
        captured = board.piece_at(move.to_square)
        if board.is_en_passant(move):
            swing += 1 if board.turn == side else -1
        elif captured:
            swing += VALUE[captured.piece_type] * (1 if board.turn == side else -1)
        if move.promotion:
            swing += (VALUE[move.promotion] - 1) * (1 if board.turn == side else -1)
        board.push(move)
    return swing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--threshold", type=float, default=0.10)
    parser.add_argument("--depth", type=int, default=16, help="Stockfish's depth for the lines")
    parser.add_argument("--option", action="append", default=[])
    parser.add_argument("--engine", type=Path, default=HYBRID)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.positions.open()]
    hybrid = Uci(args.engine, [("MultiPV", 3)] + [tuple(o.split("=", 1)) for o in args.option])
    stockfish = Uci(STOCKFISH, [("Threads", 1), ("Hash", 128)])
    kinds = {"loses material": 0, "misses a gain": 0, "quiet": 0}
    seen_reply = 0
    count = 0
    for row in rows:
        fen, grades = row["fen"], row["grades"]
        lines = hybrid.go(fen, f"nodes {args.nodes}")
        move = lines[-1].split()[1]
        best = max(grades.values())
        loss = best - grades.get(move, min(grades.values()))
        if loss <= args.threshold:
            continue
        count += 1
        ours, strings = last_lines(lines)
        sf_best = last_lines(stockfish.go(fen, f"depth {args.depth}"))[0].get(1)
        sf_after = last_lines(stockfish.go(fen, f"depth {args.depth} searchmoves {move}"))[0].get(1)
        best_move = max(grades, key=grades.get)
        # Our move's line: what the engine expects after it (its PV starting with the move).
        our_line = next((pv for _, pv in ours.values() if pv and pv[0] == move), [move])
        refutation = sf_after[1] if sf_after else [move]
        expected_reply = our_line[1] if len(our_line) > 1 else None
        sf_reply = refutation[1] if len(refutation) > 1 else None
        seen_reply += expected_reply == sf_reply
        ours_swing = material_swing(fen, refutation)
        best_swing = material_swing(fen, sf_best[1]) if sf_best else 0
        kind = ("loses material" if ours_swing < 0 else "misses a gain" if best_swing > ours_swing else "quiet")
        kinds[kind] += 1
        board = chess.Board(fen)
        print(f"\n#{count} {fen}  ({'white' if board.turn else 'black'} to move, game {row['game']} ply {row['ply']})")
        print(f"  loss {loss:.3f}: played {board.san(chess.Move.from_uci(move))} (p {grades[move]:.3f}), "
              f"Stockfish best {board.san(chess.Move.from_uci(best_move))} (p {best:.3f})")
        for k in sorted(ours):
            score, pv = ours[k]
            print(f"  ours {k}: {score:>10}  {san_line(fen, pv)}")
        if sf_best:
            print(f"  SF best : {sf_best[0]:>10}  {san_line(fen, sf_best[1])}   (material {best_swing:+d})")
        if sf_after:
            print(f"  SF after: {sf_after[0]:>10}  {san_line(fen, refutation)}   (material {ours_swing:+d})")
        print(f"  our expected reply {expected_reply and san_line(chess.Board(fen).fen(), [move, expected_reply]).split()[-1]}"
              f", Stockfish's reply {sf_reply and san_line(fen, [move, sf_reply]).split()[-1]}; {kind}")
        if strings:
            print("  plan:", strings[-1][:300])
    print(f"\n{count} of {len(rows)} positions lose more than {args.threshold}: {kinds}; "
          f"the engine expected Stockfish's reply in {seen_reply}")
    hybrid.quit()
    stockfish.quit()


if __name__ == "__main__":
    main()
