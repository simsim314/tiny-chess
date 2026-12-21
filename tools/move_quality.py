"""How good are an engine's moves on the graded positions (positions.py)? Plays `go nodes N` on each position and
reports, against Stockfish's grades: the mean win probability lost by the chosen move (best grade minus the
chosen move's grade), how often it picks the best move, and how often it blunders (loses more than 0.10 or 0.25).

  python3 tools/move_quality.py --positions tools/data/positions.jsonl --nodes 1000,10000,100000 \
      [--option SearchMode=mcts ...]
"""

import argparse
import os
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
HYBRID = ROOT / "tools/tiny-chess"
STOCKFISH = Path(os.environ.get("STOCKFISH", "stockfish"))  # any Stockfish binary; set STOCKFISH=/path


class Engine:
    def __init__(self, path, options):
        self.process = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.until("uciok")
        for name, value in options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.until("readyok")

    def send(self, text):
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()

    def until(self, token):
        while line := self.process.stdout.readline():
            if line.startswith(token):
                return line
        raise RuntimeError("engine exited")

    def move(self, fen, nodes):
        self.send(f"position fen {fen}\ngo nodes {nodes}")
        return self.until("bestmove").split()[1]

    def quit(self):
        self.send("quit")
        self.process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--nodes", default="1000,10000,100000")
    parser.add_argument("--option", action="append", default=[], help="Name=value, a UCI option")
    parser.add_argument("--engine", type=Path, default=HYBRID)
    parser.add_argument("--limit", type=int, default=0, help="only the first N positions")
    parser.add_argument("--stockfish-elo", type=int, default=0,
                        help="grade Stockfish 14.1 at this UCI_Elo instead (nodes = its node budget)")
    parser.add_argument("--repeats", type=int, default=1, help="passes over the positions (Stockfish's weakening "
                        "is random)")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.positions.open()]
    if args.limit:
        rows = rows[: args.limit]
    options = [tuple(o.split("=", 1)) for o in args.option]
    if args.stockfish_elo:
        options = [("Threads", "1"), ("Hash", "64"), ("UCI_LimitStrength", "true"), ("UCI_Elo", str(args.stockfish_elo))]
        engine = Engine(STOCKFISH, options)
        label = f"Stockfish 14.1 UCI_Elo {args.stockfish_elo}"
    else:
        engine = Engine(args.engine, options)
        label = " ".join(args.option) or "default"
    rows = rows * args.repeats
    print(f"{label}: {len(rows)} positions")
    print("   nodes   mean loss   best move   loss>0.10   loss>0.25   s/move")
    for nodes in [int(n) for n in args.nodes.split(",")]:
        losses, best_hits, start = [], 0, time.monotonic()
        for row in rows:
            grades = row["grades"]
            move = engine.move(row["fen"], nodes)
            best = max(grades.values())
            got = grades.get(move, min(grades.values()))  # an ungraded move (none expected) counts as the worst
            losses.append(best - got)
            best_hits += got >= best - 1e-9
        n = len(rows)
        print(f"{nodes:8d}   {sum(losses) / n:9.4f}   {best_hits / n:9.1%}   {sum(l > 0.10 for l in losses) / n:9.1%}"
              f"   {sum(l > 0.25 for l in losses) / n:9.1%}   {(time.monotonic() - start) / n:6.3f}", flush=True)
    engine.quit()


if __name__ == "__main__":
    main()
