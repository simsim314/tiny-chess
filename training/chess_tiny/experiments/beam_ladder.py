"""The beam engine against Stockfish 14.1 on an adaptive depth staircase, with a live dashboard.

One frozen checkpoint plays one game at a time from the starting position, the engine's colour alternating.
For variety, each side's first ``--noise-moves`` moves (10) are drawn at random from its top 5 moves among
those within ``--noise-margin`` (0.75 percentage points) of its best move's win probability: the engine's
own search values, and for Stockfish a 5-line analysis at its depth (centipawns as sigmoid(0.0024 cp)). A draw counts as not losing: the engine does not know about repetition, so a draw
usually means it was ahead and repeated.

* Climbing: from depth 1, every win or draw sends Stockfish one depth deeper, until the engine first loses.
* Testing: from then on each depth keeps its tally, and after each game at the current depth the 95% Wilson
  range of the engine's non-loss rate there decides: wholly above 50% -> one depth deeper; wholly below
  50% -> one depth back; otherwise stay and play on.

The staircase settles where the engine loses about half its games, or alternates between the two depths
that bracket that point. With ``--fixed-depth`` every game is against that depth instead (a match), and with
``--depths 4,5,6,7`` the games rotate through those depths. Given ``--ratings`` (a JSON {depth: Elo} file),
the page shows each depth's performance rating and the engine's live Elo: the maximum-likelihood rating
against all games at rated depths, draws as half a point and a Stockfish resignation as a win.

Stockfish resigns when its own search on its move sees a forced mate against it or a deficit of at least
``--resign-cp`` centipawns (default 2000, i.e. 20 pawns): the engine, which does not know about repetition,
could otherwise draw a won game. A resignation counts as an engine win. The page at http://127.0.0.1:<port>/ shows the game in progress, the tally and
verdict per depth, and the depth of every game played.

  python -m chess_tiny.experiments.beam_ladder --checkpoint model.pt --beam 100 --max-games 300 --output games.jsonl
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import threading
import time

import chess
import chess.engine
import torch

from .beam_engine import BeamEngine, load_model
from ..king_capture import compile_generator

STOCKFISH = Path(__file__).resolve().parents[2] / ".tools/stockfish-14.1/usr/games/stockfish"
PAGE = Path(__file__).with_name("beam_ladder.html")


WIN_SCALE = 0.0024  # Stockfish 14.1 centipawns to win probability, as the training labels.


def win_probability(score, side):
    """A Stockfish score as ``side``'s win probability."""
    own = score.pov(side)
    if own.is_mate():
        return 1.0 if own.mate() > 0 else 0.0
    return 1 / (1 + math.exp(-WIN_SCALE * own.score()))


def noisy_choice(scored, rng, top=5, margin=0.0075):
    """A random move among the ``top`` best-scored (move, win probability) pairs within ``margin`` of the best."""
    ranked = sorted(scored, key=lambda pair: -pair[1])[:top]
    return rng.choice([move for move, value in ranked if value >= ranked[0][1] - margin])


def wilson(successes, games, z=1.96):
    """The 95% Wilson score interval of a rate, or (0, 1) with no games."""
    if not games:
        return 0.0, 1.0
    rate = successes / games
    centre = (rate + z * z / (2 * games)) / (1 + z * z / games)
    half = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / (1 + z * z / games)
    return max(0.0, centre - half), min(1.0, centre + half)


def expected(rating, opponent):
    return 1 / (1 + 10 ** ((opponent - rating) / 400))


def fit_rating(results, ratings):
    """The maximum-likelihood rating against fixed-rated opponents, with a 95% half-width; None without games."""
    games = [(ratings[r["depth"]], r["score"]) for r in results if r["depth"] in ratings]
    if not games:
        return None
    total = sum(score for _, score in games)
    if total in (0, len(games)):  # No finite maximum: only a bound.
        return {"elo": None, "bound": "above" if total else "below", "games": len(games)}
    low, high = 0.0, 4000.0
    for _ in range(60):  # The expected total rises with the rating: bisect for the observed one.
        middle = (low + high) / 2
        if sum(expected(middle, opponent) for opponent, _ in games) < total:
            low = middle
        else:
            high = middle
    rating = (low + high) / 2
    information = sum(expected(rating, o) * (1 - expected(rating, o)) for o, _ in games) * (math.log(10) / 400) ** 2
    return {"elo": rating, "margin": 1.96 / math.sqrt(information), "games": len(games)}


def depth_summary(depth, rows, ratings=None):
    wins, losses = sum(r["score"] == 1 for r in rows), sum(r["score"] == 0 for r in rows)
    draws, games = len(rows) - wins - losses, len(rows)
    low, high = wilson(wins + draws, games)
    verdict = "better" if low > 0.5 else "worse" if high < 0.5 else "undecided"
    moves = sum(r["engine_moves"] for r in rows)
    score = (wins + 0.5 * draws) / games if games else None
    rated = (ratings or {}).get(depth)
    performance = None
    if rated is not None and games:
        clipped = min(max(score, 0.5 / games), 1 - 0.5 / games)  # A clean sweep still gives a finite number.
        performance = rated - 400 * math.log10(1 / clipped - 1)
    return {"depth": depth, "games": games, "wins": wins, "draws": draws, "losses": losses, "score": score,
            "rated": rated, "performance": performance,
            "resigned": sum(r.get("end") == "STOCKFISH_RESIGNED" for r in rows),
            "not_lost": (wins + draws) / games if games else None, "low": low, "high": high, "verdict": verdict,
            "think": sum(r["mean_think"] * r["engine_moves"] for r in rows) / max(moves, 1)}


def hopeless(score, side, resign_cp):
    """Whether Stockfish (to move as ``side``) sees a forced mate against it or a deficit of ``resign_cp``."""
    if score is None or resign_cp <= 0:
        return False
    own = score.pov(side)
    if own.is_mate():
        return own.mate() <= 0
    return own.score() <= -resign_cp


def next_depth(depth, results, climbing, max_depth=20, fixed=None):
    """The depth for the next game and whether the staircase is still climbing, after a game at ``depth``."""
    if fixed:
        return fixed, False
    last = results[-1]
    if climbing:
        if last["score"] > 0:  # A win or a draw: deeper.
            return min(depth + 1, max_depth), True
        climbing = False  # The first loss: from here each depth's tally decides.
    verdict = depth_summary(depth, [r for r in results if r["depth"] == depth])["verdict"]
    if verdict == "better":
        return min(depth + 1, max_depth), climbing
    if verdict == "worse":
        return max(depth - 1, 1), climbing
    return depth, climbing


class Ladder:
    def __init__(self, args):
        torch.set_num_threads(2)
        self.args = args
        library = args.scratch / "beam_moves_ladder.so"
        compile_generator(library, Path(__file__).with_name("beam_moves.c"))
        self.library = library
        self.model, self.path = load_model(args.checkpoint, args.device, args.choice)
        self.local = threading.local()
        self.lock = threading.Lock()
        self.live, self.results, self.next_id = {}, [], 0
        self.status, self.started = "starting", time.time()
        self.ratings = {int(k): float(v) for k, v in json.loads(args.ratings.read_text()).items()} if args.ratings else {}
        self.current_depth, self.climbing = (args.fixed_depth, False) if args.fixed_depth else (1, True)
        if args.depths:
            self.current_depth, self.climbing = args.depths[0], False
        self.rating_history = []  # The live Elo after each game (with ratings).
        if args.output.exists():  # Resume: replay the staircase over the games already played.
            for line in args.output.read_text().splitlines():
                if line.strip():
                    self.results.append(json.loads(line))
                    self.current_depth, self.climbing = self.after(self.results[-1]["depth"])
                    self.rating_history.append(self.rating_now())

    def after(self, depth):
        """The next game's depth (and whether still climbing) after a game at ``depth``."""
        if self.args.depths:
            return self.args.depths[len(self.results) % len(self.args.depths)], False
        return next_depth(depth, self.results, self.climbing, self.args.max_depth, self.args.fixed_depth)

    def rating_now(self):
        """The live Elo over the games so far, kept per game for the chart."""
        fit = fit_rating(self.results, self.ratings) if self.ratings else None
        return {"elo": fit["elo"], "margin": fit["margin"]} if fit and fit.get("elo") is not None else None

    def mode(self):
        return "match" if self.args.fixed_depth or self.args.depths else "climbing" if self.climbing else "testing"

    def tools(self):
        if not hasattr(self.local, "engine"):
            self.local.engine = BeamEngine(self.model, self.library, self.args.device, beam=self.args.beam,
                                           iterations=self.args.iterations)
            self.local.stockfish = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
            self.local.stockfish.configure({"Threads": 1, "Hash": 1})
        return self.local.engine, self.local.stockfish

    def play(self, depth, number):
        engine_white = number % 2 == 0
        engine, stockfish = self.tools()
        rng = random.Random(1_000_003 * self.args.seed + number)
        board = chess.Board()
        start, thinking, san, noisy = board.fen(), [], [], []
        with self.lock:
            game_id, self.next_id = self.next_id, self.next_id + 1
            self.live[game_id] = {"id": game_id, "depth": depth, "number": number, "engine_white": engine_white,
                                  "fen": board.fen(), "last": None, "moves": [], "eval": None, "think": None,
                                  "line": [], "ply": board.ply()}
        stockfish.protocol.send_line("ucinewgame")
        resigned = False
        try:
            while board.outcome(claim_draw=True) is None and board.ply() < 400:
                noise = board.fullmove_number <= self.args.noise_moves
                if (board.turn == chess.WHITE) == engine_white:
                    result = engine.search(board)
                    thinking.append(result["seconds"])
                    move = chess.Move.from_uci(result["move"])
                    if noise:
                        move = chess.Move.from_uci(noisy_choice([(m["uci"], m["win_probability"]) for m in result["root_moves"]],
                                                                rng, margin=self.args.noise_margin))
                    update = {"eval": result["win_probability"], "think": result["seconds"], "line": result["line"][:8]}
                elif noise:
                    lines = stockfish.analyse(board, chess.engine.Limit(depth=depth), multipv=5)
                    if hopeless(lines[0].get("score"), board.turn, self.args.resign_cp):
                        resigned = True
                        break
                    move = noisy_choice([(line["pv"][0], win_probability(line["score"], board.turn))
                                         for line in lines if line.get("pv")], rng, margin=self.args.noise_margin)
                    update = {}
                else:
                    played = stockfish.play(board, chess.engine.Limit(depth=depth), info=chess.engine.INFO_SCORE)
                    if hopeless(played.info.get("score"), board.turn, self.args.resign_cp):
                        resigned = True
                        break
                    move = played.move
                    update = {}
                if noise:
                    noisy.append(board.san(move))
                san.append(board.san(move))
                board.push(move)
                with self.lock:
                    self.live[game_id].update(fen=board.fen(), last=move.uci(), moves=san[-12:], ply=board.ply(),
                                              **update)
        finally:
            with self.lock:
                self.live.pop(game_id, None)
        outcome = None if resigned else board.outcome(claim_draw=True)
        white = 0.5 if outcome is None or outcome.winner is None else float(outcome.winner == chess.WHITE)
        score = 1.0 if resigned else white if engine_white else 1 - white
        end = "STOCKFISH_RESIGNED" if resigned else outcome.termination.name if outcome else "MAX_PLIES"
        row = {"number": number, "depth": depth, "engine_white": engine_white, "score": score, "end": end,
               "noisy_moves": noisy, "plies": board.ply(), "opening": start,
               "engine_moves": len(thinking), "mean_think": sum(thinking) / max(len(thinking), 1),
               "max_think": max(thinking, default=0), "final": board.fen(), "finished_at": time.time()}
        with self.lock:
            self.results.append(row)
            self.rating_history.append(self.rating_now())
            with self.args.output.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        return row

    def state(self):
        with self.lock:
            results, live = list(self.results), sorted(self.live.values(), key=lambda game: game["id"])
            rating_history = list(self.rating_history)
        by_depth = {}
        for row in results:
            by_depth.setdefault(row["depth"], []).append(row)
        depths = [depth_summary(d, rows, self.ratings) for d, rows in sorted(by_depth.items())]
        better = [d["depth"] for d in depths if d["verdict"] == "better"]
        worse = [d["depth"] for d in depths if d["verdict"] == "worse"]
        return {"status": self.status, "depth": self.current_depth, "climbing": self.climbing, "model": self.path.name,
                "fixed_depth": self.args.fixed_depth, "rotation": self.args.depths, "resign_cp": self.args.resign_cp,
                "ratings": self.ratings, "rating": fit_rating(results, self.ratings) if self.ratings else None,
                "noise_moves": self.args.noise_moves, "noise_margin": self.args.noise_margin,
                "beam": self.args.beam, "max_games": self.args.max_games, "elapsed": time.time() - self.started,
                "depths": depths, "live": live, "highest_better": max(better, default=None),
                "lowest_worse": min(worse, default=None),
                "history": [{"depth": r["depth"], "score": r["score"], "rating": rating}
                            for r, rating in zip(results, rating_history + [None] * len(results))],
                "recent": [{k: r[k] for k in ("number", "depth", "engine_white", "score", "end", "plies", "mean_think")}
                           for r in results[-16:]][::-1]}

    def run(self):
        self.status = self.mode()
        while len(self.results) < self.args.max_games:
            depth = self.current_depth
            self.play(depth, len(self.results))
            self.current_depth, self.climbing = self.after(depth)
            self.status = self.mode()
        self.status = "finished"


def serve(ladder, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/state.json"):
                body, kind = json.dumps(ladder.state()).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                body, kind = PAGE.read_bytes(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="A checkpoint file, frozen for the whole ladder")
    parser.add_argument("--choice", default="best", help="If --checkpoint is a run folder")
    parser.add_argument("--beam", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--max-games", type=int, default=300, help="Games in all")
    parser.add_argument("--max-depth", type=int, default=20)
    parser.add_argument("--fixed-depth", type=int, help="A match against this depth instead of the staircase")
    parser.add_argument("--depths", type=lambda text: [int(d) for d in text.split(",")],
                        help="Rotate through these depths, one game each in turn (e.g. 4,5,6,7)")
    parser.add_argument("--ratings", type=Path, help="JSON {depth: Elo} for performance ratings and the live Elo")
    parser.add_argument("--resign-cp", type=int, default=2000,
                        help="Stockfish resigns at a deficit of this many centipawns or a mate against it (0: never)")
    parser.add_argument("--seed", type=int, default=1, help="Seeds the noisy choices: game n has its own")
    parser.add_argument("--noise-moves", type=int, default=10, help="Moves per side drawn from the top 5")
    parser.add_argument("--noise-margin", type=float, default=0.0075,
                        help="Noisy moves may lose at most this much win probability against the best")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=8795)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp"))
    args = parser.parse_args()
    ladder = Ladder(args)
    serve(ladder, args.port)
    print(f"Live at http://127.0.0.1:{args.port}/ · {ladder.path.name}, beam {args.beam}", flush=True)
    ladder.run()
    state = ladder.state()
    for row in state["depths"]:
        print(json.dumps(row), flush=True)
    threading.Event().wait()  # Keep the page up with the final results until stopped.


if __name__ == "__main__":
    main()
