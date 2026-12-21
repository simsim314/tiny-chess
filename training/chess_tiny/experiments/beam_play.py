"""Play the beam engine in a browser at a chosen, rated setup.

The page sends the whole game as a list of UCI moves, so the server keeps no game state and the engine sees
the game's history (for repetition). With ``think`` false the server only replays the moves, so the page can
show the human's move before the engine's reply.

The setups and their ratings come from ``--setups`` (a JSON file: ``checkpoint`` and a list of ``setups``, each
with ``key``, ``beam``, ``depth`` (plies; null for no cap), ``elo``, ``margin``, ``games`` and ``source``). The
engine plays that checkpoint, the one the ratings were measured with. A setup with a depth reads its main line
to that depth before it stops (``full_depth``), as in the tournament that rated it; at 1 ply any beam is the
model's single best move. Ratings are on the Stockfish-anchored scale (depth 2 = 1725).

The player may also pick another network: the rated checkpoint, or any checkpoint of the ``--run`` folder that
the residual-experts play page lists (best, latest, every Elo record, the starting model). The setups and
their ratings stay the same; they were measured with the rated checkpoint only. A changed file (``latest``, or
``best`` after a new record) is read again only at the start of a game.

  python -m chess_tiny.experiments.beam_play --setups /mnt/verb/chess-tiny/beam-play/setups.json --port 8796
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading

import chess
import torch

from .beam_engine import BeamEngine, load_model
from ..expert_value import checkpoint_choices
from ..king_capture import compile_generator

PAGE = Path(__file__).with_name("beam_play.html")
SETUPS = Path("/mnt/verb/chess-tiny/beam-play/setups.json")
RUN = Path("/mnt/verb/chess-tiny/runs/residual-bins-games-2026-11-27")
RATED = "rated"
KEEP = 4  # Most networks held in memory at once.


def outcome(board):
    """The game's result as {winner: 'white'/'black'/None, reason}, or None while it goes on."""
    done = board.outcome(claim_draw=True)
    if done is None:
        return None
    reason = done.termination.name.lower().replace("_", " ")
    return {"winner": None if done.winner is None else "white" if done.winner else "black", "reason": reason}


def legal_targets(board):
    """{from square name: [to square names]} for the side to move."""
    targets = {}
    for move in board.legal_moves:
        targets.setdefault(chess.square_name(move.from_square), set()).add(chess.square_name(move.to_square))
    return {source: sorted(found) for source, found in targets.items()}


class _Unset:
    """Placeholder until a search sets the engine's model."""

    def eval(self):
        return self


class Player:
    def __init__(self, args, model=None):
        torch.set_num_threads(2)
        self.args, self.engines, self.lock = args, {}, threading.Lock()
        saved = json.loads(args.setups.read_text())
        self.checkpoint = Path(saved["checkpoint"])
        self.setups = {setup["key"]: setup for setup in saved["setups"]}
        self.default = min(self.setups.values(), key=lambda setup: abs(setup["elo"] - 1700))["key"]
        self.library = Path(tempfile.mkdtemp(dir=args.scratch)) / "beam_moves_play.so"
        compile_generator(self.library, Path(__file__).with_name("beam_moves.c"))
        self.run = getattr(args, "run", None)
        self.models = {}  # path -> (file stamp, model), most recently used last.
        self.model = model  # A stand-in model for every network (tests).

    def engine(self, key):
        setup = self.setups[key]
        if key not in self.engines:
            depth = setup["depth"]
            model = self.model if self.model is not None else _Unset()
            self.engines[key] = BeamEngine(model, self.library, self.args.device, beam=setup["beam"],
                                           iterations=self.args.iterations, max_depth=depth, full_depth=depth is not None)
        return self.engines[key]

    def networks(self):
        """{key: (label, path)}: the rated checkpoint first, then the run's checkpoints as the play page lists them."""
        found = {RATED: (f"Rated model ({self.checkpoint.stem.removeprefix('frozen-')}, the setups were rated with it)",
                         self.checkpoint)}
        if self.run is not None and Path(self.run).exists():
            found.update(checkpoint_choices(self.run))
        return found

    def network(self, key, fresh):
        """The model for network ``key`` (unknown: the rated one) and its key and label. A file that changed
        since it was loaded is read again only when ``fresh`` (the start of a game)."""
        found = self.networks()
        key = key if key in found else RATED
        label, path = found[key]
        if self.model is not None:
            return self.model, key, label
        stat = Path(path).stat()
        stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        held = self.models.pop(path, None)
        if held is None or (fresh and held[0] != stamp):
            held = (stamp, load_model(path, self.args.device)[0])
        self.models[path] = held
        while len(self.models) > KEEP:
            self.models.pop(next(iter(self.models)))
        return held[1], key, label

    def think(self, board, key, network=None):
        """The engine's reply at setup ``key`` with ``network``, as the page shows it, or None at a mate or draw."""
        with self.lock:  # One search at a time on the shared GPU.
            model, network, label = self.network(network, fresh=len(board.move_stack) <= 1)
            engine = self.engine(key)
            engine.model = model
            result = engine.search(board)
        if result is None:
            return None
        reply = {name: result[name] for name in ("san", "move", "win_probability", "mate_in", "line", "reason",
                                                   "iterations", "nodes", "depth", "seconds")}
        return {**reply, "top": result["root_moves"][:8], "setup": key, "network": network, "network_label": label}

    def state(self, request):
        """Replay the request's moves; if it is the engine's turn, search and play; return the new position.
        ``resign`` ends the game as a loss for the human."""
        board = chess.Board()
        for uci in request.get("moves", []):
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"Illegal move {uci} at ply {len(board.move_stack) + 1}.")
            board.push(move)
        human = request.get("human", "white")
        key = request.get("setup") if request.get("setup") in self.setups else self.default
        reply = None
        if request.get("think", True) and not request.get("resign") and outcome(board) is None \
                and (board.turn == chess.WHITE) != (human == "white"):
            reply = self.think(board, key, request.get("network"))
            if reply is not None:
                board.push_uci(reply["move"])
        ended = outcome(board)
        if request.get("resign") and ended is None:
            ended = {"winner": "black" if human == "white" else "white", "reason": "resignation"}
        san, replay = [], chess.Board()
        for move in board.move_stack:
            san.append(replay.san(move))
            replay.push(move)
        last = board.move_stack[-1] if board.move_stack else None
        return {"moves": [move.uci() for move in board.move_stack], "san": san, "fen": board.fen(),
                "turn": "white" if board.turn else "black", "check": board.is_check(),
                "legal": legal_targets(board) if ended is None else {}, "outcome": ended, "engine": reply,
                "last": [chess.square_name(last.from_square), chess.square_name(last.to_square)] if last else None}


def serve(player, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] in ("/", "/index.html"):
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/setup":
                networks = [{"key": key, "label": label, "file": Path(path).name}
                            for key, (label, path) in player.networks().items()]
                setup = {"setups": list(player.setups.values()), "default": player.default,
                         "checkpoint": player.checkpoint.name, "iterations": player.args.iterations,
                         "networks": networks, "network": RATED}
                self.reply(200, json.dumps(setup).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/play":
                self.send_error(404)
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self.reply(200, json.dumps(player.state(request)).encode())
            except (ValueError, KeyError) as error:
                self.reply(400, json.dumps({"error": str(error)}).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Beam engine at http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setups", type=Path, default=SETUPS, help="Rated setups and the checkpoint they were rated with")
    parser.add_argument("--run", type=Path, default=RUN, help="Training run whose checkpoints the player may choose")
    parser.add_argument("--iterations", type=int, default=30, help="Most iterations per move")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()), help="Where to build the move generator")
    args = parser.parse_args()
    serve(Player(args), args.port)


if __name__ == "__main__":
    main()
