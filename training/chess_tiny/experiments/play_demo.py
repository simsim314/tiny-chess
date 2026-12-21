"""Local browser game against a fixed king-capture policy checkpoint."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import chess
import pyarrow as pa
import torch
from torch.nn import functional as F

from .. import permissive_policy
from ..king_capture import KingCapture, NO_SQUARE, compile_generator
from ..value_delta import SuccessorEncoder, VALUE_EVALUATORS
from ..value_play import (MaterialClusterValues, PieceCountValues, ValueModelUnavailable,
                         board_specialist, rank_specialists)


ASSETS = Path(__file__).with_suffix("")
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
COLORS = ("white", "black")
PIECES = ".PNBRQKpnbrqk"
VALUE_POLICIES = ("value", "piece-count", "material-cluster", "cluster-ensemble", "expert-system")


class Demo:
    def __init__(self, checkpoint, library, *, policy="main", material_rules=None):
        self.engine = KingCapture(library)
        self.routed = None
        self.value = policy in VALUE_POLICIES
        self.cluster = None
        self.expert = None
        if policy == "expert-system":
            from ..cluster_engine import SingleMoveEngine
            # The player picks a checkpoint of the run; it is read at the start of each game, then fixed.
            self.run, self.experts, self.choice, self.choices = Path(checkpoint), {}, None, {}
            try:
                self.expert = self.select(None)
            except ValueModelUnavailable:  # A fresh run: each game asks again.
                from ..expert_value import ExpertCheckpoint
                self.expert = ExpertCheckpoint(self.run)
            self.cluster = SingleMoveEngine(library, self.expert)
            return
        if policy == "cluster-ensemble":
            from ..cluster_engine import ClusterEnsemble, SingleMoveEngine
            if material_rules is None:
                raise ValueError("Supply the material-clusters.json rules.")
            self.cluster = SingleMoveEngine(library, ClusterEnsemble(checkpoint, material_rules))
            self.routed = self.cluster.ensemble
            # Load what the first move needs, then the rest while the player thinks.
            self.cluster.prefetch(self.engine.parse(chess.STARTING_FEN), plies=1)
            return
        if policy in ("piece-count", "material-cluster"):
            self.successors = SuccessorEncoder(library)
            if policy == "piece-count":
                self.routed = PieceCountValues(checkpoint)
            else:
                if material_rules is None:
                    raise ValueError("Supply the material-clusters.json rules.")
                self.routed = MaterialClusterValues(checkpoint, material_rules)
            return
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        setup = saved["setup"]
        architecture = setup["architecture"]
        if self.value:
            if architecture not in VALUE_EVALUATORS:
                raise ValueError("Choose a move-value checkpoint for the value evaluator.")
            self.model = VALUE_EVALUATORS[architecture]()
            self.model.load_state_dict(saved["model"])
            self.model.requires_grad_(False).eval()
            self.successors = SuccessorEncoder(library)
            self.info = {"pairs": saved["cursor"]["pairs"], "policy": policy, "width": self.model.width}
            return
        block_counts = {permissive_policy.ONE_HOT_ARCHITECTURE: 16,
                        permissive_policy.DEEP_ONE_HOT_ARCHITECTURE: 32}
        if architecture not in block_counts or setup.get("destination_ensemble"):
            raise ValueError("Choose a single-policy 16- or 32-block king-capture checkpoint.")
        self.model = permissive_policy.OneHotPolicy(deep=block_counts[architecture] == 32)
        self.model.auxiliary_logit_inputs = setup.get("auxiliary_logit_inputs", False)
        self.model.aux_source_block = setup.get("auxiliary_source_block", self.model.aux_source_block)
        self.model.aux_destination_block = setup.get("auxiliary_destination_block", self.model.aux_destination_block)
        if block_counts[architecture] == 16 and setup.get("source_side_blocks"):
            self.model.add_source_side(setup["source_side_blocks"])
        self.model.load_state_dict(saved["model"])
        self.model.requires_grad_(False).eval()
        self.codec = permissive_policy.PositionInput(library)
        self.auxiliary = policy == "auxiliary"
        self.info = {"blocks": block_counts[architecture], "positions": saved["cursor"]["positions"], "policy": policy}

    @torch.inference_mode()
    def rank(self, board, moves):
        values = self.model(self.successors(board, moves))
        deltas = (1 - values[1:] - values[0]).tolist()
        return sorted(zip(moves, deltas, strict=True), key=lambda entry: entry[1], reverse=True)

    @torch.inference_mode()
    def choose(self, board):
        tokens, turn, _ = map(torch.from_numpy, self.codec.fens(pa.array([self.engine.format(board)])))
        model = self.model
        encoded = model.board_input(tokens, turn)
        source_tap, shared = model.source_features(encoded)
        descriptor = model.source_descriptor(shared, encoded)
        if self.auxiliary:
            auxiliary_source = descriptor if model.auxiliary_logit_inputs else source_tap
            source_scores = model.source_auxiliary(auxiliary_source, encoded)
        else:
            source_scores = model.source_head(descriptor)
        source = source_scores.masked_fill(~model.own_squares(tokens, turn), -torch.inf).argmax(1)
        choice = F.one_hot(source, num_classes=64).to(encoded.dtype)
        destination_tap, features = model.destination_features(shared, encoded, choice)
        target_scores = (model.destination_auxiliary(destination_tap, encoded, choice) if self.auxiliary
                         else model.destination_head(features))
        return 64 * source.item() + target_scores.argmax().item()

    def select(self, key, new=True):
        """The checkpoint called ``key`` (default: best, else the first available).

        Mid-game (``new`` false) a loaded checkpoint stays loaded even if its file was replaced, as the
        highest-Elo file is when the rating sets a new high; one never loaded follows the current file.
        """
        from ..expert_value import ExpertCheckpoint, checkpoint_choices

        choices = checkpoint_choices(self.run)
        if not choices:
            raise ValueModelUnavailable(f"No checkpoint yet in {self.run}.")
        key = key or ("best" if "best" in choices else next(iter(choices)))
        if key not in choices:
            raise ValueError("Choose one of the listed checkpoints.")
        label, path = choices[key]
        loaded = key in self.experts and self.experts[key].model is not None
        if key not in self.experts or ((new or not loaded) and self.experts[key].path != path):
            self.experts[key] = ExpertCheckpoint(path)
        self.choice, self.choices = key, choices
        return self.experts[key]

    def turn(self, payload, *, new):
        side = payload.get("side")
        if side not in COLORS:
            raise ValueError("Choose White or Black.")
        human = COLORS.index(side)
        last_move = None
        if self.expert is not None:
            self.expert = self.cluster.ensemble = self.select(payload.get("checkpoint"), new)
        if new:
            board = self.engine.parse(chess.STARTING_FEN)
            if self.expert is not None:
                self.expert.reload()
        else:
            fen, source, target = (payload.get(key) for key in ("fen", "from", "to"))
            if not isinstance(fen, str) or len(fen) >= 128 or not fen.isascii():
                raise ValueError("Invalid game position.")
            board = self.engine.parse(fen)
            if board.side != human:
                raise ValueError("It is the model's turn.")
            if any(type(square) is not int or not 0 <= square < 64 for square in (source, target)):
                raise ValueError("Select a source and destination square.")
            last_move = 64 * source + target
            board = self.engine.play(board, last_move)

        model_move = violation = None
        ranked = []
        moves = self.engine.moves(board)
        model_info = (self.expert.info() if self.expert is not None else
                      self.routed.info() if self.routed is not None else self.info)
        if moves and board.side != human:
            if self.value:
                if self.cluster is not None:
                    scored = self.cluster.rank(board)
                    ranked = [(move, score) for move, score, _ in scored]
                    if self.expert is not None:
                        model_info = self.expert.info()
                    else:
                        model_info.update(self.routed.info(), specialist=f"Material cluster {scored[0][2]}")
                elif self.routed is not None:
                    ranked, used = rank_specialists(self.routed, self.successors(board, moves), moves)
                    model_info.update(used)
                else:
                    ranked = self.rank(board, moves)
                model_move = ranked[0][0]
            else:
                model_move = self.choose(board)
            last_move = model_move
            if model_move in moves:
                board = self.engine.play(board, model_move)
                moves = self.engine.moves(board)
            else:
                source = model_move >> 6
                violation = "destination" if any(move >> 6 == source for move in moves) else "source"
                moves = ()

        legal = {}
        for move in moves:
            legal.setdefault(move >> 6, []).append(move & 63)
        pieces = list(board.squares)
        outcome = None
        if violation:
            outcome = "illegal"
            source, target = divmod(model_move, 64)
            if source != target:
                # Render the attempted displacement without applying chess rules to an invalid move.
                pieces[target], pieces[source] = pieces[source], 0
        elif NO_SQUARE in board.king:
            outcome = "black" if board.king[0] == NO_SQUARE else "white"
        elif not moves:
            outcome = "draw"
        if self.cluster is not None and self.expert is None and moves and not violation:
            self.cluster.prefetch(board)
        if self.routed is not None:
            model_info["currentSpecialist"] = board_specialist(self.routed, board)
        if self.expert is not None:
            model_info.update(choice=self.choice,
                              choices=[{"key": key, "label": label} for key, (label, _) in self.choices.items()])
        return {"side": side, "fen": self.engine.format(board), "turn": COLORS[board.side],
                "pieces": "".join(PIECES[piece] for piece in pieces), "legal": legal,
                "lastMove": divmod(last_move, 64) if last_move is not None else None,
                "modelMove": divmod(model_move, 64) if model_move is not None else None,
                "outcome": outcome, "model": model_info, "modelIllegal": violation,
                "modelCandidates": [{"move": divmod(move, 64), "delta": delta} for move, delta in ranked]}


def serve(checkpoint, port=8777, *, policy="main", material_rules=None):
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        library = Path(folder) / "demo.so"
        source = "value_delta.c" if policy in VALUE_POLICIES else "permissive_policy.c"
        compile_generator(library, Path(__file__).parent.parent / source)
        demo = Demo(checkpoint, library, policy=policy, material_rules=material_rules)

        class Handler(BaseHTTPRequestHandler):
            def reply(self, content, media_type, status=200):
                self.send_response(status)
                self.send_header("Content-Type", f"{media_type}; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)

            def reply_json(self, data, status=200):
                self.reply(json.dumps(data).encode(), "application/json", status)

            def do_GET(self):
                asset = FILES.get(urlsplit(self.path).path)
                if asset is None:
                    self.send_error(404)
                    return
                filename, media_type = asset
                self.reply((ASSETS / filename).read_bytes(), media_type)

            def do_POST(self):
                path = urlsplit(self.path).path
                if path not in ("/api/game", "/api/move"):
                    self.send_error(404)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 2048 or self.headers.get_content_type() != "application/json":
                        raise ValueError("Expected a game request in JSON.")
                    payload = json.loads(self.rfile.read(size))
                    if not isinstance(payload, dict):
                        raise ValueError("Invalid game request.")
                    result = demo.turn(payload, new=path == "/api/game")
                except ValueModelUnavailable as error:
                    self.reply_json({"error": str(error)}, 503)
                except ValueError as error:
                    self.reply_json({"error": str(error)}, 400)
                else:
                    self.reply_json(result)

        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
            print(f"Chess demo at http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
