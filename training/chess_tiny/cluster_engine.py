"""Single-move engine over all material-cluster value models.

Each legal move is applied once, and the resulting position is scored by the
model of *its own* material cluster, so a capture that changes the cluster is
judged by the specialist for the new material. The engine plays the move that
leaves the opponent with the lowest win score. There is no search.
"""

import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from threading import Lock, Thread
import time

import chess
import numpy as np
import torch
from torch.nn import functional as F

from .king_capture import NO_SQUARE, Board, KingCapture, compile_generator, touching
from .value_delta import BinnedPieceValueEvaluator, SuccessorEncoder
from .value_play import PIECE_BY_TOKEN, MaterialRules, ValueModelUnavailable, cluster_name, cluster_order


RUN = Path("/mnt/verb/chess-tiny/runs/move-value-material-clusters")
RULES = Path("/mnt/verb/chess-tiny/analysis/material-inventories-2026-11-24/material-clusters.json")


class ClusterEnsemble(MaterialRules):
    """Cluster checkpoints stacked into one batched evaluator.

    Checkpoints load lazily: a cluster's model is read only when a position
    in that cluster must be scored, and is reloaded when its file changes.
    """

    def __init__(self, directory=RUN, rules=RULES):
        super().__init__(Path(rules))
        self.directory = Path(directory)
        self.keys = sorted(self.rules, key=cluster_order)
        self.slot = {key: i for i, key in enumerate(self.keys)}
        lows = np.full((len(self.keys), len(self.features)), np.iinfo(np.int32).min, dtype=np.int64)
        highs = np.full_like(lows, np.iinfo(np.int32).max)
        for key, tests in self.rules.items():
            for feature, low, high in tests:
                if low is not None:
                    lows[self.slot[key], feature] = low
                if high is not None:
                    highs[self.slot[key], feature] = high
        self.lows, self.highs = lows, highs
        self.signatures = {}
        self.trained = {}
        self.tables = self.norm_weight = self.norm_bias = self.weight = self.bias = None
        self.loaded = np.zeros(len(self.keys), dtype=bool)
        self.lock = Lock()
        self.queue = []
        self.prefetcher = None

    def path(self, key):
        return self.directory / cluster_name(key) / "last.pt"

    def changed(self, key):
        """File signature if the checkpoint exists and differs from the loaded one."""
        try:
            stat = self.path(key).stat()
        except FileNotFoundError:
            return None
        signature = stat.st_ino, stat.st_mtime_ns, stat.st_size
        return None if self.signatures.get(key) == signature else signature

    def refresh(self, keys=None):
        """Load needed checkpoints, or reload one whose file changed (e.g. still training)."""
        for key in self.keys if keys is None else sorted(keys, key=cluster_order):
            signature = self.changed(key)
            if signature is not None:
                self.install(key, signature, self.read(key))

    def prefetch(self, first=()):
        """Load ``first`` clusters, then all others, in a background thread.

        The thread reads each file without the lock and holds it only to swap
        the weights in, so a move request never waits on the disk for a
        cluster it does not need.
        """
        with self.lock:
            self.queue = [*dict.fromkeys(first), *(key for key in self.keys if key not in first)]
            if self.prefetcher is None or not self.prefetcher.is_alive():
                self.prefetcher = Thread(target=self.prefetch_worker, daemon=True)
                self.prefetcher.start()

    def prefetch_worker(self):
        while True:
            with self.lock:
                while self.queue and self.loaded[self.slot[self.queue[0]]]:
                    self.queue.pop(0)
                if not self.queue:
                    return
                key = self.queue.pop(0)
                signature = self.changed(key)
            if signature is None:
                continue
            try:
                saved = self.read(key)
                with self.lock:
                    if self.changed(key) == signature:  # Not loaded meanwhile by a move request.
                        self.install(key, signature, saved)
            except Exception as error:  # A half-written or invalid file must not stop the others.
                print(f"Prefetch of cluster {key} failed: {error}", flush=True)

    def read(self, key):
        started = time.monotonic()
        path = self.path(key)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        setup = saved["setup"]
        if setup["architecture"] != BinnedPieceValueEvaluator.architecture:
            raise ValueModelUnavailable(f"{path} is not a {BinnedPieceValueEvaluator.architecture} checkpoint.")
        if setup.get("material_cluster") != key:
            raise ValueModelUnavailable(f"{path} holds cluster {setup.get('material_cluster')}, expected {key}.")
        saved["seconds"] = time.monotonic() - started
        return saved

    def install(self, key, signature, saved):
        model = BinnedPieceValueEvaluator()
        model.load_state_dict(saved["model"])
        base = model.embeddings.detach()
        # Same table as BoardValue128.encode: tokens 13–15 add to empty / rooks.
        table = torch.cat((base[:, :, :13], base[:, :, 13:] + base[:, :, [0, 4, 10]]), dim=2).flatten(0, 2)
        if self.tables is None:
            count, width = len(self.keys), table.shape[1]
            self.tables = torch.zeros(count, *table.shape)
            self.norm_weight = torch.ones(count, width)
            self.norm_bias = torch.zeros(count, width)
            self.weight = torch.zeros(count, *model.network.weight.shape)
            self.bias = torch.zeros(count, *model.network.bias.shape)
            self.centers = model.value_centers.clone()
            self.eps = model.normalization.eps
        slot = self.slot[key]
        self.tables[slot] = table
        self.norm_weight[slot] = model.normalization.weight.detach()
        self.norm_bias[slot] = model.normalization.bias.detach()
        self.weight[slot] = model.network.weight.detach()
        self.bias[slot] = model.network.bias.detach()
        self.loaded[slot] = True
        self.trained[key] = saved["cursor"].get("positions")
        self.signatures[key] = signature
        print(f"Loaded cluster {key} checkpoint ({self.trained[key] or 0:,} positions) "
              f"in {saved['seconds']:.1f}s", flush=True)

    def clusters(self, positions):
        """Material cluster ID of each encoded position (N, 65)."""
        squares = PIECE_BY_TOKEN[positions[:, :64].numpy()]
        inventories = np.stack([(squares == piece).sum(axis=1) for piece in range(1, 13)], axis=1)
        features = inventories @ self.features.T
        matches = ((features[:, None] >= self.lows) & (features[:, None] <= self.highs)).all(axis=2)
        if not (matches.sum(axis=1) == 1).all():
            raise ValueError("Exactly one cluster rule must match each material inventory.")
        # Object dtype keeps integer and split ("12.A") IDs as Python values.
        return squares, inventories, np.asarray(self.keys, dtype=object)[matches.argmax(axis=1)]

    @torch.inference_mode()
    def values(self, positions):
        """Win score in [0, 1] for the side to move in each position, and its cluster."""
        squares, inventories, keys = self.clusters(positions)
        kings = inventories[:, 5] + inventories[:, 11]
        terminal = kings < 2  # The side to move has just lost its king.
        bare = ~terminal & (inventories.sum(axis=1) == 2)
        needed = ~(terminal | bare)
        values = torch.zeros(len(positions))
        for row in np.flatnonzero(bare):
            pair = np.flatnonzero((squares[row] == 6) | (squares[row] == 12))
            values[row] = 1 if touching(*map(int, pair)) else .5
        if needed.any():
            with self.lock:
                values[torch.from_numpy(needed)] = self.network(positions[needed], keys[needed])
        return values, keys

    def network(self, rows, keys):
        self.refresh(set(keys))
        missing = sorted({key for key in keys if not self.loaded[self.slot[key]]}, key=cluster_order)
        if missing:
            raise ValueModelUnavailable(f"No checkpoint yet for cluster(s) {missing}.")
        slots = torch.as_tensor([self.slot[key] for key in keys])
        index = rows[:, :64].long() + 16 * torch.arange(64) + 1024 * rows[:, 64:].long()
        hidden = self.tables[slots[:, None], index].sum(dim=1)
        hidden = F.layer_norm(hidden, hidden.shape[-1:], eps=self.eps)
        hidden = hidden * self.norm_weight[slots] + self.norm_bias[slots]
        logits = torch.einsum("nd,nkd->nk", hidden, self.weight[slots]) + self.bias[slots]
        return logits.softmax(dim=1) @ self.centers

    def info(self):
        return {"policy": "cluster-ensemble", "available": sum(self.path(key).is_file() for key in self.keys),
                "loaded": int(self.loaded.sum()), "total": len(self.keys)}

    def models(self):
        rows = []
        for key in self.keys:
            folder = self.path(key).parent
            progress = {}
            try:
                progress = json.loads((folder / "progress.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            rows.append({"cluster": key, "rule": self.descriptions[key], "checkpoint": str(self.path(key)),
                         "loaded": bool(self.loaded[self.slot[key]]), "positions_trained": self.trained.get(key, progress.get("positions_trained")),
                         "status": progress.get("status"), "value_score_mae": progress.get("value_score_mae")})
        return rows


def move_name(board, move):
    source, target = divmod(move, 64)
    piece = board.squares[source]
    promotion = "q" if piece in (1, 7) and target // 8 in (0, 7) else ""
    return chess.square_name(source) + chess.square_name(target) + promotion


class SingleMoveEngine:
    """Play the move whose resulting position is worst for the opponent."""

    def __init__(self, library, ensemble):
        self.rules = KingCapture(library)
        self.successors = SuccessorEncoder(library)
        self.ensemble = ensemble

    def rank(self, board):
        moves = self.rules.moves(board)
        if not moves:
            return []
        positions = self.successors(board, moves)[1:]
        values, keys = self.ensemble.values(positions)
        enemy_king = board.king[board.side ^ 1]
        ranked = []
        for move, value, key in zip(moves, values, keys, strict=True):
            if move & 63 == enemy_king:
                score = 1.0
            elif self.king_hangs(board, move):
                # Training labels such positions exactly 1 for the opponent; apply the rule
                # rather than trusting the network's estimate of it.
                score = 0.0
            else:
                score = 1 - float(value)
            ranked.append((move, score, key))
        return sorted(ranked, key=lambda entry: entry[1], reverse=True)

    def king_hangs(self, board, move):
        """True if, after ``move``, the opponent can capture the mover's king."""
        child = Board.from_buffer_copy(board)
        self.rules.library.kc_apply(ct.byref(child), move)
        king = child.king[child.side ^ 1]
        return any(reply & 63 == king for reply in self.rules.moves(child))

    def prefetch(self, board, plies=2):
        """Background-load the clusters reachable within ``plies``, most frequent first."""
        frontier, seen = [board], Counter()
        for _ in range(plies):
            following = []
            for parent in frontier:
                moves = self.rules.moves(parent)
                if not moves:
                    continue
                children = self.successors(parent, moves)[1:]
                seen.update(self.ensemble.clusters(children)[2].tolist())
                for move in moves:
                    child = Board.from_buffer_copy(parent)
                    self.rules.library.kc_apply(ct.byref(child), move)
                    if NO_SQUARE not in child.king:
                        following.append(child)
            frontier = following
        self.ensemble.prefetch([key for key, _ in seen.most_common()])

    def choose(self, board):
        ranked = self.rank(board)
        return ranked[0] if ranked else None


def with_engine(function, directory=RUN, rules=RULES):
    with TemporaryDirectory() as folder:
        library = Path(folder) / "engine.so"
        compile_generator(library, Path(__file__).with_name("value_delta.c"))
        return function(SingleMoveEngine(library, ClusterEnsemble(directory, rules)))


def run(args):
    torch.set_num_threads(1)

    def go(engine):
        if args.info:
            for row in engine.ensemble.models():
                print(f"{row['cluster']!s:>4}  {row['status'] or '-':9s}  "
                      f"{row['positions_trained'] or 0:>11,}  mae={row['value_score_mae'] or 0:.4f}  {row['rule']}")
            return
        board = engine.rules.parse(args.fen)
        for ply in range(args.plies):
            ranked = engine.rank(board)
            if not ranked:
                print("No moves: draw.")
                return
            move, score, cluster = ranked[0]
            if ply == 0 or args.plies == 1:
                for candidate, value, key in ranked[:args.top]:
                    print(f"  {move_name(board, candidate):6s} {value:.4f}  cluster {key}")
            print(f"{ply + 1:3d}. {move_name(board, move)}  score {score:.4f}  (cluster {cluster})")
            board = engine.rules.play(board, move)
            if NO_SQUARE in board.king:
                print(f"King captured: {'white' if board.king[1] == NO_SQUARE else 'black'} wins.")
                return
        print(engine.rules.format(board))

    with_engine(go, args.run, args.rules)
