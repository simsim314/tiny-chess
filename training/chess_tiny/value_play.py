"""Dispatch king-capture value inference to trained specialists."""

import json
from threading import Lock

import numpy as np
import torch

from .king_capture import touching
from .value_delta import PIECE_RANGES, VALUE_EVALUATORS


MATERIAL_FIELDS = tuple(f"{color}_{piece}" for color in ("white", "black")
                        for piece in ("pawn", "knight", "bishop", "rook", "queen", "king"))
# En passant marks an empty square. Castling tokens still represent rooks.
PIECE_BY_TOKEN = np.array([*range(13), 0, 4, 10])


MAX_RULE_TESTS = 6


def cluster_name(key):
    """Directory name of a material cluster: cluster-07, or cluster-12.A for one half of a split."""
    return f"cluster-{key:02d}" if isinstance(key, int) else f"cluster-{key}"


def cluster_order(key):
    """Sort key placing split halves (12.A, 12.B) where their parent cluster 12 was."""
    head, _, tail = str(key).partition(".")
    return int(head), tail


def parse_cluster(text):
    return int(text) if str(text).isdigit() else str(text)


class ValueModelUnavailable(ValueError):
    pass


class ValueCheckpoints:
    def __init__(self, directory, names):
        self.paths = {key: directory / name / "last.pt" for key, name in names.items()}
        self.models = {}
        self.lock = Lock()

    def info(self):
        return {"available": sum(path.is_file() for path in self.paths.values()), "total": len(self.paths)}

    def get(self, key):
        path = self.paths[key]
        with self.lock:
            try:
                stat = path.stat()
            except FileNotFoundError as error:
                raise ValueModelUnavailable(f"Waiting for checkpoint {path.parent.name}/last.pt.") from error
            signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if key not in self.models or self.models[key][0] != signature:
                saved = torch.load(path, weights_only=True, map_location="cpu")
                setup = saved["setup"]
                architecture = setup["architecture"]
                if architecture not in VALUE_EVALUATORS:
                    raise ValueModelUnavailable(f"{path.parent.name} needs a move-value checkpoint.")
                expected = setup.get("piece_range" if isinstance(key, tuple) else "material_cluster")
                if expected is not None and (tuple(expected) if isinstance(key, tuple) else expected) != key:
                    raise ValueModelUnavailable(f"{path.parent.name} contains a checkpoint for a different specialist.")
                model = VALUE_EVALUATORS[architecture]()
                model.load_state_dict(saved["model"])
                cursor = saved["cursor"]
                trained = {"positions": cursor["positions"]} if setup.get("score_only") else {"pairs": cursor["pairs"]}
                self.models[key] = signature, model.requires_grad_(False).eval(), trained
            _, model, trained = self.models[key]
            return model, trained


class PieceCountValues:
    def __init__(self, directory):
        self.pool = ValueCheckpoints(directory, {(low, high): f"pieces-{high:02d}-{low:02d}" for low, high in PIECE_RANGES})

    def info(self):
        return {"policy": "piece-count", **self.pool.info()}

    def route(self, inventory):
        count = int(inventory.sum())
        # Use the same specialist even when a capture would cross an overlapping boundary.
        range_key = next((span for span in PIECE_RANGES if span[0] <= count - 1 and count <= span[1]), None)
        if range_key is None:
            raise ValueError(f"The piece-count models cover boards with 3–32 pieces, got {count}.")
        low, high = range_key
        return range_key, f"{high}–{low} pieces"


class MaterialRules:
    def __init__(self, rules):
        specification = json.loads(rules.read_text())
        features = specification["feature_formulae"]
        self.features = np.asarray([[feature["sum_of"].get(field, 0) for field in MATERIAL_FIELDS]
                                    for feature in features.values()], dtype=np.int32)
        indices = {name: i for i, name in enumerate(features)}
        self.rules = {cluster["cluster"]: tuple((indices[test["feature"]], test["min"], test["max"])
                                               for test in cluster["criteria"])
                      for cluster in specification["clusters"]}
        if len(self.rules) != specification["cluster_count"]:
            raise ValueError("Material rules must have one unique ID per cluster.")
        self.descriptions = {cluster["cluster"]: cluster.get("rule", f"Material cluster {cluster['cluster']}")
                             for cluster in specification["clusters"]}
        self.position_counts = {cluster["cluster"]: cluster.get("positions") for cluster in specification["clusters"]}

    def route(self, inventory):
        features = self.features @ inventory
        matches = [key for key, tests in self.rules.items()
                   if all((low is None or features[i] >= low) and (high is None or features[i] <= high)
                          for i, low, high in tests)]
        if len(matches) != 1:
            raise ValueError("Exactly one cluster rule must match this material inventory.")
        return matches[0], f"Material cluster {matches[0]}"


class MaterialClusterValues(MaterialRules):
    def __init__(self, directory, rules):
        super().__init__(rules)
        self.pool = ValueCheckpoints(directory, {key: cluster_name(key) for key in self.rules})

    def info(self):
        return {"policy": "material-cluster", **self.pool.info()}


def board_specialist(evaluator, board):
    inventory = np.bincount(list(board.squares), minlength=13)[1:]
    if inventory[5] + inventory[11] < 2:
        return None
    if inventory.sum() == 2:
        return "Two kings"
    return evaluator.route(inventory)[1]


@torch.inference_mode()
def rank_specialists(evaluator, positions, moves):
    squares = PIECE_BY_TOKEN[positions[:, :64].numpy()]
    inventories = np.stack([(squares == piece).sum(axis=1) for piece in range(1, 13)], axis=1)
    # The opponent to move has lost after a king capture. For two kings, touching
    # means the mover can capture immediately; otherwise optimal play draws.
    terminal = (inventories[:, 5] + inventories[:, 11]) < 2
    bare_kings = ~terminal & (inventories.sum(axis=1) == 2)
    needed = ~(terminal | bare_kings)
    values = torch.empty(len(positions))
    values[terminal] = 0
    for row in np.flatnonzero(bare_kings):
        kings = np.flatnonzero((squares[row] == 6) | (squares[row] == 12))
        values[row] = 1 if touching(*map(int, kings)) else .5
    details = {"specialist": "Two kings"}
    if needed.any():
        key, label = evaluator.route(inventories[0])
        model, trained = evaluator.pool.get(key)
        values[needed] = model(positions[needed])
        details = {"specialist": label, **trained}
    if terminal[1:].any():
        values[0] = 1
    deltas = (1 - values[1:] - values[0]).tolist()
    # A terminal win ranks ahead of an equally scored nonterminal continuation.
    ranked = sorted(zip(moves, deltas, terminal[1:], strict=True), key=lambda move: (move[2], move[1]), reverse=True)
    return [(move, delta) for move, delta, _ in ranked], details
