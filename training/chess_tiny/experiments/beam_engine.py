"""A small search engine over the value model: a 1000-wide beam, one batch of evaluations per iteration.

Each iteration takes the ``beam`` most promising unexpanded positions, plays every legal move from them
(standard chess rules, queen promotions only, as in the Stockfish games) and scores every child with the
model in one batch. Values are backed up by minimax: the root's side takes the best child, the opponent
the worst for the root.

"Most promising" is the path regret: the sum, over the moves leading to a position, of how much each
loses against the best choice at that point (by the backed-up values). The principal variation has zero
regret, so it is always expanded, and a line survives the cut only while both sides keep playing close to
their best. The search ends when every position in the beam starts with the same root move, so the best
move is revealed; when a forced mate either way is found; after ``iterations`` iterations; or when nothing
is left to expand.

Positions ``max_depth`` plies from the root (if given) are leaves: they still compete for the beam (so the
beam still converges on a move) but are never expanded; the search also ends when the whole beam is at the
cap ("capped"). With ``full_depth`` the end of the principal variation joins every beam until the line
reaches ``max_depth`` (or ends in mate or a draw), and only then may the beam converge: the cap is how deep
the engine always reads its chosen line.

Rules the model does not see are scored exactly:

* Mate. A mate ``d`` plies from the root is worth 2 - 0.001 d to the root's side when it mates and
  -1 + 0.001 d when it is mated: beyond every model value, the nearer the better for the winner and the
  later the better for the loser. A checking move is tested for mate as it is generated.
* Repetition. A position that occurred before, earlier in its line or in the game (since the last capture or
  pawn move), is a draw (0.5), as engines usually count a first repetition: ahead, the engine plays on rather
  than repeat; behind, it heads for the repetition. The game is the root board's move stack.
* Fifty moves: a position with a halfmove counter of 100 is a draw. So is insufficient material or stalemate.
"""

from contextlib import ExitStack
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import chess
import numpy as np
import torch

from ..expert_value import MODELS, checkpoint_choices
from ..king_capture import Board, compile_generator

BEAM = 1000
ITERATIONS = 30
EVAL_ROWS = 16384
BOARD_BYTES = ct.sizeof(Board)
OPEN, MATED, DRAWN = 0, 1, 2
MAX_MOVES = 256  # Legal moves in any position: at most 218.
# Per-node columns of the search tree, the root first.
COLUMNS = {"parent": np.int32, "depth": np.int16, "first": np.int32, "move": np.uint16, "value": np.float32,
           "expanded": bool, "terminal": bool, "child_start": np.int64, "child_count": np.int32,
           "hash": np.uint64, "halfmove": np.int32}
MATE_STEP = 0.001  # Mate values: 2 - MATE_STEP * plies when the root's side mates, -1 + MATE_STEP * plies when mated.


def mate_value(depth, root_mated):
    """The value (for the root's side) of a mate ``depth`` plies from the root."""
    return np.where(root_mated, -1 + MATE_STEP * depth, 2 - MATE_STEP * depth)


def mate_in(value):
    """Moves to mate from a value: positive when the root's side mates, negative when it is mated, else None."""
    if value > 1:
        return int(round((2 - value) / MATE_STEP) + 1) // 2
    if value < 0:
        return -(int(round((value + 1) / MATE_STEP)) // 2)
    return None


class Expander:
    """Standard legal moves of many boards in one C call, with each child's board and model tokens."""

    def __init__(self, library):
        lib = ct.CDLL(str(library))
        self.parse = lib.kc_parse
        self.parse.argtypes, self.parse.restype = [ct.c_char_p, ct.c_size_t, ct.POINTER(Board)], ct.c_int
        self.expand = lib.beam_expand
        self.expand.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 8 + [ct.c_int]
        self.expand.restype = ct.c_int
        self.hash_board = lib.beam_hash
        self.hash_board.argtypes, self.hash_board.restype = [ct.c_void_p], ct.c_uint64

    def hash(self, board):
        """The repetition hash of raw board bytes."""
        board = np.ascontiguousarray(board)
        return np.uint64(self.hash_board(board.ctypes.data))

    def board(self, fen):
        """A FEN as raw board bytes."""
        board, text = Board(), fen.encode()
        if not self.parse(text, len(text), ct.byref(board)):
            raise ValueError(f"Invalid FEN: {fen}")
        return np.frombuffer(bytes(board), dtype=np.uint8).copy()

    def __call__(self, parents):
        """Children of ``parents`` (rows of board bytes) and each parent's count and state.

        Returns a dict: ``boards``, ``tokens``, ``moves``, ``hashes``, ``halfmoves``, ``mates`` per child, and
        ``counts``, ``status`` per parent.
        """
        parents = np.ascontiguousarray(parents)
        rows, capacity = len(parents), len(parents) * MAX_MOVES
        out = {"boards": np.empty((capacity, BOARD_BYTES), dtype=np.uint8),
               "tokens": np.empty((capacity, 65), dtype=np.uint8), "moves": np.empty(capacity, dtype=np.uint16),
               "hashes": np.empty(capacity, dtype=np.uint64), "halfmoves": np.empty(capacity, dtype=np.int32),
               "mates": np.empty(capacity, dtype=np.uint8)}
        counts, status = np.empty(rows, dtype=np.int32), np.empty(rows, dtype=np.uint8)
        total = self.expand(parents.ctypes.data, rows, *(out[key].ctypes.data for key in out),
                            counts.ctypes.data, status.ctypes.data, capacity)
        if total < 0:
            raise RuntimeError("More legal moves than the buffer holds.")
        return {**{key: value[:total] for key, value in out.items()}, "counts": counts, "status": status}


class Tree:
    """Growable per-node columns (capacity doubles), plus every node's board."""

    def __init__(self, root_board, root_hash, root_halfmove):
        self.size, self.capacity = 1, 1 << 16
        self.columns = {key: np.zeros(self.capacity, dtype=dtype) for key, dtype in COLUMNS.items()}
        self.columns["parent"][0] = self.columns["first"][0] = -1
        self.columns["hash"][0], self.columns["halfmove"][0] = root_hash, root_halfmove
        self.boards = np.zeros((self.capacity, BOARD_BYTES), dtype=np.uint8)
        self.boards[0] = root_board

    def __getitem__(self, key):
        return self.columns[key][:self.size]

    def append(self, boards, **values):
        start, end = self.size, self.size + len(boards)
        while end > self.capacity:
            self.capacity *= 2
            for key in self.columns:
                self.columns[key] = np.resize(self.columns[key], self.capacity)
            self.boards = np.resize(self.boards, (self.capacity, BOARD_BYTES))
        for key, column in self.columns.items():
            column[start:end] = values.get(key, 0)
        self.boards[start:end] = boards
        self.size = end
        return start


def child_ranges(starts, counts):
    """Indices covering each [start, start + count) range, laid end to end."""
    offsets = np.cumsum(counts) - counts
    return np.arange(counts.sum()) - np.repeat(offsets, counts) + np.repeat(starts, counts)


class BeamEngine:
    def __init__(self, model, library, device, beam=BEAM, iterations=ITERATIONS, max_depth=None, full_depth=False):
        self.model, self.expander, self.device = model.eval(), Expander(library), torch.device(device)
        self.beam, self.iterations, self.max_depth, self.full_depth = beam, iterations, max_depth, full_depth

    @torch.inference_mode()
    def evaluate(self, tokens):
        """Model value of each child board for its side to move."""
        values = [self.model.values(torch.from_numpy(tokens[start:start + EVAL_ROWS]).to(self.device)).float().cpu()
                  for start in range(0, len(tokens), EVAL_ROWS)]
        return torch.cat(values).numpy() if values else np.zeros(0, dtype=np.float32)

    def history(self, root):
        """Hashes of the game's positions before ``root`` back to the last capture or pawn move, nearest first."""
        board, hashes = root.copy(), []
        for _ in range(min(root.halfmove_clock, len(root.move_stack))):
            board.pop()
            hashes.append(self.expander.hash(self.expander.board(board.fen())))
        return np.array(hashes, dtype=np.uint64)

    @staticmethod
    def repeated(tree, nodes, history):
        """Which ``nodes`` repeat a position earlier in their line or in the game, since the last irreversible move."""
        hashes, reach, depth = tree["hash"][nodes], tree["halfmove"][nodes], tree["depth"][nodes].astype(np.int64)
        parent, found, ancestor = tree["parent"], np.zeros(len(nodes), dtype=bool), nodes.astype(np.int64)
        for distance in range(1, int(reach.max(initial=0)) + 1):
            ancestor = np.where(ancestor > 0, parent[np.maximum(ancestor, 0)], -1)
            if distance % 2:  # The same side to move: an even number of plies back.
                continue
            within = reach >= distance
            in_tree = within & (ancestor >= 0)
            found[in_tree] |= tree["hash"][ancestor[in_tree]] == hashes[in_tree]
            back = distance - depth  # Plies before the root.
            in_game = within & (ancestor < 0) & (back >= 1) & (back <= len(history))
            if in_game.any():
                found[in_game] |= history[back[in_game] - 1] == hashes[in_game]
        return found

    def search(self, root):
        """Search ``root`` (a python-chess board with its game in the move stack); returns the best move, its line,
        and the search's statistics."""
        started = time.perf_counter()
        root_board = self.expander.board(root.fen())
        tree = Tree(root_board, self.expander.hash(root_board), root.halfmove_clock)
        history = self.history(root)
        # Every value is the root side's win probability, so the root's side (to move at even depths) maximizes
        # it and the opponent (odd depths) minimizes it: each side plays for its own best chances.
        frontier, reason, evaluated = np.array([0]), "iterations", 0
        for iteration in range(1, self.iterations + 1):
            grown = self.expander(tree.boards[frontier])
            counts, status = grown["counts"], grown["status"]
            if iteration == 1 and status[0] != OPEN:
                return None  # Mate or a draw at the root: nothing to search.
            depth = tree["depth"][frontier]
            ended = status != OPEN
            if ended.any():  # Stalemate or insufficient material: a draw. (Mates are caught as moves are made.)
                nodes = frontier[ended]
                tree["value"][nodes] = np.where(status[ended] == MATED, mate_value(depth[ended], depth[ended] % 2 == 0),
                                                0.5)
                tree["terminal"][nodes] = True
            tree["expanded"][frontier] = True
            parents = np.repeat(frontier, counts)
            child_depth = np.repeat(depth + 1, counts)
            value = self.evaluate(grown["tokens"])  # For each child's side to move.
            evaluated += len(value)
            start = tree.size
            first = tree["first"][parents] if iteration > 1 else start + np.arange(len(parents))
            value = np.where(child_depth % 2 == 0, value, 1 - value)
            mated = grown["mates"].astype(bool)  # The side to move in the child is mated: the root's side if even.
            value = np.where(mated, mate_value(child_depth, child_depth % 2 == 0), value)
            tree.append(grown["boards"], parent=parents, depth=child_depth, first=first, move=grown["moves"],
                        value=value, terminal=mated, hash=grown["hashes"], halfmove=grown["halfmoves"])
            tree["child_start"][frontier] = start + np.cumsum(counts) - counts
            tree["child_count"][frontier] = counts
            new = np.arange(start, tree.size)
            drawn = ~mated & ((grown["halfmoves"] >= 100) | self.repeated(tree, new, history))
            tree["value"][new[drawn]] = 0.5
            tree["terminal"][new[drawn]] = True
            backed, regret = self.back_up(tree)
            if backed[0] > 1 or backed[0] < 0:  # A forced mate, for or against the root's side.
                reason = "won" if backed[0] > 1 else "lost"
                break
            candidates = np.flatnonzero(~tree["expanded"] & ~tree["terminal"])
            if not len(candidates):
                reason = "exhausted"
                break
            if len(candidates) > self.beam:
                candidates = candidates[np.argpartition(regret[candidates], self.beam - 1)[:self.beam]]
            read = True
            if self.full_depth and self.max_depth:  # The main line must reach the cap: always extend its end.
                leaf = self.principal_leaf(tree, backed)
                read = bool(tree["terminal"][leaf] or tree["depth"][leaf] >= self.max_depth)
                if not read and leaf not in candidates:
                    candidates = np.append(candidates, leaf)
            frontier = candidates
            if read and len(np.unique(tree["first"][frontier])) == 1:
                reason = "converged"
                break
            if self.max_depth:  # Positions at the cap hold their place in the beam but are not expanded.
                frontier = frontier[tree["depth"][frontier] < self.max_depth]
                if not len(frontier):
                    frontier, reason = candidates, "capped"
                    break
        return self.result(root, tree, backed, frontier, reason=reason, iterations=iteration,
                           evaluated=evaluated, seconds=round(time.perf_counter() - started, 2))

    @staticmethod
    def principal_leaf(tree, backed):
        """The last position of the principal variation (as ``result`` follows it)."""
        node, start, count, depth = 0, tree["child_start"], tree["child_count"], tree["depth"]
        while count[node]:
            options = np.arange(start[node], start[node] + count[node])
            node = int(options[np.argmax(backed[options]) if depth[node] % 2 == 0 else np.argmin(backed[options])])
        return node

    @staticmethod
    def back_up(tree):
        """Minimax values (the root side's win probability) and the path regret of every node.

        A node's children are stored side by side, so each layer of expanded nodes reduces its children's
        ranges in one call, deepest layer first.
        """
        backed = np.append(tree["value"].astype(np.float64), 0.0)  # A sentinel lets a range end at the last node.
        inner = np.flatnonzero(tree["child_count"] > 0)
        depth = tree["depth"][inner]
        order = np.argsort(depth, kind="stable")
        inner, depth = inner[order], depth[order]
        bounds = np.searchsorted(depth, np.arange(depth.max() + 2)) if len(inner) else [0]
        layers = [inner[bounds[d]:bounds[d + 1]] for d in range(len(bounds) - 1)]
        for d in range(len(layers) - 1, -1, -1):
            nodes = layers[d]
            if not len(nodes):
                continue
            starts = tree["child_start"][nodes]
            edges = np.ravel(np.column_stack([starts, starts + tree["child_count"][nodes]]))
            reduce = np.maximum if d % 2 == 0 else np.minimum  # Even depth: the root's side to move.
            backed[nodes] = reduce.reduceat(backed, edges)[::2]
        backed = backed[:-1]
        regret = np.zeros(len(backed))
        for d, nodes in enumerate(layers):
            if not len(nodes):
                continue
            kids = child_ranges(tree["child_start"][nodes], tree["child_count"][nodes])
            parents = np.repeat(nodes, tree["child_count"][nodes])
            loss = backed[parents] - backed[kids] if d % 2 == 0 else backed[kids] - backed[parents]
            regret[kids] = regret[parents] + loss
        return backed, regret

    @staticmethod
    def replay(root, node, tree):
        """The python-chess board at ``node``: the root with the moves that lead there."""
        path = []
        while node > 0:
            path.append(int(tree["move"][node]))
            node = int(tree["parent"][node])
        board = root.copy()
        for code in reversed(path):
            source, target = divmod(code, 64)
            promotion = (chess.QUEEN if board.piece_type_at(source) == chess.PAWN and chess.square_rank(target) in (0, 7)
                         else None)
            board.push(chess.Move(source, target, promotion=promotion))
        return board

    def result(self, root, tree, backed, frontier, **stats):
        depth, start, count = tree["depth"], tree["child_start"], tree["child_count"]
        children = lambda node: np.arange(start[node], start[node] + count[node])
        last = lambda node: self.replay(root, int(node), tree).peek()
        root_moves = sorted(children(0).tolist(), key=lambda node: -backed[node])
        board, line, node = root.copy(), [], 0
        while count[node]:
            options = children(node)
            node = int(options[np.argmax(backed[options]) if depth[node] % 2 == 0 else np.argmin(backed[options])])
            chosen = last(node)
            line.append(board.san(chosen))
            board.push(chosen)
        beam_moves = {}
        firsts = tree["first"][frontier]
        for node, times in zip(*np.unique(firsts[firsts > 0], return_counts=True), strict=True):  # Not the root.
            beam_moves[root.san(last(node))] = int(times)
        best = last(root_moves[0])
        chance = lambda value: float(np.clip(value, 0.0, 1.0))
        return {"move": best.uci(), "san": root.san(best), "win_probability": chance(backed[root_moves[0]]),
                "mate_in": mate_in(backed[root_moves[0]]),
                "line": line, **stats, "nodes": tree.size, "depth": int(depth.max()),
                "beam_first_moves": dict(sorted(beam_moves.items(), key=lambda item: -item[1])),
                "root_moves": [{"uci": last(node).uci(), "san": root.san(last(node)),
                                "win_probability": chance(backed[node]), "mate_in": mate_in(backed[node])}
                               for node in root_moves]}


def load_model(source, device, choice="best"):
    """A residual-bins or gated expert model from a checkpoint file, or a run folder's chosen checkpoint."""
    path = Path(source)
    if path.is_dir():
        choices = checkpoint_choices(path)
        if choice not in choices:
            raise ValueError(f"Choose one of {', '.join(choices)}.")
        path = choices[choice][1]
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    model = MODELS[saved["setup"].get("model_architecture", saved["setup"]["architecture"])]()
    model.load_state_dict(saved["model"])
    return model.requires_grad_(False).eval().to(device), path


def run(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    model, path = load_model(args.checkpoint, device, args.choice)
    with ExitStack() as stack:
        library = Path(stack.enter_context(TemporaryDirectory())) / "beam_moves.so"
        compile_generator(library, Path(__file__).with_name("beam_moves.c"))
        engine = BeamEngine(model, library, device, args.beam, args.iterations, args.max_depth)
        board = chess.Board(args.fen)
        for ply in range(args.plies):
            result = engine.search(board)
            if result is None:
                print(json.dumps({"ply": ply + 1, "result": board.result(claim_draw=True)}))
                break
            top = result.pop("root_moves")[:args.top]
            print(json.dumps({"ply": ply + 1, "fen": board.fen(), "checkpoint": str(path), **result, "top": top}))
            board.push_uci(result["move"])
