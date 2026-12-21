"""Games against Stockfish for the side-net run: play, label every decision with Stockfish, train on it.

How a move is chosen (no search):

  1. side net   one pass over the board scores every playable move (promotions to a queen only) and
                orders them by Q.
  2. value net  the expert network scores the children of the side net's best ``value_top``: 1 - V(child).
  3. move       the best of those by the expert network.

``side_top`` (moves trained) and ``value_top`` (moves chosen from) are either fixed or drawn per game,
each uniformly from a range such as 1-16, and kept for the whole game, so neither net tunes to one size.

Every decision is then labelled by Stockfish: one ``movetime`` (10 ms) search with MultiPV over exactly the
side net's best max(side_top, value_top) moves (``searchmoves``), so each gets its own score, not only the
best one. The side net trains on its best ``side_top`` of them, the value net on its ``value_top``.
Centipawns become mover win probabilities by sigmoid(WIN_SCALE * cp), as for the dataset.

Each labelled decision gives training rows for both nets:

  side net   the position with its side_top moves and their Stockfish p_win, trained like a dataset position
             (BCE + pair_weight x each move's difference to the best)
  value net  pairs (Stockfish's best of the moves the value net scored, each other one), trained like
             the pretraining's child pairs

The rows go into a rolling buffer (newest replace oldest). The trainer draws from it at a paced rate,
``replay`` draws per labelled decision on average, so a decision is trained about that many times and
the buffer is not memorized; and at most ``share`` of each half batch comes from games.

Strength is an Elo rating updated after every game against that game's Stockfish opponent at its fixed
rating (depth:share:elo, as in the reinforcement stage). Games are played on the CPU by a copy of the
model that takes the trained weights every few seconds; labels and opponent moves run on their own
Stockfish processes.
"""

from concurrent.futures import FIRST_COMPLETED, wait
import json
import threading
import time
from collections import deque

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .stockfish_rl import (ANCHOR_ELO, ELO_K, STOCKFISH, WIN_SCALE, EngineDied, Game, StockfishPool,
                           elo_update, opponent_move, parse_opponents, playable_moves, win_probability)

OPPONENTS = ("1:0.3:1675", "2:0.6:1725", "3:0.1:1708")
SIDE_TOP = 10
VALUE_TOP = 5
MOVETIME_MS = 10
LABEL_FLUSH = 4096
RECENT_GAMES = 500  # The Elo is the performance rating over these last finished games.
ELO_HISTORY_EVERY = 100  # One point of play/elo-history.jsonl per this many games.
RECENT_MOVES = 4000


def parse_top(text):
    """A top size, fixed ("10", 10) or drawn per game from a range ("1-16", [1, 16]): [low, high]."""
    if isinstance(text, (list, tuple)):
        low, high = (int(value) for value in text)
    elif isinstance(text, str) and "-" in text:
        low, high = (int(value) for value in text.split("-", 1))
    else:
        low = high = int(text)
    if not 1 <= low <= high:
        raise ValueError(f"Bad top size {text!r}: want N or LOW-HIGH with 1 <= LOW <= HIGH.")
    return [low, high]


def top_text(top):
    low, high = parse_top(top)
    return str(low) if low == high else f"{low}-{high}"


def performance_rating(scores, opponents, low=0.0, high=4000.0):
    """The rating whose expected total score against these opponents equals the scored total
    (bisection; pinned to ``low`` / ``high`` when every game was lost / won)."""
    scores, opponents = np.asarray(scores, dtype=np.float64), np.asarray(opponents, dtype=np.float64)
    if not len(scores):
        return None
    total = scores.sum()
    for _ in range(50):
        middle = (low + high) / 2
        if (1 / (1 + 10 ** ((opponents - middle) / 400))).sum() < total:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def read_games(path, last=None):
    """(score, opponent Elo, plies) of finished games in games.jsonl; only the ``last`` ones if given
    (read from the end of the file)."""
    if not path.exists():
        return []
    handle = path.open("rb")
    if last is None:
        lines = handle  # Streamed: the file grows by ~1 kB per game.
    else:
        size = handle.seek(0, 2)
        span = 4096 * last
        handle.seek(max(0, size - span))
        lines = handle.read().splitlines()[1 if size > span else 0:][-last:]
    with handle:
        return [game for line in lines if (game := parse_game(line)) is not None]


def parse_game(line):
    try:
        record = json.loads(line)
    except json.JSONDecodeError:  # A line cut by a crash.
        return None
    if record.get("opponent_elo") is None:
        return None
    return {"score": record["score"], "opponent": record["opponent_elo"],
            "plies": len(record["moves"]) - record.get("opening_plies", 0)}


def backfill_elo_history(folder, window=RECENT_GAMES, every=ELO_HISTORY_EVERY):
    """Write play/elo-history.jsonl from games.jsonl: the rating over the last ``window`` games every
    ``every`` games."""
    games = read_games(folder / "games.jsonl")
    scores = np.array([game["score"] for game in games])
    opponents = np.array([game["opponent"] for game in games])
    with (folder / "elo-history.jsonl").open("w") as handle:
        for end in range(every, len(games) + 1, every):
            start = max(0, end - window)
            elo = performance_rating(scores[start:end], opponents[start:end])
            handle.write(json.dumps({"games": end, "elo": elo, "window": end - start}) + "\n")


class SideValuePlayer:
    """Side net's best moves, then the expert network over the best ``value_top`` of them."""

    def __init__(self, model, encoder, side_top=SIDE_TOP, value_top=VALUE_TOP):
        self.model, self.encoder, self.side_top, self.value_top = model, encoder, side_top, value_top

    @torch.no_grad()
    def choose(self, boards, tops=None):
        """Per board: {"fen", "moves" (labelled: the side net's best max(side_top, value_top), best first),
        "side_q", "side_top", "value_top", "value_moves", "value_q", "chosen"}. ``tops`` gives each board's
        (side_top, value_top); by default the player's own."""
        tops = tops or [(self.side_top, self.value_top)] * len(boards)
        moves = [[move.uci() for move in playable_moves(board)] for board in boards]
        table = pa.table({"fen": [board.fen() for board in boards], "moves": moves,
                          "p_win": [[0.0] * len(row) for row in moves]})
        bundle = self.encoder(table)[0]
        if len(bundle["children"]) != sum(map(len, moves)):
            raise RuntimeError("The move encoder dropped a playable move.")
        parents = torch.from_numpy(bundle["parents"])
        children = torch.from_numpy(bundle["children"])
        groups = torch.from_numpy(bundle["groups"].astype(np.int64))
        q = self.model.move_values(parents, children, groups).float().numpy()
        picks, start, shortlist = [], 0, []
        for row, (side_top, value_top) in zip(moves, tops, strict=True):
            order = np.argsort(-q[start:start + len(row)], kind="stable")[:max(side_top, value_top)]
            picks.append((start, order))
            shortlist.extend(start + order[:value_top])
            start += len(row)
        value = 1 - self.model.values(children[shortlist]).float().numpy()  # Mover's win probability.
        chosen, at = [], 0
        for board, row, (start, order), (side_top, value_top) in zip(boards, moves, picks, tops, strict=True):
            count = min(value_top, len(order))
            scores = value[at:at + count]
            at += count
            chosen.append({"fen": board.fen(), "moves": [row[i] for i in order],
                           "side_q": [float(q[start + i]) for i in order], "side_top": int(side_top),
                           "value_top": int(value_top),
                           "value_moves": [row[i] for i in order[:count]], "value_q": [float(v) for v in scores],
                           "chosen": row[order[int(np.argmax(scores))]]})
        return chosen


def label_choice(engine, choice, movetime=MOVETIME_MS, scale=WIN_SCALE):
    """Stockfish's mover win probability of each of the side net's moves: {uci: p_win}."""
    scores = engine.scores(choice["fen"], choice["moves"], movetime=movetime)
    return {move: win_probability(*scores[move], scale) for move in choice["moves"] if move in scores}


def decision_stats(choice, labels):
    """Regrets (win-probability points) of one labelled decision, against Stockfish's best labelled move."""
    moves = [move for move in choice["moves"] if move in labels]
    if not moves or choice["chosen"] not in labels:
        return None
    best = max(labels[move] for move in moves)
    best_move = max(moves, key=labels.get)
    value_moves = [move for move in choice["value_moves"] if move in labels]
    return {"play_regret": best - labels[choice["chosen"]],
            "play_side_regret": best - labels[moves[0]],
            "play_value_regret": max(labels[move] for move in value_moves) - labels[choice["chosen"]],
            "play_best_chosen": float(labels[choice["chosen"]] >= best - 1e-9),
            "play_best_in_value_moves": float(best_move in value_moves)}


def training_rows(encoder, items):
    """Encoded rows of labelled decisions [(choice, labels)]: side rows (parents, children, values, groups
    over the labelled side moves) and value pairs (Stockfish's best of the value net's moves, each other),
    both per decision so the buffer can drop and draw them one by one."""
    side_table = {"fen": [], "moves": [], "p_win": []}
    pair_table = {"fen": [], "moves": [], "p_win": []}
    for choice, labels in items:
        side_moves = choice["moves"][:choice.get("side_top", len(choice["moves"]))]
        moves = [move for move in side_moves if move in labels]
        side_table["fen"].append(choice["fen"])
        side_table["moves"].append(moves)
        side_table["p_win"].append([labels[move] for move in moves])
        scored = [move for move in choice["value_moves"] if move in labels]
        best = max(scored, key=labels.get) if len(scored) >= 2 else None
        pairs = [] if best is None else [move for other in scored if other != best for move in (best, other)]
        pair_table["fen"].append(choice["fen"])
        pair_table["moves"].append(pairs)
        pair_table["p_win"].append([labels[move] for move in pairs])
    side = encoder(pa.table(side_table))[0]
    pairs = encoder(pa.table(pair_table))[0]
    rows = []
    for index in range(len(items)):
        lo, hi = np.searchsorted(side["groups"], [index, index + 1])
        plo, phi = np.searchsorted(pairs["groups"], [index, index + 1])
        if hi - lo < 2 and phi - plo < 2:
            continue
        rows.append({"parent": side["parents"][index], "children": side["children"][lo:hi],
                     "values": side["values"][lo:hi], "pair_boards": pairs["children"][plo:phi],
                     "pair_values": pairs["values"][plo:phi]})
    return rows


def join_side_rows(first, extra):
    """Dataset side rows plus game decisions, groups renumbered after the dataset's."""
    if not extra:
        return first
    count = len(first["parents"])
    groups = np.concatenate([np.full(len(row["children"]), count + i, dtype=first["groups"].dtype)
                             for i, row in enumerate(extra)])
    return {"parents": np.concatenate([first["parents"], np.stack([row["parent"] for row in extra])]),
            "children": np.concatenate([first["children"], *[row["children"] for row in extra]]),
            "values": np.concatenate([first["values"], *[row["values"] for row in extra]]),
            "groups": np.concatenate([first["groups"], groups])}


def game_pairs(extra):
    """The value pairs of drawn decisions: boards (2n, 65) best first, their mover p_win, and each pair's
    decision (0, 1, ... in order)."""
    rows = [row for row in extra if len(row["pair_boards"])]
    if not rows:
        return np.empty((0, 65), dtype=np.uint8), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    decisions = np.concatenate([np.full(len(row["pair_boards"]) // 2, i, dtype=np.int64) for i, row in enumerate(rows)])
    return (np.concatenate([row["pair_boards"] for row in rows]), np.concatenate([row["pair_values"] for row in rows]),
            decisions)


class SidePlay:
    """Games against Stockfish in a background thread, feeding a paced rolling buffer of training rows."""

    def __init__(self, model_factory, encoder, folder, *, games=16, label_workers=4, opponent_workers=2,
                 movetime=MOVETIME_MS, side_top=SIDE_TOP, value_top=VALUE_TOP, opponents=OPPONENTS, elo_k=ELO_K,
                 replay=8.0, capacity=50_000, opening_plies=8, max_plies=400, seed=0, state=None,
                 stockfish=STOCKFISH, threads=2):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(exist_ok=True)
        self.model = model_factory()
        self.model.eval()
        self.side_top, self.value_top = parse_top(side_top), parse_top(value_top)  # Drawn per game.
        self.player = SideValuePlayer(self.model, encoder)
        self.encoder, self.movetime, self.games_wanted = encoder, movetime, games
        self.opponents, self.elo_k, self.replay = parse_opponents(opponents), elo_k, replay
        self.opening_plies, self.max_plies, self.threads = opening_plies, max_plies, threads
        self.rng = np.random.default_rng(seed)
        self.state = {"elo": float(ANCHOR_ELO), "games": 0, "started": 0, "labelled": 0, "label_part": 0,
                      "trained": 0, **(state or {})}
        if (folder / "games.jsonl").exists():  # Every finished game is in the file, even past the checkpoint.
            with (folder / "games.jsonl").open("rb") as handle:
                self.state["games"] = sum(chunk.count(b"\n") for chunk in iter(lambda: handle.read(1 << 22), b""))
        self.state["started"] = self.state["games"]  # Games cut short by a restart are not counted.
        self.buffer = deque(maxlen=capacity)
        self.credit = 0.0
        self.recent_games, self.recent_moves = deque(maxlen=RECENT_GAMES), deque(maxlen=RECENT_MOVES)
        if not (folder / "elo-history.jsonl").exists():
            backfill_elo_history(folder)
        self.recent_games.extend(read_games(folder / "games.jsonl", RECENT_GAMES))  # The window outlives restarts.
        self.pending_labels = []
        self.lock, self.weights = threading.Lock(), threading.Lock()
        self.halt, self.error = threading.Event(), []
        self.label_pool = StockfishPool(stockfish, label_workers)
        self.opponent_pool = StockfishPool(stockfish, opponent_workers)
        self.thread = threading.Thread(target=self._run, name="side-play", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def sync(self, model):
        """Take the trained weights (called by the trainer)."""
        weights = {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}
        with self.weights:
            self.model.load_state_dict(weights)

    def take(self, limit):
        """Up to ``limit`` decisions drawn at random from the buffer, as the pacing allows."""
        with self.lock:
            count = min(int(self.credit), limit, len(self.buffer)) if self.buffer else 0
            if count <= 0:
                return []
            self.credit -= count
            self.state["trained"] += count
            picks = self.rng.integers(len(self.buffer), size=count)
            return [self.buffer[i] for i in picks]

    def stats(self):
        with self.lock:
            moves, games = list(self.recent_moves), list(self.recent_games)
            info = {"play_elo": self.window_elo(games), "play_elo_running": self.state["elo"],
                    "play_games": self.state["games"],
                    "play_labelled": self.state["labelled"], "play_trained": self.state["trained"],
                    "play_buffer": len(self.buffer), "play_recent_games": len(games),
                    "play_recent_moves": len(moves)}
        if games:
            scores = np.array([game["score"] for game in games])
            info.update(play_score=float(scores.mean()), play_win_rate=float((scores == 1).mean()),
                        play_draw_rate=float((scores == 0.5).mean()), play_loss_rate=float((scores == 0).mean()),
                        play_plies=float(np.mean([game["plies"] for game in games])))
        for key in ("play_regret", "play_side_regret", "play_value_regret", "play_best_chosen",
                    "play_best_in_value_moves"):
            if moves:
                info[key] = float(np.mean([move[key] for move in moves]))
        if self.error:
            info["play_error"] = str(self.error[0])
        return info

    @staticmethod
    def window_elo(games):
        return performance_rating([game["score"] for game in games], [game["opponent"] for game in games])

    def close(self):
        self.halt.set()
        if self.thread.is_alive():
            self.thread.join(timeout=60)
        self.label_pool.close()
        self.opponent_pool.close()
        self._flush()

    def _flush(self):
        with self.lock:
            rows, self.pending_labels = self.pending_labels, []
            part = self.state["label_part"]
            if rows:
                self.state["label_part"] += 1
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), self.folder / "labels" / f"part-{part:05d}.parquet")

    def _new_game(self):
        with self.lock:
            number = self.state["started"]
            self.state["started"] += 1
        game = Game(number, self.rng, self.opening_plies, 0)
        shares = [opponent["share"] for opponent in self.opponents]
        game.opponent = self.opponents[int(self.rng.choice(len(self.opponents), p=shares))]
        game.tops = tuple(int(self.rng.integers(low, high + 1)) for low, high in (self.side_top, self.value_top))
        return game

    def _accept(self, choice, game, labels):
        stats = decision_stats(choice, labels)
        rows = training_rows(self.encoder, [(choice, labels)]) if stats else []
        with self.lock:
            if stats:
                self.recent_moves.append(stats)
            for row in rows:
                self.buffer.append(row)
                self.credit += self.replay
            self.state["labelled"] += 1
            self.pending_labels.append({**choice, "p_win": [labels.get(move) for move in choice["moves"]],
                                        "game": game})
            flush = len(self.pending_labels) >= LABEL_FLUSH
        if flush:
            self._flush()

    def _finish(self, game, score, termination):
        record = {**game.record(score, termination), "side_top": game.tops[0], "value_top": game.tops[1]}
        with self.lock:
            self.state["games"] += 1
            self.state["elo"] = elo_update(self.state["elo"], score, self.elo_k, game.opponent["elo"])
            self.recent_games.append({"score": score, "opponent": game.opponent["elo"],
                                      "plies": len(game.board.move_stack) - game.opening})
            record["elo"] = self.state["elo"]
            record["window_elo"] = self.window_elo(self.recent_games)
            point = {"games": self.state["games"], "elo": record["window_elo"], "window": len(self.recent_games)} \
                if self.state["games"] % ELO_HISTORY_EVERY == 0 else None
        with (self.folder / "games.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if point is not None:
            with (self.folder / "elo-history.jsonl").open("a") as handle:
                handle.write(json.dumps(point) + "\n")

    def _run(self):
        torch.set_num_threads(self.threads)
        games = [self._new_game() for _ in range(self.games_wanted)]
        labelling = {}
        try:
            while not self.halt.is_set():
                for game in list(games):
                    outcome = game.result(self.max_plies)
                    if outcome is not None:
                        games.remove(game)
                        self._finish(game, *outcome)
                        games.append(self._new_game())
                if len(labelling) < 3 * self.label_pool.workers:
                    ours = [game for game in games if game.board.turn == game.model_color]
                    if ours:
                        with self.weights:
                            choices = self.player.choose([game.board for game in ours], [game.tops for game in ours])
                        for game, choice in zip(ours, choices, strict=True):
                            future = self.label_pool.submit(label_choice, choice, self.movetime)
                            labelling[future] = (choice, game.number)
                            game.board.push_uci(choice["chosen"])
                    theirs = [game for game in games if game.board.turn != game.model_color
                              and game.result(self.max_plies) is None]
                    replies = {self.opponent_pool.submit(opponent_move, [m.uci() for m in game.board.move_stack],
                                                         game.opponent["depth"]): game for game in theirs}
                    for future, game in replies.items():
                        try:
                            game.board.push_uci(future.result())
                        except (EngineDied, ValueError) as error:
                            print(f"Opponent failed in game {game.number}: {error}", flush=True)
                            games.remove(game)
                            games.append(self._new_game())
                full = len(labelling) >= 3 * self.label_pool.workers
                done, _ = wait(labelling, timeout=0.5 if full else 0, return_when=FIRST_COMPLETED)
                for future in done:
                    choice, number = labelling.pop(future)
                    try:
                        self._accept(choice, number, future.result())
                    except Exception as error:  # One bad label must not stop the games.
                        print(f"Label of {choice['fen']} failed: {error}", flush=True)
        except Exception as error:
            self.error.append(error)
            raise
