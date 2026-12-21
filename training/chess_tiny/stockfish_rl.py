"""Reinforcement stage: the gated expert system plays weak Stockfish and trains on its biggest mistakes.

Everything runs in one process:

* Play never stops: ``games`` (8) games run in parallel. The model plays one
  side (random per game) the way the single-move engine does: the legal move
  with the highest 1 - V(child), no search. Stockfish plays the other at a
  depth drawn per game from ``opponents`` (depth 1, 2, 3 in 30/60/10% of games). Each game starts after a few uniformly random plies so that
  games differ.
* Every model move is labelled by a deeper Stockfish: all legal moves
  (promotions to a queen only) at ``label_depth`` through MultiPV, centipawns
  turned into mover win probabilities by sigmoid(WIN_SCALE * cp), the scale
  fitted to the dataset's p_win. Regret = p(best) - p(chosen); moves with
  regret >= ``min_regret`` are mistakes.
* Labelled positions go into a fixed-size training buffer of ``mistake_slots``
  (2,000) mistakes and ``position_slots`` other pairs; each new one replaces
  the oldest of its kind. A mistake is the pair (best move, move the model
  chose), any other position the pair (best move, a random other move), both
  with the base loss, so good decisions are kept while mistakes are corrected.
  With ``alternatives`` each position also pairs the best move with that many
  rejected moves Stockfish scored anyway.
* Training never stops either: shuffled epochs over the buffer, one after the
  other, while its contents roll. It is paced to the data: ``replay_ratio``
  game pairs are trained per new position, so a position is trained about that
  many times while it stays in the buffer. Unpaced, the GPU would run hundreds
  of epochs per buffer turnover and memorize the buffer.
* Bad moves are oversampled: a blunder (regret >= 20 pp) counts
  ``blunder_oversample`` times and any other mistake ``mistake_oversample``
  times, both in an epoch and in the pacing, so it is trained that many times
  as often as a good decision.
* Each batch is half game pairs and half dataset pairs, continuing the base
  run's data stream on rows it has not seen, so the rest of the value function
  holds. With ``inject`` the dataset training instead runs at full speed and
  the game pairs the pacing allows (at most ``game_fraction`` of a batch) are
  injected into it. Injecting, training runs in its own thread at full speed
  and the games are played on the CPU by a copy of the model refreshed every
  ``PLAY_SYNC_SECONDS``; with ``positions`` the run completes once that many
  dataset positions (the base run's count, game pairs excluded) are trained.
* With ``unique_positions`` each position is labelled once at most: a position
  (pieces, side, castling, en passant) already seen in the last ``SEEN_WINDOW``
  labelled positions, trained or held out, is played through but neither
  labelled nor trained again, so opening lines and repetitions do not pile up.
* Every ``holdout_every``-th game is held out: its moves are labelled and
  counted, never trained on, and its first positions form a fixed test set.
* Strength is an Elo rating updated after every game, R += K * (score -
  expected), against that game's opponent at its fixed rating: depth 2 is an
  assumed 1725 CCRL blitz, depths 1 and 3 fitted to it from a 3,000-game round robin of depths 1-3.
  ``highest_new_elo_<elo>.pt`` holds the weights at the highest rating so far, once ``best_games`` games
  have let it settle; every record holder is kept, each under its own rounded rating. Records set under the
  first, 400-game ratings (1717 / 1759) keep their ``highest_elo_<elo>.pt`` names and are not compared with
  these: when a resumed run gets new opponent ratings, its current rating is replayed from its games under
  them and the record list starts again.
"""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
import time

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .expert_value import MODELS, RECORD_PREFIX, elo_checkpoints, pair_loss
from .king_capture import compile_generator
from .monitor import Monitor, write_json
from .selfplay import stopping_signals
from .train import atomic_checkpoint, trim_history
from .train_expert_value import HOLDOUT_SHARDS, ChildEncoder, ShardStream, evaluate, holdout_set, release_memory


STAGE = "expert-stockfish-rl"
STOCKFISH = Path(__file__).resolve().parents[1] / ".tools/stockfish-14.1/usr/games/stockfish"
# Stockfish 14.1 centipawns -> dataset p_win; least squares on held-out rows at depth 8 (k = 0.0023-0.0024).
WIN_SCALE = 0.0024
CHECKPOINT_SECONDS = 300
REPORT_SECONDS = 10
EVENT_SECONDS = 60
LABEL_FLUSH = 4096
RECENT_GAMES = 200
RECENT_MOVES = 4000
BLUNDER = 0.2
SEEN_WINDOW = 500_000  # Recent labelled positions remembered to skip repeats.
ANCHOR_ELO = 1725  # Assumed CCRL blitz rating of Stockfish 14.1 at depth 2.
# depth:share:elo. Ratings from a round robin of depths 1, 2, 3 (1,000 games per pairing, 2026-11-28),
# depth 2 fixed at 1725: depth 1 1675 (95% 1661-1689), depth 3 1708 (1697-1721). Depth 3 is no stronger.
OPPONENTS = ("1:0.3:1675", "2:0.6:1725", "3:0.1:1708")
ELO_K = 16
PLAY_SYNC_SECONDS = 5  # Injecting: how often the playing copy takes the trained weights.
BEST_SAVE_SECONDS = 30  # best.pt is 140 MB: a new high is saved at most this often.


def win_probability(kind, value, scale=WIN_SCALE):
    """Mover win probability of a UCI score ("cp" or "mate", from the side to move)."""
    if kind == "mate":
        return 1.0 if value > 0 else 0.0
    return 1 / (1 + math.exp(-scale * value))


def elo_update(rating, score, k=ELO_K, anchor=ANCHOR_ELO):
    """The rating after one game scoring ``score`` (1, 0.5, 0) against a fixed ``anchor``-rated opponent."""
    return rating + k * (score - 1 / (1 + 10 ** ((anchor - rating) / 400)))


def parse_opponents(specs):
    """``depth:share:elo`` strings -> [{"depth", "share", "elo"}], shares normalized to sum to 1."""
    opponents = []
    for spec in specs:
        depth, share, elo = spec.split(":")
        opponents.append({"depth": int(depth), "share": float(share), "elo": float(elo)})
    total = sum(opponent["share"] for opponent in opponents)
    if not opponents or total <= 0 or min(o["share"] for o in opponents) < 0 or min(o["depth"] for o in opponents) < 1:
        raise ValueError("Give opponents as depth:share:elo with positive depths and shares.")
    return [{**opponent, "share": opponent["share"] / total} for opponent in opponents]


def playable_moves(board):
    """Legal moves with promotions to a queen only, the model's move set."""
    return [move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)]


class EngineDied(RuntimeError):
    pass


class UCIEngine:
    """A bare UCI client. python-chess parses and validates every MultiPV info line in Python,
    which held the GIL long enough to starve the game loop; this one only splits lines."""

    def __init__(self, path, hash_mb):
        self.process = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.multipv = 1
        self.send("uci")
        self.until("uciok")
        self.send(f"setoption name Threads value 1\nsetoption name Hash value {hash_mb}\nisready")
        self.until("readyok")

    def send(self, text):
        try:
            self.process.stdin.write(text + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise EngineDied(str(error)) from error

    def lines(self):
        while line := self.process.stdout.readline():
            yield line
        raise EngineDied("Stockfish exited.")

    def until(self, token):
        for line in self.lines():
            if line.startswith(token):
                return line

    def bestmove(self, position, depth):
        self.send(f"position {position}\ngo depth {depth}")
        return self.until("bestmove").split()[1]

    def scores(self, fen, moves, depth=None, movetime=None):
        """Deepest exact score of each root move, as (kind, value) from the side to move: MultiPV over exactly
        ``moves``, so every listed move gets its own score, searched to ``depth`` or for ``movetime`` ms."""
        if len(moves) != self.multipv:
            self.multipv = len(moves)
            self.send(f"setoption name MultiPV value {self.multipv}")
        limit = f"movetime {int(movetime)}" if movetime is not None else f"depth {depth}"
        self.send(f"position fen {fen}\ngo {limit} searchmoves {' '.join(moves)}")
        found = {}
        for line in self.lines():
            if line.startswith("bestmove"):
                return found
            if not line.startswith("info") or " pv " not in line or " score " not in line:
                continue
            tokens = line.split()
            at = tokens.index("score")
            if tokens[at + 3] in ("lowerbound", "upperbound"):
                continue
            found[tokens[tokens.index("pv") + 1]] = tokens[at + 1], int(tokens[at + 2])

    def quit(self):
        try:
            self.send("quit")
            self.process.wait(timeout=5)
        except Exception:
            self.process.kill()


class StockfishPool:
    """Stockfish processes shared by a thread pool; a crashed engine is replaced."""

    def __init__(self, path, workers, hash_mb=16):
        self.path, self.hash_mb = path, hash_mb
        self.idle = queue.SimpleQueue()
        for _ in range(workers):
            self.idle.put(UCIEngine(path, hash_mb))
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers)

    def run(self, task, *args):
        engine = self.idle.get()
        try:
            return task(engine, *args)
        except EngineDied:
            engine.quit()
            engine = UCIEngine(self.path, self.hash_mb)
            raise
        finally:
            self.idle.put(engine)

    def submit(self, task, *args):
        return self.executor.submit(self.run, task, *args)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        for _ in range(self.workers):
            try:
                self.idle.get_nowait().quit()
            except Exception:
                pass


def opponent_move(engine, moves, depth):
    """Stockfish's move after ``moves`` (UCI) from the start position, which keeps repetitions visible."""
    return engine.bestmove("startpos moves " + " ".join(moves) if moves else "startpos", depth)


def label_position(engine, fen, depth, scale=WIN_SCALE):
    """(UCI moves, mover win probabilities) for every playable move of ``fen``."""
    moves = [move.uci() for move in playable_moves(chess.Board(fen))]
    scores = engine.scores(fen, moves, depth)
    kept = [move for move in moves if move in scores]
    return kept, [win_probability(*scores[move], scale) for move in kept]


class Game:
    def __init__(self, number, rng, opening_plies, holdout_every):
        board = chess.Board()
        while True:
            for _ in range(int(rng.integers(0, opening_plies + 1))):
                moves = list(board.legal_moves)
                if not moves:  # Mate or stalemate within the random opening: start again.
                    break
                board.push(moves[int(rng.integers(len(moves)))])
            if not board.is_game_over():
                break
            board = chess.Board()
        self.number, self.board = number, board
        self.opening = len(board.move_stack)
        self.model_color = bool(rng.random() < 0.5)  # chess.WHITE is True.
        self.holdout = holdout_every > 0 and number % holdout_every == holdout_every - 1
        self.opponent = None  # {"depth", "share", "elo"}: set by the run.

    def result(self, max_plies):
        """Model score (1, 0.5, 0) and termination, or None while the game goes on."""
        # Draw claims are checked directly: python-chess's claim_draw tries every legal move.
        outcome = self.board.outcome()
        if outcome is None:
            if self.board.is_repetition(3):
                return 0.5, "threefold_repetition"
            if self.board.halfmove_clock >= 100:
                return 0.5, "fifty_moves"
            if len(self.board.move_stack) - self.opening < max_plies:
                return None
            return 0.5, "max plies"
        score = 0.5 if outcome.winner is None else float(outcome.winner == self.model_color)
        return score, outcome.termination.name.lower()

    def record(self, score, termination):
        return {"game": self.number, "model_white": self.model_color, "holdout": self.holdout, "score": score,
                "termination": termination, "opening_plies": self.opening,
                "opponent_depth": self.opponent and self.opponent["depth"],
                "opponent_elo": self.opponent and self.opponent["elo"],
                "moves": [move.uci() for move in self.board.move_stack]}


class ModelPlayer:
    """The single-move engine over python-chess boards: the move with the highest 1 - V(child)."""

    def __init__(self, model, encoder, device):
        self.model, self.encoder, self.device = model, encoder, device

    @torch.no_grad()
    def choose(self, boards, scores=None):
        """The chosen move per board; ``scores``, if a list, receives each board's {uci: 1 - V(child)}."""
        moves = [playable_moves(board) for board in boards]
        table = pa.table({"fen": [board.fen() for board in boards],
                          "moves": [[move.uci() for move in row] for row in moves],
                          "p_win": [[0.0] * len(row) for row in moves]})
        children, _, groups = self.encoder(table)
        if len(children) != sum(map(len, moves)):
            raise RuntimeError("The child encoder dropped a playable move.")
        was_training = self.model.training
        self.model.eval()
        value = self.model.values(torch.from_numpy(children).to(self.device)).float().cpu().numpy()
        self.model.train(was_training)
        chosen, start = [], 0
        for row in moves:
            move_values = 1 - value[start:start + len(row)]
            chosen.append(row[int(np.argmax(move_values))])
            if scores is not None:
                scores.append({move.uci(): float(score) for move, score in zip(row, move_values, strict=True)})
            start += len(row)
        return chosen


def mistake_pairs(encoder, rows, others=None):
    """Children (best, other) of labelled rows, best first; the other move is the chosen one unless given."""
    best = [int(np.argmax(row["p_win"])) for row in rows]
    chosen = others if others is not None else [row["moves"].index(row["chosen"]) for row in rows]
    table = pa.table({"fen": [row["fen"] for row in rows],
                      "moves": [[row["moves"][b], row["moves"][c]] for row, b, c in zip(rows, best, chosen)],
                      "p_win": [[row["p_win"][b], row["p_win"][c]] for row, b, c in zip(rows, best, chosen)]})
    boards, values, _ = encoder(table, draws=np.zeros(len(rows)))
    if len(boards) != 2 * len(rows):
        raise RuntimeError("Every mistake needs two children.")
    return boards.reshape(-1, 2, 65), values.reshape(-1, 2)


def game_pairs(encoder, rows, min_regret, rng, alternatives=1):
    """Training pairs (best move, another move) for every row with two or more moves.

    Returns the pairs, whether each is the model's mistake, and each pair's regret for oversampling.
    With ``alternatives`` 1 a mistake pairs the best move with the chosen one and a good decision with
    a uniformly drawn other move, as in the base training. With more, every row pairs the best move with
    the chosen move (unless it is the best) and with random other moves, ``alternatives`` in all where the
    row has them: Stockfish scored every move, so the rejected ones teach for free, on positions the model
    really reaches. Rows with the model's own move values (``model_values``) take the rejected moves the
    model rated highest, the ones it nearly played; rows without take random ones. Only the chosen move's
    pair carries its regret; the others count as good decisions.
    """
    rows = [row for row in rows if len(row["moves"]) > 1]
    pair_rows, others, mistakes, regrets = [], [], [], []
    for row in rows:
        best = int(np.argmax(row["p_win"]))
        chosen = row["moves"].index(row["chosen"])
        mistake = row["regret"] >= min_regret
        if alternatives <= 1:
            if mistake:
                picks = [chosen]
            else:
                other = int(rng.integers(len(row["moves"]) - 1))
                picks = [other + (other >= best)]
        else:
            picks = [chosen] if chosen != best else []
            rest = [index for index in range(len(row["moves"])) if index not in (best, chosen)]
            count = min(alternatives - len(picks), len(rest))
            model_values = row.get("model_values")
            if count > 0 and model_values is not None:  # The model's own near-misses first.
                rest.sort(key=lambda index: -model_values[index] if model_values[index] == model_values[index]
                          else math.inf)
                picks += rest[:count]
            elif count > 0:
                picks += [int(index) for index in rng.choice(rest, size=count, replace=False)]
            if not picks:  # Two moves and the best was chosen: pair it with the other.
                picks = [1 - best]
        for pick in picks:
            own = pick == chosen
            pair_rows.append(row)
            others.append(pick)
            mistakes.append(own and mistake)
            regrets.append(row["regret"] if own else 0.0)
    mistakes = np.array(mistakes, dtype=bool)
    regrets = np.array(regrets, dtype=np.float32)
    parts = [mistake_pairs(encoder, pair_rows[start:start + 4096], others[start:start + 4096])
             for start in range(0, len(pair_rows), 4096)]
    if not parts:
        return np.zeros((0, 2, 65), dtype=np.uint8), np.zeros((0, 2), dtype=np.float32), mistakes, regrets
    return (np.concatenate([part[0] for part in parts]), np.concatenate([part[1] for part in parts]), mistakes,
            regrets)


class Replay:
    """Dataset pairs in the base run's order, from its cursor onward."""

    def __init__(self, stream, cursor, shards):
        self.stream, self.cursor, self.shards = stream, cursor, shards
        self.item = None

    def take(self, count):
        boards, values = [], []
        while count > 0:
            if self.item is None:
                (_, _, chunk, chunks, _), chunk_boards, chunk_values = self.stream.next()
                self.item = chunk, chunks, chunk_boards, chunk_values
            chunk, chunks, chunk_boards, chunk_values = self.item
            pairs, start = len(chunk_values) // 2, self.cursor["offset"]
            used = max(0, min(count, pairs - start))
            boards.append(chunk_boards[2 * start:2 * (start + used)])
            values.append(chunk_values[2 * start:2 * (start + used)])
            self.cursor["offset"] += used
            count -= used
            if self.cursor["offset"] >= pairs:
                c = self.cursor
                following = (c["pass_index"], c["shard"], chunk + 1) if chunk + 1 < chunks else \
                    (c["pass_index"], c["shard"] + 1, 0) if c["shard"] + 1 < self.shards else (c["pass_index"] + 1, 0, 0)
                c.update(pass_index=following[0], shard=following[1], chunk=following[2], offset=0)
                self.item = None
        return np.concatenate(boards), np.concatenate(values)


class PairBuffer:
    """A ring of training pairs: each new pair replaces the oldest once full."""

    def __init__(self, capacity):
        self.boards = np.zeros((capacity, 2, 65), dtype=np.uint8)
        self.values = np.zeros((capacity, 2), dtype=np.float32)
        self.weights = np.ones(capacity, dtype=np.int64)  # Times a pair is drawn per epoch.
        self.capacity, self.size, self.next = capacity, 0, 0

    def add(self, boards, values, weights=None):
        weights = np.ones(len(boards), dtype=np.int64) if weights is None else weights
        for board, value, weight in zip(boards, values, weights, strict=True):
            self.boards[self.next], self.values[self.next], self.weights[self.next] = board, value, weight
            self.next = (self.next + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)


class SeenPositions:
    """The most recent ``window`` positions by FEN without move counters; ``add`` says whether one is new."""

    def __init__(self, window=SEEN_WINDOW):
        self.order, self.keys = deque(), set()
        self.window = window

    def add(self, fen):
        key = hash(" ".join(fen.split()[:4]))
        if key in self.keys:
            return False
        self.keys.add(key)
        self.order.append(key)
        if len(self.order) > self.window:
            self.keys.discard(self.order.popleft())
        return True


def weighted_epoch(rng, *parts):
    """A shuffled epoch over buffers laid end to end: each pair as many times as its weight."""
    weights = np.concatenate([part.weights[:part.size] for part in parts])
    return rng.permutation(np.repeat(np.arange(len(weights)), weights))


def label_parts(directory):
    return sorted(directory.glob("part-*.parquet"))


def train_stockfish_rl(args):
    opponent_mix = parse_opponents(args.opponents)
    mistake_weight = int(getattr(args, "mistake_oversample", 1))
    blunder_weight = int(getattr(args, "blunder_oversample", 1))
    inject = bool(getattr(args, "inject", False))
    unique = bool(getattr(args, "unique_positions", False))
    alternatives = int(getattr(args, "alternatives", 1))  # Rejected moves paired with the best, per position.
    budget = int(getattr(args, "positions", 0) or 0)  # Dataset positions; 0: no limit.
    if min(mistake_weight, blunder_weight) < 1:
        raise ValueError("Oversample mistakes and blunders at least once.")
    if args.best_games < 0 or args.elo_k <= 0:
        raise ValueError("Use a non-negative --best-games and a positive --elo-k.")
    if (not 0 < args.game_fraction < 1 or min(args.mistake_slots, args.position_slots, args.replay_ratio) <= 0
            or min(args.batch_size, args.games, args.label_workers, args.lr) <= 0):
        raise ValueError("Use a game fraction in (0, 1) and positive buffer slots, replay ratio, sizes and rate.")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    labels = args.output / "labels"
    labels.mkdir(exist_ok=True)
    checkpoint = args.output / "last.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Use --resume with an existing checkpoint or choose a fresh output directory.")
    saved = torch.load(checkpoint if args.resume else args.init, weights_only=True, map_location="cpu")
    if saved["setup"]["architecture"] not in MODELS:
        raise ValueError(f"{args.init} is not an expert-system checkpoint.")
    model = MODELS[saved["setup"]["architecture"]]()
    if hasattr(model, "nudge"):
        model.nudge, model.nudge_rate = saved["setup"].get("nudge", 0.0), saved["setup"].get("nudge_rate", 0.01)
    if hasattr(model, "wake_rate"):
        model.wake_rate = saved["setup"].get("wake_rate", model.wake_rate)
        model.wake_share = saved["setup"].get("wake_share", model.wake_share)
        model.bias_rate = saved["setup"].get("bias_rate", model.bias_rate)
        # Games come after the pretraining warm-up: free routing above the floor.
        model.bias_free = "bias_until" in saved["setup"]
        model.weak_ratio = saved["setup"].get("weak_ratio", model.weak_ratio)
    model.load_state_dict(saved["model"])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    optimizer.load_state_dict(saved["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    if args.resume:
        setup, cursor = saved["setup"], saved["cursor"]
    else:
        base = saved["cursor"]
        cursor = {key: base[key] for key in ("pass_index", "shard", "chunk", "offset", "positions", "step")}
        cursor.update(rl_steps=0, rl_pairs=0, games=0, labelled=0, mistakes=0, label_part=0, cycle=0,
                      elo=float(ANCHOR_ELO))
        setup = {**saved["setup"], "stage": STAGE, "init": str(args.init), "init_positions": base["positions"],
                 "opponent": "Stockfish 14.1", "win_scale": args.win_scale, "min_regret": args.min_regret,
                 "opening_plies": args.opening_plies, "max_plies": args.max_plies,
                 "holdout_every": args.holdout_every, "game_holdout_positions": args.game_holdout,
                 "seed_labels": [str(folder) for folder in (args.seed_labels if isinstance(args.seed_labels, list)
                                                            else [args.seed_labels])] if getattr(args, "seed_labels", None) else None}
    del saved
    cursor.setdefault("cycle", 0)  # Epochs over the buffer.
    cursor.setdefault("repeats", 0)  # Positions skipped as seen before.
    cursor.setdefault("game_pairs", 0)  # Game pairs trained.
    if "elo" not in cursor:  # A run from before the rating: replay the games the cursor counts.
        cursor["elo"] = float(ANCHOR_ELO)
        if (args.output / "games.jsonl").exists():
            with (args.output / "games.jsonl").open() as handle:
                for _, line in zip(range(cursor["games"]), handle):
                    game = json.loads(line)
                    cursor["elo"] = elo_update(cursor["elo"], game["score"], args.elo_k,
                                               game.get("opponent_elo") or ANCHOR_ELO)
    ratings = {opponent["depth"]: opponent["elo"] for opponent in opponent_mix}
    rated = {opponent["depth"]: opponent["elo"] for opponent in setup.get("opponents") or []}
    if args.resume and rated and rated != ratings:
        # New opponent ratings: the current rating is replayed from the games under them, and the record
        # list starts again (records under the old ratings keep their files but are no longer compared).
        cursor["elo"] = float(ANCHOR_ELO)
        if (args.output / "games.jsonl").exists():
            with (args.output / "games.jsonl").open() as handle:
                for _, line in zip(range(cursor["games"]), handle):
                    game = json.loads(line)
                    cursor["elo"] = elo_update(cursor["elo"], game["score"], args.elo_k,
                                               ratings.get(game.get("opponent_depth"), ANCHOR_ELO))
        setup.pop("best", None)
        setup.setdefault("rating_changes", []).append({"games": cursor["games"], "from": rated, "to": ratings,
                                                       "elo": cursor["elo"]})
    for stale in ("opponent_depth", "anchor_elo", "cycle_mistakes", "mistake_weight", "mistake_fraction", "repeats", "buffer", "cycle_games",
                  "tune_games", "window_games", "epochs", "mistake_oversample"):
        setup.pop(stale, None)
    setup.update(device=str(device), label_workers=args.label_workers, opponent_workers=args.opponent_workers,
                 games=args.games, mistake_slots=args.mistake_slots, position_slots=args.position_slots,
                 replay_ratio=args.replay_ratio, game_fraction=args.game_fraction, rl_batch_size=args.batch_size,
                 best_games=args.best_games, opponents=opponent_mix, elo_k=args.elo_k, label_depth=args.label_depth,
                 rl_lr=args.lr, regret_oversample={"mistake": mistake_weight, "blunder": blunder_weight},
                 inject=inject, unique_positions=unique, dataset_budget=budget or None, alternatives=alternatives,
                 checkpoint_seconds=getattr(args, "checkpoint_seconds", CHECKPOINT_SECONDS))

    def write_config():
        write_json(args.output / "config.json", {**setup, "architecture": STAGE, "model_architecture": model.architecture})

    write_config()
    if args.resume:
        trim_history(args.output / "events.jsonl", "rl_steps", cursor["rl_steps"])
        trim_history(args.output / "cycles.jsonl", "cycles_completed", cursor["cycle"])

    dataset = Path(setup["dataset"]) if args.data is None else args.data
    manifest = json.loads((dataset / "download-manifest.json").read_text())
    paths = [dataset / shard["name"] for shard in manifest["shards"]]
    held = min(HOLDOUT_SHARDS, len(paths) - 1)
    dataset_holdout, paths = paths[len(paths) - held:], paths[:len(paths) - held]
    rng = np.random.default_rng([args.seed, cursor["games"], cursor["rl_steps"]])
    score_weight = setup["score_weight"]
    replay_pairs = args.batch_size - round(args.batch_size * args.game_fraction)
    game_count = args.batch_size - replay_pairs  # Game pairs per batch.

    monitor = Monitor(args.output)
    monitor.update({"status": "loading", "pid": os.getpid(), "positions_trained": cursor["positions"],
                    "global_step": cursor["step"], "rl_steps": cursor["rl_steps"], "games_played": cursor["games"]})
    buffers = {"mistakes": PairBuffer(args.mistake_slots), "positions": PairBuffer(args.position_slots)}
    fresh = []  # Labelled training rows not yet in the buffer.
    epoch = {"order": np.zeros(0, dtype=np.int64), "at": 0, "steps": 0, "games": [], "regrets": [],
             "mistakes": 0, "positions": 0, "started": time.monotonic()}
    game_holdout = []  # Labelled rows of held-out games, a fixed test set once full.
    pending_rows = []
    results, regrets = deque(maxlen=RECENT_GAMES), deque(maxlen=RECENT_MOVES)
    lengths = deque(maxlen=RECENT_GAMES)
    faced = deque(maxlen=RECENT_GAMES)  # (opponent depth, score) of the recent games.
    totals = np.zeros(7)
    credit = 0.0
    started = time.monotonic()
    timers = dict(report=0.0, event=0.0, save=started, eval=started, best=-math.inf)
    labelled_at_start = cursor["labelled"]
    positions_at_start = cursor["positions"]
    rate_window = deque([(time.monotonic(), cursor["positions"])])  # Dataset positions over the last 2 minutes.
    seen = SeenPositions()

    def flush_labels():
        if pending_rows:
            pq.write_table(pa.Table.from_pylist(pending_rows),
                           labels / f"part-{cursor['label_part']:05d}.parquet")
            cursor["label_part"] += 1
            pending_rows.clear()

    def insert(rows):
        """New pairs replace the oldest of their kind; returns mistakes added, pairs added, and their total weight."""
        boards, values, mistakes, regrets = game_pairs(encoder, rows, args.min_regret, rng, alternatives)
        weights = np.where(regrets >= BLUNDER, blunder_weight, np.where(mistakes, mistake_weight, 1))
        buffers["mistakes"].add(boards[mistakes], values[mistakes], weights[mistakes])
        buffers["positions"].add(boards[~mistakes], values[~mistakes], weights[~mistakes])
        return int(mistakes.sum()), len(boards), int(weights.sum())

    def restore():
        """Rebuild the game holdout and the buffer (newest rows of each kind) from saved labels.

        ``seed_labels`` (another run's labels, read only) come first, so a fresh run starts with a
        full buffer and the same held-out game positions.
        """
        # Enough rows of each kind to fill its buffer: a row gives up to ``alternatives`` pairs, one a mistake.
        newest = {True: deque(maxlen=args.mistake_slots),
                  False: deque(maxlen=max(1, args.position_slots // max(1, alternatives - 1)))}
        sources = getattr(args, "seed_labels", None) or []
        sources = [sources] if isinstance(sources, (str, Path)) else sources
        seeded = [part for folder in sources for part in label_parts(Path(folder))]
        for part in [*seeded, *label_parts(labels)]:
            if part.parent == labels and int(part.stem.split("-")[1]) >= cursor["label_part"]:
                part.unlink()  # Written after the last checkpoint: the cursor does not count it.
                continue
            for row in pq.read_table(part).to_pylist():
                seen.add(row["fen"])
                if row["holdout"]:
                    if len(game_holdout) < args.game_holdout:
                        game_holdout.append(row)
                elif len(row["moves"]) > 1:
                    newest[row["regret"] >= args.min_regret].append(row)
        for rows in newest.values():
            if rows:
                insert(list(rows))

    def save():
        flush_labels()
        atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "cursor": cursor.copy(), "setup": setup})
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})
        release_memory()

    def model_values(network):
        return lambda boards: network.values(torch.from_numpy(np.ascontiguousarray(boards)).to(device))

    def holdout_arrays(rows):
        table = pa.table({"fen": [row["fen"] for row in rows], "moves": [row["moves"] for row in rows],
                          "p_win": [row["p_win"] for row in rows]})
        return encoder(table)

    def measure():
        model.eval()
        info = {f"holdout_{key}": value
                for key, value in evaluate(model_values(model), dataset_eval, score_weight).items()}
        if len(game_holdout) >= args.game_holdout:
            info.update({f"game_holdout_{key}": value
                         for key, value in evaluate(model_values(model), game_eval(), score_weight).items()})
        model.train()
        release_memory()
        return info

    cached = {}

    def game_eval():
        if "game" not in cached:
            cached["game"] = holdout_arrays(game_holdout[:args.game_holdout])
            if "base_game_holdout" not in setup:
                initial = type(model)()
                initial.load_state_dict(torch.load(setup["init"], weights_only=True, map_location="cpu",
                                                   mmap=True)["model"])
                initial.to(device).eval()
                setup["base_game_holdout"] = evaluate(model_values(initial), cached["game"], score_weight)
                del initial
                write_config()
                monitor.update({f"base_game_holdout_{k}": v for k, v in setup["base_game_holdout"].items()})
        return cached["game"]

    def train_step(game_boards, game_values):
        game_pairs_now = len(game_values) // 2
        replay_boards, replay_values = replay.take(args.batch_size - game_pairs_now)
        board = torch.from_numpy(np.concatenate((game_boards, replay_boards))).to(device)
        probability = torch.from_numpy(np.concatenate((game_values, replay_values))).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, value, predicted, target, _ = pair_loss(model, board, probability, score_weight=score_weight,
                                                      pair_weight=setup.get("pair_weight", 1.0),
                                                      balance_weight=setup.get("balance_weight", 0.0))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            error = (predicted - target).abs()
            step_totals = [float(loss), float(error[:game_pairs_now].sum()),
                           float((predicted[:game_pairs_now] > 0).sum()), float(error[game_pairs_now:].sum()), 1,
                           game_pairs_now, args.batch_size - game_pairs_now]
        with state:
            totals[:] += step_totals
            # Injecting, positions counts dataset pairs only, as in the base run; otherwise every pair.
            cursor.update(rl_steps=cursor["rl_steps"] + 1, rl_pairs=cursor["rl_pairs"] + args.batch_size,
                          positions=cursor["positions"] + (args.batch_size - game_pairs_now if inject else args.batch_size),
                          game_pairs=cursor["game_pairs"] + game_pairs_now, step=cursor["step"] + 1)

    def buffer_size():
        return buffers["mistakes"].size + buffers["positions"].size

    def epoch_order():
        return weighted_epoch(rng, buffers["mistakes"], buffers["positions"])

    def buffer_pairs(slots):
        """Pairs at combined slot numbers: mistakes first, then the other positions."""
        split = buffers["mistakes"].size
        boards = np.empty((len(slots), 2, 65), dtype=np.uint8)
        values = np.empty((len(slots), 2), dtype=np.float32)
        low = slots < split
        boards[low], values[low] = buffers["mistakes"].boards[slots[low]], buffers["mistakes"].values[slots[low]]
        rest = slots[~low] - split
        boards[~low], values[~low] = buffers["positions"].boards[rest], buffers["positions"].values[rest]
        return boards.reshape(-1, 65), values.reshape(-1)

    def recent_rate(now):
        rate_window.append((now, cursor["positions"]))
        while len(rate_window) > 2 and now - rate_window[1][0] >= 120:
            rate_window.popleft()
        (then, before), (_, after) = rate_window[0], rate_window[-1]
        return (after - before) / max(now - then, 1e-6)

    def report(status="playing", event=False):
        now = time.monotonic()
        played = np.array(results) if results else np.zeros(0)
        recent = np.array(regrets) if regrets else np.zeros(0)
        info = {"status": status, "cycle": cursor["cycle"] + 1, "positions_trained": cursor["positions"],
                "global_step": cursor["step"], "rl_steps": cursor["rl_steps"], "rl_pairs": cursor["rl_pairs"],
                "games_played": cursor["games"], "labelled_moves": cursor["labelled"], "elo": cursor["elo"],
                "repeats_skipped": cursor["repeats"], "game_pairs_trained": cursor["game_pairs"],
                "position_budget": budget or None,
                "positions_per_second": (cursor["positions"] - positions_at_start) / max(now - started, 1e-6),
                "recent_positions_per_second": recent_rate(now),
                "mistakes_found": cursor["mistakes"], "buffer_mistakes": buffers["mistakes"].size,
                "buffer_positions": buffers["positions"].size,
                "epoch_progress": epoch["at"] / max(len(epoch["order"]), 1),
                "game_holdout_size": len(game_holdout), "games_running": len(games),
                "labels_pending": len(labelling),
                "labels_per_second": (cursor["labelled"] - labelled_at_start) / max(now - started, 1e-6),
                "effective_lr": optimizer.param_groups[0]["lr"]}
        if len(played):
            info.update(game_score=float(played.mean()), game_win_rate=float((played == 1).mean()),
                        game_draw_rate=float((played == 0.5).mean()), game_loss_rate=float((played == 0).mean()),
                        game_plies=float(np.mean(lengths)), recent_games=len(played))
            scores = {o["depth"]: [r for d, r in faced if d == o["depth"]] for o in opponent_mix}
            info["game_opponents"] = {str(depth): {"games": len(got), "score": float(np.mean(got)) if got else None}
                                      for depth, got in scores.items()}
        if len(recent):
            info.update(game_regret=float(recent.mean()), game_best_move=float((recent <= 1e-6).mean()),
                        game_mistake_rate=float((recent >= args.min_regret).mean()),
                        game_blunder_rate=float((recent >= BLUNDER).mean()), recent_moves=len(recent))
        if totals[4]:
            steps, pairs = totals[4], totals[5]
            info.update(train_loss=totals[0] / steps, replay_pair_mae=totals[3] / max(totals[6], 1),
                        game_share=pairs / max(pairs + totals[6], 1))
            if pairs:
                info.update(mistake_pair_mae=totals[1] / pairs, mistake_order_accuracy=totals[2] / pairs)
            if event:
                totals[:] = 0
        monitor.update(info, event=event)

    games, labelling = [], {}
    with ExitStack() as stack:
        stopped = stopping_signals(stack)
        library = Path(stack.enter_context(TemporaryDirectory())) / "expert_pairs.so"
        compile_generator(library, Path(__file__).with_name("expert_pairs.c"))
        encoder = ChildEncoder(library)
        if inject:  # Games use a copy on the CPU: training runs in its own thread and keeps the GPU.
            torch.set_num_threads(2)
            play_model = type(model)()
            play_model.load_state_dict(model.state_dict())
            play_model.eval()
        player = (ModelPlayer(play_model, encoder, torch.device("cpu")) if inject else
                  ModelPlayer(model, encoder, device))
        # Two locks, always taken model first: the trainer holds ``model_lock`` through each step; the game loop
        # takes it only to evaluate, save or copy weights, and takes the short ``state`` lock (buffer, credit,
        # cursor) for its bookkeeping, so play and labelling keep pace with training.
        model_lock, state = threading.RLock(), threading.RLock()
        budget_reached, halt, trainer_error = threading.Event(), threading.Event(), []
        restore()
        dataset_eval = holdout_set(dataset_holdout[:2], encoder)
        if "start_holdout" not in setup:
            model.eval()
            setup["start_holdout"] = evaluate(model_values(model), dataset_eval, score_weight)
            model.train()
            write_config()
        if getattr(args, "reset_best", False):  # The rating has settled: the highest counts from here.
            setup.pop("best", None)
            for old in args.output.glob(f"{RECORD_PREFIX}*.pt"):
                old.rename(old.with_name(f"before-reset-{old.name}"))
            monitor.update({key: None for key in list(monitor.state) if key.startswith("best_")})
            write_config()
        records = elo_checkpoints(args.output, RECORD_PREFIX)
        highest = records[0][1] if records else None
        if highest is not None and highest.name != setup.get("best", {}).get("file"):  # Newer than last.pt.
            setup["best"] = torch.load(highest, weights_only=True, map_location="cpu", mmap=True)["setup"]["best"]
        if "elo" not in setup.get("best", {}):  # Chosen by score before the rating: the rating decides now.
            setup.pop("best", None)
        monitor.update({key: None for key in list(monitor.state) if key.startswith("best_")})  # No stale record.
        monitor.update({f"best_{key}": value for key, value in setup.get("best", {}).items()})
        monitor.update({**{f"base_holdout_{k}": v for k, v in setup["start_holdout"].items()},
                        **{f"base_game_holdout_{k}": v for k, v in setup.get("base_game_holdout", {}).items()}})
        stream = ShardStream(paths, encoder, setup["seed"], cursor, depth=2)
        stack.callback(stream.close)
        replay = Replay(stream, cursor, len(paths))
        opponents = stack.enter_context(ExitStack())
        opponent_pool = StockfishPool(args.stockfish, args.opponent_workers, hash_mb=1)  # Depth 2 needs no hash.
        opponents.callback(opponent_pool.close)
        label_pool = StockfishPool(args.stockfish, args.label_workers)
        opponents.callback(label_pool.close)
        monitor.update(measure(), event=True)
        started_games = cursor["games"]

        def new_game():
            nonlocal started_games
            game = Game(started_games, rng, args.opening_plies, args.holdout_every)
            game.opponent = opponent_mix[int(rng.choice(len(opponent_mix), p=[o["share"] for o in opponent_mix]))]
            started_games += 1
            return game

        def may_start():
            return (not stopped.is_set() and not budget_reached.is_set()
                    and (not args.max_games or started_games < args.max_games))

        def train_forever():
            """Injecting: one step after another, game pairs as earned, until stopped or the budget is trained."""
            try:
                while not (halt.is_set() or stopped.is_set() or budget_reached.is_set()):
                    with model_lock:
                        train_some(1)
                    if budget and cursor["positions"] >= budget:
                        budget_reached.set()
                    time.sleep(0)  # Let the game loop run.
            except BaseException as error:
                trainer_error.append(error)
                stopped.set()

        def tick(status):
            now = time.monotonic()
            if now - timers["report"] >= REPORT_SECONDS:
                event = now - timers["event"] >= EVENT_SECONDS
                report(status, event=event)
                timers["report"] = now
                if event:
                    timers["event"] = now

        def accept(task, result):
            fen, chosen, number, ply, holdout, positions, scored = task
            moves, probability = result
            if chosen not in moves:
                return
            regret = max(probability) - probability[moves.index(chosen)]
            row = {"fen": fen, "moves": moves, "p_win": probability, "chosen": chosen, "regret": regret,
                   "model_values": [scored.get(move, math.nan) for move in moves],
                   "game": number, "ply": ply, "holdout": holdout, "positions": positions,
                   "cycle": cursor["cycle"] + 1}
            pending_rows.append(row)
            cursor["labelled"] += 1
            regrets.append(regret)
            epoch["regrets"].append(regret)
            if holdout:
                if len(game_holdout) < args.game_holdout:
                    game_holdout.append(row)
            else:
                if regret >= args.min_regret:
                    cursor["mistakes"] += 1
                if len(moves) > 1:
                    fresh.append(row)
            if len(pending_rows) >= LABEL_FLUSH:
                flush_labels()

        @torch.no_grad()
        def buffer_fixed():
            """Share of the buffer's mistakes that the model now ranks below the best move."""
            size = buffers["mistakes"].size
            if not size:
                return None
            boards = buffers["mistakes"].boards[:size].reshape(-1, 65)
            model.eval()
            value = torch.cat([model.values(torch.from_numpy(boards[start:start + 8192]).to(device))
                               for start in range(0, len(boards), 8192)]).view(-1, 2)
            model.train()
            return float((value[:, 0] < value[:, 1]).float().mean())  # Lower V(best child) = better move.

        def end_epoch():
            cursor["cycle"] += 1
            scores, regret = np.array(epoch["games"]), np.array(epoch["regrets"])
            summary = {"cycles_completed": cursor["cycle"], "cycle_games": len(scores),
                       "cycle_score": float(scores.mean()) if len(scores) else None,
                       "cycle_win_rate": float((scores == 1).mean()) if len(scores) else None,
                       "cycle_loss_rate": float((scores == 0).mean()) if len(scores) else None,
                       "cycle_regret": float(regret.mean()) if len(regret) else None,
                       "cycle_blunder_rate": float((regret >= BLUNDER).mean()) if len(regret) else None,
                       "cycle_mistakes": epoch["mistakes"], "cycle_positions": epoch["positions"],
                       "cycle_train_steps": epoch["steps"], "window_mistakes_fixed": buffer_fixed(),
                       "cycle_seconds": time.monotonic() - epoch["started"]}
            if len(game_holdout) >= args.game_holdout:  # The fixed held-out game positions (~1 s).
                model.eval()
                summary.update({f"game_holdout_{key}": value for key, value in
                                evaluate(model_values(model), game_eval(), score_weight).items()})
                model.train()
            summary["elo"] = cursor["elo"]
            monitor.update(summary)
            latest = {key: monitor.state.get(key) for key in ("game_holdout_regret", "holdout_regret")}
            with (args.output / "cycles.jsonl").open("a") as handle:
                handle.write(json.dumps({**summary, **latest, "games_played": cursor["games"],
                                         "rl_steps": cursor["rl_steps"]}) + "\n")
            epoch.update(order=epoch_order(), at=0, steps=0, games=[], regrets=[], mistakes=0,
                         positions=0, started=time.monotonic())

        def keep_best():
            """Save the weights as highest_new_elo_<elo>.pt when the rounded rating beats the best so far.

            The rating follows the last couple of hundred games, played by the weights of the last few
            epochs, the newest of which are saved. Earlier record holders stay; a new record must round
            higher, so it never overwrites one of them.
            """
            best = setup.get("best")
            if (cursor["games"] < args.best_games or (best is not None and round(cursor["elo"]) <= round(best["elo"]))
                    or time.monotonic() - timers["best"] < BEST_SAVE_SECONDS):
                return
            path = args.output / f"{RECORD_PREFIX}{round(cursor['elo'])}.pt"
            setup["best"] = {"elo": cursor["elo"], "file": path.name, "epoch": cursor["cycle"] + 1,
                             "games_played": cursor["games"],
                             "positions": cursor["positions"],
                             "game_holdout_regret": monitor.state.get("game_holdout_regret"),
                             "saved_at": datetime.now(timezone.utc).isoformat()}
            atomic_checkpoint(path, {"model": model.state_dict(), "cursor": cursor.copy(), "setup": setup})
            timers["best"] = time.monotonic()
            write_config()
            monitor.update({f"best_{key}": value for key, value in setup["best"].items()})

        def next_slots(count):
            """The next ``count`` pairs of the running epoch."""
            if epoch["at"] >= len(epoch["order"]):
                if len(epoch["order"]):
                    end_epoch()
                else:
                    epoch["order"] = epoch_order()
            slots = epoch["order"][epoch["at"]:epoch["at"] + count]
            epoch["at"] += len(slots)
            slots = slots[slots < buffer_size()]  # The buffer may have grown or been refilled.
            if len(slots) < count:
                slots = np.concatenate((slots, rng.integers(buffer_size(), size=count - len(slots))))
            return slots

        def train_some(limit):
            """Up to ``limit`` steps of the running epoch, as far as the replay ratio allows.

            Injecting, every step runs: dataset pairs fill whatever the earned game pairs leave of the batch.
            """
            nonlocal credit
            for _ in range(limit):
                if inject:
                    with state:
                        count = min(int(credit), game_count) if buffer_size() else 0
                        pairs = (buffer_pairs(next_slots(count)) if count else
                                 (np.zeros((0, 65), dtype=np.uint8), np.zeros(0, dtype=np.float32)))
                        credit -= count
                        epoch["steps"] += 1
                    train_step(*pairs)
                    continue
                if credit < game_count or not buffer_size():
                    return
                train_step(*buffer_pairs(next_slots(game_count)))
                epoch["steps"] += 1
                credit -= game_count

        while may_start() and len(games) < args.games:
            games.append(new_game())
        status = "playing"
        trainer = threading.Thread(target=train_forever, name="trainer", daemon=True) if inject else None
        timers["sync"] = time.monotonic()
        try:
            if trainer is not None:
                trainer.start()
            while games or labelling:
                finished = False
                state.acquire()
                for game in list(games):
                    outcome = game.result(args.max_plies)
                    if outcome is not None:
                        games.remove(game)
                        results.append(outcome[0])
                        faced.append((game.opponent["depth"], outcome[0]))
                        epoch["games"].append(outcome[0])
                        lengths.append(len(game.board.move_stack) - game.opening)
                        cursor["games"] += 1
                        cursor["elo"] = elo_update(cursor["elo"], outcome[0], args.elo_k, game.opponent["elo"])
                        with (args.output / "games.jsonl").open("a") as handle:
                            handle.write(json.dumps({**game.record(*outcome), "epoch": cursor["cycle"] + 1,
                                                     "elo": cursor["elo"]}) + "\n")
                        finished = True
                        if may_start():
                            games.append(new_game())
                if stopped.is_set() or budget_reached.is_set():
                    games.clear()
                state.release()
                if finished:
                    with model_lock, state:
                        keep_best()
                if inject and time.monotonic() - timers["sync"] >= PLAY_SYNC_SECONDS:
                    with model_lock:
                        play_model.load_state_dict(model.state_dict())
                    timers["sync"] = time.monotonic()
                # The model moves in every game where it is to move, in one batch.
                if len(labelling) < 3 * args.label_workers:
                    ours = [game for game in games if game.board.turn == game.model_color]
                    if ours:
                        move_scores = []
                        chosen_moves = player.choose([game.board for game in ours], move_scores)
                        for game, move, scored in zip(ours, chosen_moves, move_scores, strict=True):
                            fen = game.board.fen()
                            if not unique or seen.add(fen):
                                task = (fen, move.uci(), game.number, len(game.board.move_stack), game.holdout,
                                        cursor["positions"], scored)
                                future = label_pool.submit(label_position, fen, args.label_depth, args.win_scale)
                                labelling[future] = task
                            else:
                                cursor["repeats"] += 1
                            game.board.push(move)
                    theirs = [game for game in games if game.board.turn != game.model_color
                              and game.result(args.max_plies) is None]
                    replies = {opponent_pool.submit(opponent_move, [move.uci() for move in game.board.move_stack],
                                                    game.opponent["depth"]): game for game in theirs}
                    for future, game in replies.items():
                        try:
                            game.board.push_uci(future.result())
                        except (EngineDied, ValueError) as error:
                            print(f"Opponent failed in game {game.number}: {error}", flush=True)
                            games.remove(game)
                # Labels that are ready; wait only if the label queue is full or play has ended.
                full = len(labelling) >= 3 * args.label_workers or not games
                done, _ = wait(labelling, timeout=1 if full else 0, return_when=FIRST_COMPLETED)
                state.acquire()
                for future in done:
                    task = labelling.pop(future)
                    try:
                        accept(task, future.result())
                    except Exception as error:  # One bad label must not stop the run.
                        print(f"Label of {task[0]} failed: {error}", flush=True)
                if fresh:
                    mistakes, count, weight = insert(fresh)
                    fresh.clear()
                    epoch["mistakes"] += mistakes
                    epoch["positions"] += count
                    credit += args.replay_ratio * weight
                tick("playing")
                state.release()
                if not stopped.is_set() and not inject:
                    with model_lock, state:
                        train_some(8)
                        if not (games or labelling):  # A fixed game budget ends with the training it earned.
                            train_some(10 ** 6)
                            if epoch["steps"]:
                                end_epoch()
                now = time.monotonic()
                if now - timers["eval"] >= args.eval_seconds:
                    with model_lock, state:
                        monitor.update(measure())
                    timers["eval"] = now
                if now - timers["save"] >= getattr(args, "checkpoint_seconds", CHECKPOINT_SECONDS):
                    with model_lock, state:
                        save()
                    timers["save"] = time.monotonic()
            if trainer_error:
                raise trainer_error[0]
            status = "interrupted" if stopped.is_set() else "completed"
        except Exception as error:
            monitor.update({"status": "failed", "error": str(error)})
            raise
        finally:
            halt.set()
            for held in (state, model_lock):  # An error may leave the game loop holding a lock the trainer needs.
                while True:
                    try:
                        held.release()
                    except RuntimeError:
                        break
            if trainer is not None and trainer.is_alive():
                trainer.join()
            opponents.close()
            if status != "playing":
                monitor.update(measure())
                report(status, event=True)
            save()
        return status
