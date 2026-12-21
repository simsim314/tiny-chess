"""Train the move side net on top of a top-3 expert network, then both together.

The side net (``TopExpertsWithMoves``) scores every legal move of a position from one pass over the board:
each move's code (from / to / captured rows) meets every chosen expert's stream through 64 -> 4 taps, and
the 120 taps give Q, the mover's win probability after the move. The dataset already lists every legal move
of a position with its Stockfish p_win, so one board pass trains about 35 targets.

Two phases, in one run:

  frozen  the first ``--frozen-positions`` positions: the expert network is fixed (no gradient, no wake-ups,
          no routing updates) and only the side net learns, at a constant ``--side-lr``.
  joint   then both learn with the same learning rate (cosine from ``--joint-lr`` to ``--terminal-lr`` over
          ``--joint-positions``): each step is half child pairs, trained as in the pretraining (two-hot
          cross-entropy + pair_weight x best-vs-other difference), and half positions with all their moves
          for the side net (BCE + pair_weight x each move's difference to the best).

Games against Stockfish (``--play-from``, see ``side_play``): from that many positions on, in the joint
phase, games run alongside; every decision is labelled by Stockfish and its rows (the side net's 10 moves;
the value net's pairs among its 5) are mixed into the batches, at most ``--play-share`` of each half, paced
to about ``--play-replay`` draws per decision. The Elo rating, games and labels are kept under ``play/``.

Both phases read the same shuffled shard stream; every row is encoded with its parent board and all its
children, and the pairs for the expert network are drawn from those (best move and one other at random).
The expert network keeps its own Adam moments from the checkpoint it starts from.
"""

from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from .expert_value import (MOVES_ARCHITECTURE, TOP3_ARCHITECTURE, ShareWeight, TopExpertsWithMoves, pair_loss,
                           pick_hinge, rank_hinge, side_loss)
from .king_capture import compile_generator
from .monitor import Monitor, write_json
from .permissive_policy import cosine_auxiliary_lr
from .selfplay import stopping_signals
from .side_play import RECENT_GAMES, SidePlay, game_pairs, join_side_rows, parse_top
from .train import atomic_checkpoint, trim_history
from .train_expert_value import (COLUMNS, HOLDOUT_SHARDS, ChildEncoder, ShardStream, evaluate_values, gate_usage,
                                 release_memory, string_buffers)

import ctypes as ct
import pyarrow as pa
import pyarrow.parquet as pq

CHECKPOINT_SECONDS = 300
PLAY_SYNC_SECONDS = 5  # How often the playing copy takes the trained weights.
HOLDOUT_POSITIONS = 1000
RECORDS_KEPT = 10  # Weights saved at the highest Elo records (best-elo/), the highest ones kept.
STREAM_DEPTH = 1  # Encoded chunks read ahead: each is ~16k positions with all their moves.
STREAM_PREFETCH = False  # Read the next shard only after this one: one decoded shard in memory.
STREAM_ROW_GROUPS = True  # Read a fifth of a shard (one row group) at a time: ~80 MB, not ~400 MB.


class MoveListEncoder(ChildEncoder):
    """Each row's parent board and every scored child: (parents, children, values, groups)."""

    def __init__(self, library):
        super().__init__(library)
        self.parents = ct.CDLL(str(library)).expert_move_parents
        self.parents.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
        self.parents.restype = ct.c_int

    def __call__(self, table, draws=None):
        children, values, groups = super().__call__(table)
        fen_data, fen_offsets = string_buffers(table.column("fen").combine_chunks())
        parents = np.empty((max(len(table), 1), 65), dtype=np.uint8)
        if self.parents(fen_data.ctypes.data, fen_offsets.ctypes.data, len(table), parents.ctypes.data) < 0:
            raise ValueError("Invalid FEN in a dataset row.")
        return {"parents": parents[:len(table)], "children": children, "values": values, "groups": groups}, None, None


def take_rows(bundle, start, stop):
    """Rows [start, stop) of an encoded chunk, with groups renumbered from 0."""
    groups = bundle["groups"]
    low, high = np.searchsorted(groups, [start, stop])
    return {"parents": bundle["parents"][start:stop], "children": bundle["children"][low:high],
            "values": bundle["values"][low:high], "groups": groups[low:high] - start}


def draw_pairs(rows, rng):
    """Best child and one other at random per row with two or more moves: boards (2n, 65) and values,
    best first, as ``pair_loss`` expects."""
    groups, values = rows["groups"], rows["values"]
    if not len(groups):
        return np.empty((0, 65), dtype=np.uint8), np.empty(0, dtype=np.float32)
    order = np.lexsort((-values, groups))
    sizes = np.bincount(groups, minlength=len(rows["parents"]))
    starts = np.cumsum(sizes) - sizes
    keep = sizes >= 2
    best = order[starts[keep]]
    other = order[starts[keep] + 1 + (rng.random(keep.sum()) * (sizes[keep] - 1)).astype(np.int64).clip(
        max=sizes[keep] - 2)]
    pick = np.stack((best, other), axis=1).reshape(-1)
    return rows["children"][pick], values[pick]


def move_holdout(paths, encoder, positions=HOLDOUT_POSITIONS):
    """Parents and every scored child of the first ``positions`` rows of each held-out shard."""
    parts, offset = [], 0
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            batch = next(parquet.iter_batches(batch_size=positions, columns=COLUMNS))
        bundle = encoder(pa.Table.from_batches([batch]))[0]
        bundle["groups"] = bundle["groups"] + offset
        offset += len(bundle["parents"])
        parts.append(bundle)
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


@torch.no_grad()
def holdout_scores(model, held, device, rows=256):
    """Side-net Q and the expert network's child values over every held-out move, in batches of parents."""
    groups, side, child = held["groups"], [], []
    for start in range(0, len(held["parents"]), rows):
        part = take_rows(held, start, start + rows)
        parents = torch.from_numpy(part["parents"]).to(device)
        children = torch.from_numpy(part["children"]).to(device)
        index = torch.from_numpy(part["groups"].astype(np.int64)).to(device)
        side.append(model.move_values(parents, children, index).float().cpu())
        child.append(model.values(children).float().cpu())
    return torch.cat(side).numpy().astype(np.float64), torch.cat(child).numpy().astype(np.float64), groups


def to_device(rows, device):
    tensor = lambda array, kind=None: torch.from_numpy(np.ascontiguousarray(array if kind is None else array.astype(kind))).to(device, non_blocking=True)
    return (tensor(rows["parents"]), tensor(rows["children"]), tensor(rows["groups"], np.int64), tensor(rows["values"]))


def switch_play_folder(cursor, folder):
    """A new play folder starts new games, rating window, running Elo and best-Elo records."""
    if cursor.get("play_folder", "play") != folder:
        for key in ("play", "best_elo", "best_elo_games", "best_elo_positions"):
            cursor.pop(key, None)
    cursor["play_folder"] = folder
    return folder


def switch_records(cursor, name):
    """A new best-Elo folder starts a new top 10, from games played after the switch only; the old folder's
    weights stay where they are."""
    if cursor.get("records_folder", "best-elo") != name:
        for key in ("best_elo", "best_elo_games", "best_elo_positions"):
            cursor.pop(key, None)
        cursor["records_from_games"] = None  # Set to the game count at the first report after the switch.
    cursor["records_folder"] = name
    return name


def train_side_moves(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    manifest = json.loads((args.data / "download-manifest.json").read_text())
    paths = [args.data / shard["name"] for shard in manifest["shards"]]
    held = min(HOLDOUT_SHARDS, len(paths) - 1)
    holdout, paths = paths[len(paths) - held:], paths[:len(paths) - held]
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "last.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Use --resume with an existing checkpoint or choose a fresh output directory.")

    model = TopExpertsWithMoves()
    if args.resume:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["model"])
        setup, cursor = saved["setup"], saved["cursor"]
    elif (start := torch.load(args.init, weights_only=True, map_location="cpu"))["setup"]["architecture"] == MOVES_ARCHITECTURE:
        # A new phase from a finished side-net run: both nets, both Adam states and the data stream carry on;
        # the phase counts its own positions and runs its own cosine (no frozen part unless asked).
        if args.joint_lr is None:
            raise ValueError("A phase that starts from a side-net run needs --joint-lr.")
        model.load_state_dict(start["model"])
        base = start["setup"]
        setup = {**{key: base[key] for key in base if key not in ("play", "device")},
                 "init": str(args.init), "init_architecture": MOVES_ARCHITECTURE,
                 "init_positions": base.get("init_positions", 0) + start["cursor"]["positions"],
                 "frozen_positions": args.frozen_positions, "joint_positions": args.joint_positions,
                 "position_budget": args.frozen_positions + args.joint_positions,
                 "side_batch": args.side_batch, "side_lr": args.side_lr, "joint_lr": args.joint_lr,
                 "terminal_lr": args.terminal_lr, "pair_weight": args.pair_weight}
        cursor = {**{key: start["cursor"][key] for key in ("pass_index", "shard", "chunk", "offset")},
                  "positions": 0, "step": 0}
    else:
        if start["setup"]["architecture"] != TOP3_ARCHITECTURE:
            raise ValueError(f"{args.init} is not a top-3 expert checkpoint.")
        missing, unexpected = model.load_state_dict(start["model"], strict=False)
        side_names = {name for name, _ in model.named_parameters() if name.startswith(("move_", "tap_", "read."))}
        if unexpected or set(missing) - side_names:
            raise ValueError(f"Checkpoint does not match: missing {missing}, unexpected {unexpected}")
        base = start["setup"]
        joint_lr = args.joint_lr if args.joint_lr is not None else cosine_auxiliary_lr(
            base["lr"], start["cursor"]["positions"], base["position_budget"], base["terminal_lr"])
        setup = {"architecture": MOVES_ARCHITECTURE, "dataset": str(args.data), "seed": args.seed,
                 "init": str(args.init), "init_positions": start["cursor"]["positions"],
                 "frozen_positions": args.frozen_positions, "joint_positions": args.joint_positions,
                 "position_budget": args.frozen_positions + args.joint_positions,
                 "side_batch": args.side_batch, "side_lr": args.side_lr, "joint_lr": joint_lr,
                 "terminal_lr": args.terminal_lr, "pair_weight": args.pair_weight,
                 "parameters": sum(p.numel() for p in model.parameters()),
                 "side_parameters": sum(p.numel() for p in model.side_parameters()),
                 "experts": model.experts, "active": model.active, "layers": model.layers, "width": model.width,
                 "embedding": model.embedding, "bins": len(model.centers), "move_width": model.move_width,
                 "taps": model.taps, "pretrain": {key: base.get(key) for key in (
                     "wake_rate", "wake_share", "bias_rate", "weak_ratio", "bias_until", "bias_fade",
                     "balance_weight", "pair_weight")},
                 "holdout_shards": [path.name for path in holdout]}
        cursor = dict(pass_index=0, shard=0, chunk=0, offset=0, positions=0, step=0)
    if getattr(args, "position_budget", None):  # Settable on resume too: a longer (or shorter) joint phase.
        if args.position_budget <= setup["frozen_positions"]:
            raise ValueError("--position-budget must be above the frozen positions.")
        setup["joint_positions"] = args.position_budget - setup["frozen_positions"]
        setup["position_budget"] = args.position_budget
    pretrain = setup["pretrain"]
    model.wake_rate, model.wake_share = pretrain["wake_rate"], pretrain["wake_share"]
    model.bias_rate, model.weak_ratio = pretrain["bias_rate"], pretrain.get("weak_ratio") or model.weak_ratio
    model.bias_free, model.bias_decay = True, 0.0  # Past the pretraining's balancing and fade.
    if getattr(args, "free_balance", None) is not None:  # Settable on resume too.
        setup["free_balance"] = args.free_balance
    model.free_balance = setup.get("free_balance", 0.0)
    if getattr(args, "play_from", None) is not None:  # Settable on resume too: the next phase.
        setup["play"] = {"from": args.play_from, "games": args.play_games, "label_workers": args.play_label_workers,
                         "opponent_workers": args.play_opponent_workers, "movetime": args.play_movetime,
                         "side_top": parse_top(args.play_side_top), "value_top": parse_top(args.play_value_top),
                         "folder": getattr(args, "play_folder", None) or "play",
                         "opponents": list(args.play_opponents), "elo_k": args.play_elo_k,
                         "replay": args.play_replay, "share": args.play_share, "capacity": args.play_capacity}
    playing = setup.get("play")
    play_folder = switch_play_folder(cursor, (playing or {}).get("folder", "play"))
    if getattr(args, "records_folder", None):  # Settable on resume too: a new top 10 from now on.
        setup["records_folder"] = args.records_folder
    records_name = switch_records(cursor, setup.get("records_folder", "best-elo"))
    records = args.output / (records_name if play_folder == "play" else f"{play_folder}/{records_name}")
    if getattr(args, "rank_share", None) is not None:  # Settable on resume too.
        setup["rank_share"] = args.rank_share
    if getattr(args, "pick_share", None) is not None:
        setup["pick_share"] = args.pick_share
    share = setup.get("rank_share", 0.0)  # Side net: best move into its top 1/2/4/8.
    pick_share = setup.get("pick_share", share)  # Value net: best of its 5 in game decisions.
    ranked = cursor.get("rank") or {}
    side_rank = ShareWeight(share, ranked.get("side"))
    value_pick = ShareWeight(pick_share, ranked.get("value"))
    model.to(device)
    trunk_optimizer = torch.optim.Adam(model.trunk_parameters(), lr=setup["joint_lr"], fused=device.type == "cuda")
    side_optimizer = torch.optim.Adam(model.side_parameters(), lr=setup["side_lr"], fused=device.type == "cuda")
    if args.resume:
        trunk_optimizer.load_state_dict(saved["trunk_optimizer"])
        side_optimizer.load_state_dict(saved["side_optimizer"])
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])
    elif setup.get("init_architecture") == MOVES_ARCHITECTURE:
        trunk_optimizer.load_state_dict(start["trunk_optimizer"])
        side_optimizer.load_state_dict(start["side_optimizer"])
        del start
    else:
        trunk_optimizer.load_state_dict(start["optimizer"])  # The expert network keeps its Adam moments.
        del start
    setup["device"] = str(device)
    write_json(args.output / "config.json", setup)

    def joint():
        return cursor["positions"] >= setup["frozen_positions"]

    def update_lr():
        if joint():
            lr = cosine_auxiliary_lr(setup["joint_lr"], cursor["positions"] - setup["frozen_positions"],
                                     max(setup["joint_positions"], 1), setup["terminal_lr"])
        else:
            lr = setup["side_lr"]
        for optimizer in (trunk_optimizer, side_optimizer):
            optimizer.param_groups[0]["lr"] = lr
        return lr

    monitor = Monitor(args.output)
    monitor.update({"status": "loading", "pid": os.getpid(), "positions_trained": cursor["positions"],
                    "global_step": cursor["step"]})
    totals = {}
    initial = cursor["positions"]
    started = last_report = last_save = last_eval = time.monotonic()
    recent = [(started, cursor["positions"])]

    def add(name, value, count=1):
        total, seen = totals.get(name, (0.0, 0))
        totals[name] = (total + float(value) * count, seen + count)

    def measure(held_moves, trunk=True):
        model.eval()
        side, child, groups = holdout_scores(model, held_moves, device)
        probability = held_moves["values"].astype(np.float64)
        result = {f"side_holdout_{key}": value for key, value in evaluate_values(1 - side, probability, groups, 0.0).items()}
        if trunk:
            result.update({f"holdout_{key}": value for key, value in evaluate_values(child, probability, groups, 0.5).items()})
            result.update(gate_usage(model, held_moves["children"], device))
        if joint():
            model.train()
        release_memory()
        return result

    def report(status="training"):
        now = time.monotonic()
        recent.append((now, cursor["positions"]))
        while len(recent) > 2 and now - recent[1][0] >= 120:
            recent.pop(0)
        info = {"status": status, "phase": "joint" if joint() else "frozen", "positions_trained": cursor["positions"],
                "global_step": cursor["step"], "effective_lr": side_optimizer.param_groups[0]["lr"],
                "data_pass": cursor["pass_index"] + 1,
                "positions_per_second": (cursor["positions"] - initial) / max(now - started, 1e-6),
                "recent_positions_per_second": (recent[-1][1] - recent[0][1]) / max(recent[-1][0] - recent[0][0], 1e-6),
                "route_bias_spread": (model.route_bias.max() - model.route_bias.min()).item()}
        info.update({name: total / max(seen, 1) for name, (total, seen) in totals.items()})
        totals.clear()
        if play is not None:
            info.update(play.stats())
            keep_record(info)
        monitor.update(info, event="side_loss" in info)

    def keep_record(info):
        """Save the weights whenever the Elo over a full window of games is the highest of the run."""
        if "best_elo" in cursor:
            info["best_elo"] = cursor["best_elo"]
        if cursor.get("records_from_games", 0) is None:
            cursor["records_from_games"] = info.get("play_games", 0)
        if info.get("play_games", 0) - cursor.get("records_from_games", 0) < RECENT_GAMES:
            return  # The window still holds games from before this top 10 started.
        elo = info.get("play_elo")
        if elo is None or info.get("play_recent_games", 0) < RECENT_GAMES or elo <= cursor.get("best_elo", -1):
            return
        cursor["best_elo"] = elo
        folder = records
        folder.mkdir(parents=True, exist_ok=True)
        record = {"elo": elo, "games": info["play_games"], "positions": cursor["positions"], "step": cursor["step"],
                  "lr": side_optimizer.param_groups[0]["lr"], "score": info.get("play_score"),
                  "window": info["play_recent_games"], "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        atomic_checkpoint(folder / f"elo-{elo:.0f}-games-{info['play_games']}.pt",
                          {"model": model.state_dict(), "setup": setup, "record": record})
        with (folder / "records.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        saved = sorted(folder.glob("elo-*.pt"), key=lambda path: (int(path.stem.split("-")[1]), path.stat().st_mtime))
        for path in saved[:-RECORDS_KEPT]:
            path.unlink()
        info.update(best_elo=elo, best_elo_games=record["games"], best_elo_positions=record["positions"])

    play = None

    def save():
        if play is not None:
            with play.lock:
                cursor["play"] = dict(play.state)
        cursor["rank"] = {"side": side_rank.state(), "value": value_pick.state()}
        atomic_checkpoint(checkpoint, {"model": model.state_dict(), "trunk_optimizer": trunk_optimizer.state_dict(),
                                       "side_optimizer": side_optimizer.state_dict(), "cursor": cursor.copy(),
                                       "setup": setup})
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})

    def side_step(rows, trunk_grad):
        parents, children, groups, probability = to_device(rows, device)
        loss, q, predicted, target, bce = side_loss(model, parents, children, groups, probability,
                                                    pair_weight=setup["pair_weight"], trunk_grad=trunk_grad)
        with torch.no_grad():
            add("side_bce", bce, len(q))
            add("side_pair_mae", (predicted - target).abs().mean() if len(predicted) else 0.0, len(predicted))
            better = target > 0
            add("side_pair_order_accuracy", ((predicted > 0) & better).float().sum() / better.sum().clamp_min(1),
                int(better.sum()))
            add("side_loss", loss, len(rows["parents"]))
            add("side_moves_per_position", len(q) / max(len(rows["parents"]), 1), len(rows["parents"]))
        if share:  # Push the best move into the side net's top 1 / 2 / 4 / 8, about ``share`` of the loss.
            hinge, hits = rank_hinge(q, probability, groups, len(parents))
            weight = side_rank(loss.detach(), hinge.detach())
            with torch.no_grad():
                add("side_rank_hinge", hinge, len(parents))
                add("side_rank_weight", weight)
                add("side_rank_share", weight * hinge / (loss + weight * hinge).clamp_min(1e-12), len(parents))
                for k, hit in hits.items():
                    add(f"side_top{k}", hit, len(parents))
            loss = loss + weight * hinge
        return loss

    def pair_step(rows, rng, extra=None):
        boards, values = draw_pairs(rows, rng)
        dataset = len(boards)
        if extra is not None and len(extra[0]):
            boards, values = np.concatenate([boards, extra[0]]), np.concatenate([values, extra[1]])
        if not len(boards):
            return None
        board = torch.from_numpy(boards).to(device, non_blocking=True)
        probability = torch.from_numpy(values).to(device, non_blocking=True)
        loss, value, predicted, target, entropy = pair_loss(
            model, board, probability, score_weight=0.5, pair_weight=setup["pair_weight"],
            balance_weight=pretrain.get("balance_weight") or 0.0)
        with torch.no_grad():
            add("train_loss", loss, len(values) // 2)
            add("bin_cross_entropy", entropy, len(values) // 2)
            add("pair_mae", (predicted - target).abs().mean(), len(values) // 2)
            better = target > 0
            add("pair_order_accuracy", ((predicted > 0) & better).float().sum() / better.sum().clamp_min(1),
                int(better.sum()))
        if pick_share and len(boards) > dataset:  # The value net picking Stockfish's best of its 5, game decisions.
            decisions = torch.from_numpy(extra[2]).to(device, non_blocking=True)
            hinge, picked = pick_hinge(value[dataset:], probability[dataset:], decisions, int(extra[2][-1]) + 1)
            weight = value_pick(loss.detach(), hinge.detach())
            with torch.no_grad():
                add("value_pick_hinge", hinge, int(extra[2][-1]) + 1)
                add("value_pick_weight", weight)
                add("value_pick_share", weight * hinge / (loss + weight * hinge).clamp_min(1e-12))
                add("value_pick_best", picked, int(extra[2][-1]) + 1)
            loss = loss + weight * hinge
        return loss

    update_lr()
    model.train(joint())
    stream = None
    try:
        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            library = Path(stack.enter_context(TemporaryDirectory())) / "expert_pairs.so"
            compile_generator(library, Path(__file__).with_name("expert_pairs.c"))
            encoder = MoveListEncoder(library)
            held_moves = move_holdout(holdout[:2], encoder)
            monitor.update(measure(held_moves), event=True)
            stream = ShardStream(paths, encoder, setup["seed"], cursor, depth=STREAM_DEPTH, prefetch=STREAM_PREFETCH,
                                  row_groups=STREAM_ROW_GROUPS)  # A new phase continues it.
            last_sync = time.monotonic()

            def start_play():
                factory = lambda: TopExpertsWithMoves()
                started = SidePlay(factory, MoveListEncoder(library), args.output / play_folder, games=playing["games"],
                                   label_workers=playing["label_workers"], opponent_workers=playing["opponent_workers"],
                                   movetime=playing["movetime"], side_top=playing["side_top"],
                                   value_top=playing["value_top"], opponents=playing["opponents"],
                                   elo_k=playing["elo_k"], replay=playing["replay"], capacity=playing["capacity"],
                                   seed=setup["seed"] + cursor["step"], state=cursor.get("play"))
                started.sync(model)
                stack.callback(started.close)
                monitor.update({"play_started_at": cursor["positions"]}, event=True)
                return started.start()
            while cursor["positions"] < setup["position_budget"] and not stopped.is_set():
                (pass_index, shard, chunk, chunks, name), bundle, _ = stream.next()
                monitor.update({"active_file": name, "shard_chunk": f"{chunk + 1}/{chunks}"})
                rng = np.random.default_rng([setup["seed"], pass_index, shard, chunk])
                rows = len(bundle["parents"])
                while cursor["offset"] < rows and not stopped.is_set():
                    together = joint()
                    if play is None and playing and together and cursor["positions"] >= playing["from"]:
                        play = start_play()
                    if play is not None and time.monotonic() - last_sync >= PLAY_SYNC_SECONDS:
                        play.sync(model)
                        last_sync = time.monotonic()
                    if together != model.training:
                        model.train(together)
                        monitor.update({"phase": "joint" if together else "frozen"}, event=True)
                    step = setup["side_batch"] * (2 if together else 1)
                    count = min(step, rows - cursor["offset"], setup["position_budget"] - cursor["positions"])
                    if count <= 0:
                        break
                    part = take_rows(bundle, cursor["offset"], cursor["offset"] + count)
                    trunk_optimizer.zero_grad(set_to_none=True)
                    side_optimizer.zero_grad(set_to_none=True)
                    if together:  # Half child pairs for the expert network, half all moves for the side net.
                        half = count // 2
                        extra = play.take(int(playing["share"] * half)) if play is not None else []
                        loss = side_step(join_side_rows(take_rows(part, half, count), extra), trunk_grad=True)
                        pairs = pair_step(take_rows(part, 0, half), rng, game_pairs(extra) if extra else None)
                        if pairs is not None:
                            loss = loss + pairs
                    else:
                        loss = side_step(part, trunk_grad=False)
                    loss.backward()
                    side_optimizer.step()
                    if together:
                        trunk_optimizer.step()
                    cursor.update(positions=cursor["positions"] + count, offset=cursor["offset"] + count,
                                  step=cursor["step"] + 1)
                    update_lr()
                    now = time.monotonic()
                    if cursor["step"] == 1 or now - last_report >= 3:
                        report()
                        last_report = now
                    if now - last_eval >= args.eval_seconds:
                        monitor.update(measure(held_moves, trunk=joint()))
                        last_eval = now
                    if now - last_save >= CHECKPOINT_SECONDS:
                        save()
                        last_save = now
                if cursor["offset"] >= rows:
                    following = (pass_index, shard, chunk + 1) if chunk + 1 < chunks else \
                        (pass_index, shard + 1, 0) if shard + 1 < len(paths) else (pass_index + 1, 0, 0)
                    cursor.update(pass_index=following[0], shard=following[1], chunk=following[2], offset=0)
            status = "interrupted" if stopped.is_set() else "completed"
            report()
            monitor.update(measure(held_moves))
            report(status)
            save()
            return status
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
    finally:
        if stream is not None:
            stream.close()
