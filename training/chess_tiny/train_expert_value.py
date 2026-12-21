"""Train the gated 64-expert value system on best-move vs other-move differences.

Signs. V(x) is the side-to-move win score of board x and p(m) the dataset win
probability of move m for the mover. After m the opponent is to move, so the
mover's value of m is 1 - V(child m). For each position, with b its best move
and o one other move drawn uniformly from the rest:

    predicted difference  (1 - V(b)) - (1 - V(o)) = V(o) - V(b)    target  p(b) - p(o)  (>= 0)
    child scores          V(b), V(o)                               targets 1 - p(b), 1 - p(o)

loss = MSE(difference) + score_weight * MSE(scores). The scores pin down the
level that differences alone leave free. The residual-bin model (``--model
residual-bins``) instead scores each child with a two-hot cross-entropy over its
32 win-probability bins: loss = pair_weight * MSE(difference) + cross-entropy.

Held-out positions are scored on every move, the way the single-move engine
plays: the chosen move is the one with the highest 1 - V(child).
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
import ctypes.util
import json
import os
from pathlib import Path
import queue
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .expert_value import ARCHITECTURE, BINS_ARCHITECTURE, MODELS, TOP3_ARCHITECTURE, pair_loss
from .king_capture import compile_generator
from .monitor import Monitor, write_json
from .permissive_policy import cosine_auxiliary_lr
from .selfplay import stopping_signals
from .train import atomic_checkpoint, trim_history


# Arrow's default pool (mimalloc) keeps most of each ~0.8 GB shard read after the table is gone, and the
# retained memory creeps up shard by shard; the system pool hands it back with ``release_memory``.
pa.set_memory_pool(pa.system_memory_pool())
_LIBC = ct.CDLL(ctypes.util.find_library("c") or "libc.so.6")

HOLDOUT_SHARDS = 8
HOLDOUT_POSITIONS = 1000
CHUNK_POSITIONS = 16384
CHECKPOINT_SECONDS = 300
COLUMNS = ["fen", "moves", "p_win"]


def release_memory():
    """Return freed heap memory to the system: Arrow's pool, then glibc's free lists."""
    pa.default_memory_pool().release_unused()
    try:
        _LIBC.malloc_trim(0)
    except AttributeError:  # Not glibc.
        pass


def string_buffers(array):
    """Bytes and int64 offsets of a string array, as the C encoder reads them."""
    array = array.cast(pa.large_string())
    _, offsets, data = array.buffers()
    offsets = np.frombuffer(offsets, dtype=np.int64, count=len(array) + 1, offset=8 * array.offset)
    data = np.frombuffer(data, dtype=np.uint8) if data is not None else np.zeros(1, dtype=np.uint8)
    return data, np.ascontiguousarray(offsets)


class ChildEncoder:
    """Encode child boards of a batch of (fen, moves, p_win) rows in one C call."""

    def __init__(self, library):
        self.encode = ct.CDLL(str(library)).expert_move_children
        self.encode.argtypes = [ct.c_void_p] * 6 + [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_int]
        self.encode.restype = ct.c_int

    def __call__(self, table, draws=None):
        """(boards, mover win probabilities, row of each child); with draws, best and one other per row."""
        fen = table.column("fen").combine_chunks()
        moves = table.column("moves").combine_chunks()
        scores = table.column("p_win").combine_chunks()
        if not np.array_equal(moves.offsets.to_numpy(), scores.offsets.to_numpy()):
            raise ValueError("Every move needs exactly one p_win score.")
        fen_data, fen_offsets = string_buffers(fen)
        first = moves.offsets[0].as_py()
        move_offsets = (moves.offsets.to_numpy() - first).astype(np.int64)
        uci_data, uci_offsets = string_buffers(moves.flatten())
        probability = np.ascontiguousarray(scores.flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
        rows = len(table)
        capacity = 2 * rows if draws is not None else int(move_offsets[-1])
        boards = np.empty((max(capacity, 1), 65), dtype=np.uint8)
        values = np.empty(max(capacity, 1), dtype=np.float32)
        groups = np.empty(max(capacity, 1), dtype=np.int32)
        if draws is not None:
            draws = np.ascontiguousarray(draws, dtype=np.float64)
        count = self.encode(fen_data.ctypes.data, fen_offsets.ctypes.data, uci_data.ctypes.data,
                            uci_offsets.ctypes.data, move_offsets.ctypes.data, probability.ctypes.data, rows,
                            None if draws is None else draws.ctypes.data, boards.ctypes.data, values.ctypes.data,
                            groups.ctypes.data, capacity)
        if count < 0:
            raise ValueError(f"Invalid dataset row: {table.slice(-count - 1, 1).to_pylist()[0]}")
        return boards[:count], values[:count], groups[:count]


class ShardStream:
    """Background thread yielding encoded training chunks from a cursor onward.

    Shards come in a seeded random order per data pass and rows in a seeded
    shuffle per shard. The next shard is read while the current one encodes.
    Each item is ((pass, shard, chunk), boards, values).

    ``row_groups=True`` reads one parquet row group at a time (a fifth of a shard) and shuffles within
    it, never holding a whole decoded shard: for memory-tight runs over shards whose rows are already
    shuffled. Chunks are then numbered across the shard's row groups.
    """

    def __init__(self, paths, encoder, seed, cursor, chunk=CHUNK_POSITIONS, depth=4, prefetch=True,
                 row_groups=False):
        self.paths, self.encoder, self.seed, self.chunk = paths, encoder, seed, chunk
        self.prefetch = prefetch  # False holds one decoded shard at a time and waits for each read.
        self.row_groups = row_groups
        self.items = queue.Queue(maxsize=depth)
        self.stopped = threading.Event()
        self.error = None
        start = (cursor["pass_index"], cursor["shard"], cursor["chunk"])
        self.thread = threading.Thread(target=self.run, args=(start,), daemon=True)
        self.thread.start()

    def order(self, pass_index):
        seed = [self.seed, pass_index] if pass_index else self.seed
        return np.random.default_rng(seed).permutation(len(self.paths))

    def put(self, item):
        while not self.stopped.is_set():
            try:
                self.items.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False

    def group_parts(self, path, name, pass_index, start):
        """(chunk, chunks, rows) of one shard read a row group at a time, from chunk ``start`` on."""
        with pq.ParquetFile(path) as parquet:
            sizes = [parquet.metadata.row_group(g).num_rows for g in range(parquet.metadata.num_row_groups)]
            counts = [(size + self.chunk - 1) // self.chunk for size in sizes]
            chunks, first = sum(counts), 0
            for group, (size, count) in enumerate(zip(sizes, counts)):
                if first + count > start:
                    table = parquet.read_row_group(group, columns=COLUMNS)
                    rows = np.random.default_rng([self.seed, name, pass_index, group]).permutation(size)
                    for index in range(max(start - first, 0), count):
                        yield first + index, chunks, table.take(rows[index * self.chunk:(index + 1) * self.chunk])
                    table = None
                    release_memory()
                first += count

    def run(self, start):
        if self.row_groups:
            return self.run_groups(start)
        try:
            pass_index, shard, chunk = start
            with ThreadPoolExecutor(max_workers=1) as reader:
                while not self.stopped.is_set():
                    order = self.order(pass_index)
                    read = lambda index: pq.read_table(self.paths[int(order[index])], columns=COLUMNS)
                    pending = reader.submit(read, shard)
                    while shard < len(order) and not self.stopped.is_set():
                        table = pending.result()
                        if shard + 1 < len(order) and self.prefetch:
                            pending = reader.submit(read, shard + 1)
                        name = int(order[shard])
                        rows = np.random.default_rng([self.seed, name, pass_index]).permutation(len(table))
                        chunks = (len(rows) + self.chunk - 1) // self.chunk
                        for index in range(chunk, chunks):
                            part = table.take(rows[index * self.chunk:(index + 1) * self.chunk])
                            draws = np.random.default_rng([self.seed, name, pass_index, index]).random(len(part))
                            boards, values, _ = self.encoder(part, draws)
                            if not self.put(((pass_index, shard, index, chunks, self.paths[name].name), boards, values)):
                                return
                        table = part = None
                        release_memory()  # A shard read peaks near 1 GB; hand it back before the next.
                        shard, chunk = shard + 1, 0
                        if not self.prefetch and shard < len(order):
                            pending = reader.submit(read, shard)
                    pass_index, shard = pass_index + 1, 0
        except Exception as error:  # Reported to the trainer on its next read.
            self.error = error
            self.put(None)

    def run_groups(self, start):
        try:
            pass_index, shard, chunk = start
            while not self.stopped.is_set():
                order = self.order(pass_index)
                while shard < len(order) and not self.stopped.is_set():
                    name = int(order[shard])
                    for index, chunks, part in self.group_parts(self.paths[name], name, pass_index, chunk):
                        draws = np.random.default_rng([self.seed, name, pass_index, index]).random(len(part))
                        boards, values, _ = self.encoder(part, draws)
                        part = None
                        if not self.put(((pass_index, shard, index, chunks, self.paths[name].name), boards, values)):
                            return
                    shard, chunk = shard + 1, 0
                pass_index, shard = pass_index + 1, 0
        except Exception as error:  # Reported to the trainer on its next read.
            self.error = error
            self.put(None)

    def next(self):
        item = self.items.get()
        if item is None:
            raise RuntimeError(f"Data stream failed: {self.error}") from self.error
        return item

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=30)


def holdout_set(paths, encoder, positions=HOLDOUT_POSITIONS):
    """Every scored child of the first ``positions`` rows of each held-out shard."""
    parts, rows = [], 0
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            batch = next(parquet.iter_batches(batch_size=positions, columns=COLUMNS))
        boards, values, groups = encoder(pa.Table.from_batches([batch]))
        parts.append((boards, values, groups + rows))  # Row numbers stay unique across shards.
        rows += len(batch)
    return tuple(np.concatenate(values) for values in zip(*parts, strict=True))


@torch.no_grad()
def evaluate(value_fn, data, score_weight, rows=8192):
    """Engine-style move choice, difference and score errors over every held-out move."""
    boards, probability, groups = data
    if not len(boards):
        return {}
    value = torch.cat([value_fn(boards[start:start + rows]).float().cpu()
                       for start in range(0, len(boards), rows)]).numpy().astype(np.float64)
    return evaluate_values(value, probability, groups, score_weight)


def evaluate_values(value, probability, groups, score_weight):
    """``evaluate`` from child values V already computed (a move's value is 1 - V); groups contiguous."""
    if not len(value):
        return {}
    move_value = 1 - value
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    sizes = np.diff(np.r_[starts, len(groups)])
    best = np.maximum.reduceat(probability, starts)
    order = np.lexsort((-move_value, groups))
    picked = order[starts]  # Groups are contiguous and ascending, so sorted starts line up.
    regret = best - probability[picked]
    # Each move against its position's best move: predicted vs target difference.
    best_row = starts + np.array([np.flatnonzero(probability[s:s + n] == b)[0]
                                  for s, n, b in zip(starts, sizes, best, strict=True)])
    owner = np.repeat(np.arange(len(starts)), sizes)
    others = np.arange(len(groups)) != best_row[owner]
    predicted = (move_value[best_row[owner]] - move_value)[others]
    target = (best[owner] - probability)[others]
    score_error = value - (1 - probability)
    multi = sizes > 1
    # Rank of the first best move in each position's order by predicted value: best move in the top k.
    rank = np.arange(len(groups)) - starts[owner]
    is_best = probability[order] >= best[owner] - 1e-6
    first = np.minimum.reduceat(np.where(is_best, rank, len(groups)), starts)
    return {"loss": float(np.square(predicted - target).mean() + score_weight * np.square(score_error).mean()),
            "best_move": float((regret[multi] <= 1e-6).mean()), "regret": float(regret[multi].mean()),
            "pair_mae": float(np.abs(predicted - target).mean()),
            "pair_order_accuracy": float(((predicted > 0) == (target > 0))[target > 0].mean()),
            "score_mae": float(np.abs(score_error).mean()), "positions": int(multi.sum()),
            **{f"top{k}": float((first[multi] < k).mean()) for k in (2, 4, 8)}}


@torch.no_grad()
def gate_usage(model, boards, device, rows=8192):
    """Mean gate weight per expert, and the effective number of experts in use."""
    weights = torch.cat([model.mixture(torch.from_numpy(boards[start:start + rows]).to(device))[0].cpu()
                         for start in range(0, len(boards), rows)])
    usage = weights.mean(dim=0)
    overall = torch.exp(-(usage * usage.clamp_min(1e-12).log()).sum()).item()
    per_board = torch.exp(-(weights * weights.clamp_min(1e-12).log()).sum(dim=1)).mean().item()
    result = {"effective_experts": overall, "experts_per_board": per_board, "expert_usage": usage.tolist()}
    if hasattr(model, "active"):  # Sparse gate: each expert's share of the chosen slots.
        result["expert_load"] = ((weights > 0).float().mean(dim=0) / model.active).tolist()
    return result


def reference_values(source, rules, device):
    """Value function of the baseline on every chart: an expert-system checkpoint file, or a material-cluster run."""
    if Path(source).is_file():
        saved = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
        model = MODELS[saved["setup"].get("model_architecture", saved["setup"]["architecture"])]()
        model.load_state_dict(saved["model"])
        model.to(device).requires_grad_(False).eval()
        return lambda boards: model.values(torch.from_numpy(np.ascontiguousarray(boards)).to(device)), model

    from .cluster_engine import ClusterEnsemble
    from .train_cluster_system import Router, load_system

    ensemble = ClusterEnsemble(source, rules)
    system = load_system(ensemble, source)[0].to(device).requires_grad_(False)
    router = Router(ensemble)

    def values(boards):
        routing = router(boards)
        tensors = [torch.from_numpy(np.ascontiguousarray(array)).to(device) for array in (boards, *routing)]
        return system.values(*tensors)

    return values, system


def number_of(checkpoint):
    """A short name for a baseline checkpoint: its weight count."""
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    count = sum(tensor.numel() for tensor in saved["model"].values())
    return f"{count / 1e6:.0f}M-weight" if count >= 1e6 else f"{count / 1e3:.0f}K-weight"


def train_expert_value(args):
    if min(args.lr, args.batch_size, args.positions) <= 0 or not 0 < args.terminal_lr <= args.lr:
        raise ValueError("Use positive rates (terminal at most initial), batch size, and position budget.")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    manifest = json.loads((args.data / "download-manifest.json").read_text())
    paths = [args.data / shard["name"] for shard in manifest["shards"]]
    held = min(HOLDOUT_SHARDS, len(paths) - 1)
    holdout, paths = paths[len(paths) - held:], paths[:len(paths) - held]
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "last.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Use --resume with an existing checkpoint or choose a fresh output directory.")

    architecture = {"gated-experts": ARCHITECTURE, "residual-bins": BINS_ARCHITECTURE,
                    "residual-top3": TOP3_ARCHITECTURE}[getattr(args, "model", "gated-experts")]
    if args.resume:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        architecture = saved["setup"]["architecture"]
    model = MODELS[architecture]()
    if args.resume:
        model.load_state_dict(saved["model"])
        setup, cursor = saved["setup"], saved["cursor"]
        for key in ("seed", "batch_size", "dataset"):
            if setup[key] != {"seed": args.seed, "batch_size": args.batch_size, "dataset": str(args.data)}[key]:
                raise ValueError(f"Checkpoint {key} does not match this run.")
        setup.update(position_budget=args.positions, lr=args.lr, terminal_lr=args.terminal_lr)
        if getattr(args, "nudge", None) is not None:
            setup["nudge"] = args.nudge
        if getattr(args, "nudge_rate", None) is not None:
            setup["nudge_rate"] = args.nudge_rate
        for key in ("wake_rate", "wake_share"):
            if getattr(args, key, None) is not None and key in setup:
                setup[key] = getattr(args, key)
        for key in ("bias_until", "weak_ratio", "bias_fade"):
            if getattr(args, key, None) is not None and "bias_rate" in setup:
                setup[key] = getattr(args, key)
    else:
        setup = {"architecture": architecture, "dataset": str(args.data), "seed": args.seed,
                 "batch_size": args.batch_size, "lr": args.lr, "terminal_lr": args.terminal_lr,
                 "lr_schedule": "cosine", "position_budget": args.positions, "score_weight": args.score_weight,
                 "experts": model.experts, "width": model.width,
                 **({"encodings": model.experts + 1} if architecture == ARCHITECTURE else
                    {"embedding": model.embedding, "layers": model.layers, "bins": len(model.centers),
                     "pair_weight": getattr(args, "pair_weight", 10.0),
                     "balance_weight": getattr(args, "balance_weight", 0.0),
                     "nudge": getattr(args, "nudge", None) or 0.0,
                     "nudge_rate": getattr(args, "nudge_rate", None) or 0.01, "mirrored": True,
                     **({"active": model.active,
                         "wake_rate": model.wake_rate if getattr(args, "wake_rate", None) is None else args.wake_rate,
                         "wake_share": model.wake_share if getattr(args, "wake_share", None) is None else args.wake_share,
                         "bias_rate": model.bias_rate, "balancing": "route bias (DeepSeek-V3) + Switch load term",
                         **{key: getattr(args, key) for key in ("bias_until", "weak_ratio", "bias_fade")
                            if getattr(args, key, None) is not None}}
                        if architecture == TOP3_ARCHITECTURE else {})}),
                 "parameters": sum(p.numel() for p in model.parameters()),
                 "holdout_shards": [path.name for path in holdout],
                 "reference": str(args.reference) if args.reference else None,
                 "reference_label": (None if not args.reference else "30 material clusters" if Path(args.reference).is_dir()
                                     else f"{number_of(args.reference)} expert system")}
        cursor = dict(pass_index=0, shard=0, chunk=0, offset=0, positions=0, step=0)
    if architecture != ARCHITECTURE:
        model.nudge, model.nudge_rate = setup.get("nudge", 0.0), setup.get("nudge_rate", 0.01)
    if architecture == TOP3_ARCHITECTURE:
        model.wake_rate, model.wake_share = setup["wake_rate"], setup["wake_share"]
        model.bias_rate = setup.get("bias_rate", model.bias_rate)
        model.weak_ratio = setup.get("weak_ratio", model.weak_ratio)

    def free_routing(start, count):
        """Top-3 model, before the batch of positions (start, start + count]: balancing until ``bias_until``
        positions, then free routing above the floor, the bias fading linearly to zero over the next
        ``bias_fade`` positions (a chain of per-batch factors, so the fade resumes from the checkpointed bias)."""
        if architecture != TOP3_ARCHITECTURE:
            return
        until, fade = setup.get("bias_until", float("inf")), setup.get("bias_fade", 0)
        model.bias_free = start >= until
        left = lambda at: max(0.0, 1 - (at - until) / fade) if fade else 1.0
        before = left(start)
        model.bias_decay = 1 - left(start + count) / before if model.bias_free and before > 0 else 0.0
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])
    setup["device"] = str(device)
    write_json(args.output / "config.json", setup)

    def update_lr():
        optimizer.param_groups[0]["lr"] = cosine_auxiliary_lr(args.lr, cursor["positions"], args.positions,
                                                              args.terminal_lr)

    monitor = Monitor(args.output)
    monitor.update({"status": "loading", "pid": os.getpid(), "positions_trained": cursor["positions"],
                    "global_step": cursor["step"]})
    totals = torch.zeros(6, device=device)
    measured = 0
    initial = cursor["positions"]
    started = last_report = last_save = last_eval = time.monotonic()
    recent = [(started, cursor["positions"])]

    def model_values(boards):
        return model.values(torch.from_numpy(np.ascontiguousarray(boards)).to(device))

    def measure(held_out):
        model.eval()
        result = {f"holdout_{key}": value for key, value in evaluate(model_values, held_out, args.score_weight).items()}
        result.update(gate_usage(model, held_out[0], device))
        model.train()
        release_memory()
        return result

    def report(status="training"):
        nonlocal measured
        now = time.monotonic()
        recent.append((now, cursor["positions"]))
        while len(recent) > 2 and now - recent[1][0] >= 120:
            recent.pop(0)
        info = {"status": status, "positions_trained": cursor["positions"], "global_step": cursor["step"],
                "effective_lr": optimizer.param_groups[0]["lr"], "data_pass": cursor["pass_index"] + 1,
                "positions_per_second": (cursor["positions"] - initial) / max(now - started, 1e-6),
                "recent_positions_per_second": (recent[-1][1] - recent[0][1]) / max(recent[-1][0] - recent[0][0], 1e-6)}
        if measured:
            loss, pair_mae, ordered, ordered_count, score_mae, entropy = totals.tolist()
            info.update(train_loss=loss / measured, pair_mae=pair_mae / measured,
                        pair_order_accuracy=ordered / max(ordered_count, 1), score_mae=score_mae / (2 * measured))
            if architecture == TOP3_ARCHITECTURE:
                bias = model.route_bias
                # A shift shared by every expert changes no choice; the spread is what steers.
                info.update(route_free=model.bias_free, route_bias_max=bias.abs().max().item(),
                            route_bias_spread=(bias.max() - bias.min()).item())
            if architecture != ARCHITECTURE:
                info["bin_cross_entropy"] = entropy / measured
            totals.zero_()
        monitor.update(info, event=bool(measured))
        measured = 0

    def save():
        atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "cursor": cursor.copy(), "setup": setup})
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})

    update_lr()
    free_routing(cursor["positions"], 0)
    stream = None
    try:
        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            library = Path(stack.enter_context(TemporaryDirectory())) / "expert_pairs.so"
            compile_generator(library, Path(__file__).with_name("expert_pairs.c"))
            encoder = ChildEncoder(library)
            held_out = holdout_set(holdout[:2], encoder)
            if args.reference and not args.resume:
                values, reference = reference_values(args.reference, args.reference_rules, device)
                base = evaluate(values, held_out, args.score_weight)
                setup["reference_holdout"] = base
                write_json(args.output / "config.json", setup)
                del reference, values
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            base = setup.get("reference_holdout") or {}
            monitor.update({**{f"base_holdout_{key}": value for key, value in base.items()}})
            monitor.update(measure(held_out), event=True)
            stream = ShardStream(paths, encoder, args.seed, cursor)
            while cursor["positions"] < args.positions and not stopped.is_set():
                (pass_index, shard, chunk, chunks, name), boards, values = stream.next()
                monitor.update({"active_file": name, "shard_chunk": f"{chunk + 1}/{chunks}"})
                pairs = len(values) // 2
                for start in range(cursor["offset"], pairs, args.batch_size):
                    count = min(args.batch_size, pairs - start, args.positions - cursor["positions"])
                    if stopped.is_set() or count <= 0:
                        break
                    rows = slice(2 * start, 2 * (start + count))
                    board = torch.from_numpy(boards[rows]).to(device, non_blocking=True)
                    probability = torch.from_numpy(values[rows]).to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    free_routing(cursor["positions"], count)
                    loss, value, predicted, target, entropy = pair_loss(
                        model, board, probability, score_weight=setup["score_weight"],
                        pair_weight=setup.get("pair_weight", 1.0),
                        balance_weight=setup.get("balance_weight", 0.0))
                    loss.backward()
                    optimizer.step()
                    with torch.no_grad():
                        better = target > 0
                        totals.add_(torch.stack((loss.detach() * count, (predicted - target).abs().sum(),
                                                 ((predicted > 0) & better).sum(), better.sum(),
                                                 (value - (1 - probability)).abs().sum(),
                                                 (entropy if entropy is not None else loss).detach() * count)))
                    measured += count
                    cursor.update(positions=cursor["positions"] + count, offset=start + count,
                                  step=cursor["step"] + 1)
                    update_lr()
                    now = time.monotonic()
                    if cursor["step"] == 1 or now - last_report >= 3:
                        report()
                        last_report = now
                    if now - last_eval >= args.eval_seconds:
                        monitor.update(measure(held_out))
                        last_eval = now
                    if now - last_save >= CHECKPOINT_SECONDS:
                        save()
                        last_save = now
                if cursor["offset"] >= pairs:
                    # Next chunk, or the first chunk of the next shard or pass.
                    following = (pass_index, shard, chunk + 1) if chunk + 1 < chunks else \
                        (pass_index, shard + 1, 0) if shard + 1 < len(paths) else (pass_index + 1, 0, 0)
                    cursor.update(pass_index=following[0], shard=following[1], chunk=following[2], offset=0)
            status = "interrupted" if stopped.is_set() else "completed"
            if measured:
                report()
            monitor.update(measure(held_out))
            report(status)
            save()
            return status
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
    finally:
        if stream is not None:
            stream.close()
