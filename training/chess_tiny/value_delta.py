"""Learn position values from before/after move-score differences."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import ctypes as ct
from functools import partial
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import time

import chess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch import nn
from torch.nn import functional as F

from .king_capture import Board, MAX_MOVES, compile_generator
from .monitor import Monitor, write_json
from .permissive_policy import BoardBlock, PolicyBoard
from .selfplay import stopping_signals
from .train import atomic_checkpoint, trim_history
from .train_chessbench import ordered_batches


ARCHITECTURE = "move-value-delta128"
SIGNED_ARCHITECTURE = "move-value-delta64-gated"
SHARED_ARCHITECTURE = "move-value-delta64-shared"
SCALAR_ARCHITECTURE = "move-value-delta64-scalar"
PIECE_ARCHITECTURE = "move-value-delta128-pieces"
PIECE_NORM_ARCHITECTURE = "move-value-delta128-pieces-layernorm"
PIECE_BINNED_ARCHITECTURE = "move-value-delta128-pieces-binned"
PIECE_RANGES = tuple((high - 2, high) for high in range(32, 3, -2))
WIDTH = 128
VALUE_BINS = 20
PIECE_VALUE_BINS = 10
SIGNED_VALUE_BINS = 16
SIGNED_BLOCKS = 5
DELTA_STEPS = 20
POSITIONS_PER_CHUNK = 2048
CHECKPOINT_SECONDS = 300


class DeltaValueEvaluator(nn.Module):
    def __init__(self, bins):
        super().__init__()
        if bins:
            self.register_buffer("value_centers", torch.linspace(0, 1, bins))

    def project(self, logits):
        return logits.softmax(dim=1) @ self.value_centers

    def training_values(self, positions):
        return self(positions)

    def pair_values(self, before, after):
        return self.training_values(torch.cat((before, after))).chunk(2)

    def move_delta(self, before, after):
        before_scores, after_scores = self.pair_values(before, after)
        return 1 - after_scores - before_scores


class BoardValue128(DeltaValueEvaluator):
    width = WIDTH

    def __init__(self, bins):
        super().__init__(bins)
        self.embeddings = nn.Parameter(torch.empty(2, 64, 16, WIDTH))
        nn.init.normal_(self.embeddings, std=0.02)
        self.register_buffer("square_offsets", 16 * torch.arange(64), persistent=False)

    def encode(self, positions):
        base = self.embeddings
        # Native tokens 13–15 add an embedding to empty, white rook, or black rook.
        special = base[:, :, 13:] + base[:, :, [0, 4, 10]]
        table = torch.cat((base[:, :, :13], special), dim=2).flatten(0, 2)
        indices = positions[:, :64].long() + self.square_offsets + 1024 * positions[:, 64:].long()
        return F.embedding(indices, table).sum(dim=1)


class ValueEvaluator(BoardValue128):
    architecture = ARCHITECTURE

    def __init__(self):
        super().__init__(VALUE_BINS)
        self.network = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, VALUE_BINS))

    def forward(self, positions):
        return self.project(self.network(self.encode(positions)))


class PieceValueEvaluator(BoardValue128):
    architecture = PIECE_ARCHITECTURE
    use_layer_norm = False
    value_bins = 0

    def __init__(self):
        super().__init__(self.value_bins)
        self.normalization = nn.LayerNorm(WIDTH) if self.use_layer_norm else nn.Identity()
        self.network = nn.Linear(WIDTH, self.value_bins or 1)

    def forward(self, positions):
        logits = self.network(self.normalization(self.encode(positions)))
        if self.value_bins:
            return self.project(logits)
        return logits.squeeze(-1).sigmoid()


class NormalizedPieceValueEvaluator(PieceValueEvaluator):
    architecture = PIECE_NORM_ARCHITECTURE
    use_layer_norm = True


class BinnedPieceValueEvaluator(NormalizedPieceValueEvaluator):
    architecture = PIECE_BINNED_ARCHITECTURE
    value_bins = PIECE_VALUE_BINS


class GatedSignedBoardBlock(PolicyBoard):
    def __init__(self, *, own_encoding):
        super().__init__(learn_encoding=own_encoding)
        self.compress = nn.Linear(64, 16)
        self.expand = nn.Linear(16, 64)
        self.gate = nn.Linear(16, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.1)

    def forward(self, hidden, board):
        bottleneck = F.silu(self.compress(hidden))
        return hidden + self.expand(bottleneck) + self.gate(bottleneck) * board


class SharedValueBoard(PolicyBoard):
    def board_input(self, tokens, turn):
        values = F.pad(self.token_logits.sigmoid(), (1, 0))
        # Empty squares are fixed at zero and have no embedding gradient.
        magnitudes = F.embedding(tokens.long(), values[:, None], padding_idx=0).squeeze(-1)
        return magnitudes * (1 - 2 * turn.float())[:, None]


class SignedValueEvaluator(DeltaValueEvaluator):
    architecture = SIGNED_ARCHITECTURE
    width = 64
    shared_board = False
    block_count = SIGNED_BLOCKS

    def __init__(self):
        super().__init__(SIGNED_VALUE_BINS)
        self.encoder = SharedValueBoard() if self.shared_board else PolicyBoard()
        self.blocks = nn.ModuleList(self.make_block() for _ in range(self.block_count))
        self.heads = nn.ModuleList(nn.Linear(64, SIGNED_VALUE_BINS) for _ in range(self.block_count))

    def make_block(self):
        return GatedSignedBoardBlock(own_encoding=not self.shared_board)

    def forward(self, positions, *, all_heads=False):
        tokens, turn = positions[:, :64], positions[:, 64]
        board = self.encoder.board_input(tokens, turn)
        hidden = board
        values = []
        for block, head in zip(self.blocks, self.heads, strict=True):
            block_board = board if self.shared_board else block.board_input(tokens, turn)
            hidden = block(hidden, block_board)
            if all_heads:
                values.append(self.project(head(hidden)))
        if all_heads:
            return torch.stack(values, dim=1)
        return self.project(self.heads[-1](hidden))

    def training_values(self, positions):
        return self(positions, all_heads=True)


class SharedSignedValueEvaluator(SignedValueEvaluator):
    architecture = SHARED_ARCHITECTURE
    shared_board = True


class ScalarSignedValueEvaluator(SharedSignedValueEvaluator):
    architecture = SCALAR_ARCHITECTURE
    block_count = 20

    def make_block(self):
        return BoardBlock()


VALUE_EVALUATORS = {model.architecture: model
                    for model in (ValueEvaluator, SignedValueEvaluator, SharedSignedValueEvaluator,
                                  ScalarSignedValueEvaluator, PieceValueEvaluator, NormalizedPieceValueEvaluator,
                                  BinnedPieceValueEvaluator)}


class SuccessorEncoder:
    """Encode a root and each generated successor with the training token layout."""

    def __init__(self, library):
        self.encode = ct.CDLL(str(library)).value_delta_successors
        self.encode.argtypes = [ct.POINTER(Board), ct.c_void_p, ct.c_int, ct.c_void_p]
        self.encode.restype = None

    def __call__(self, board, moves):
        ids = np.asarray(moves, dtype=np.uint16)
        positions = np.empty((len(ids) + 1, 65), dtype=np.uint8)
        self.encode(ct.byref(board), ids.ctypes.data, len(ids), positions.ctypes.data)
        return torch.from_numpy(positions)


def delta_loss(predicted, target):
    position = (target.clamp(-1, 1) + 1) * (DELTA_STEPS / 2)
    lower_index = position.floor()
    fraction = position - lower_index
    lower = 2 * lower_index / DELTA_STEPS - 1
    upper = (lower + 2 / DELTA_STEPS).clamp_max(1)
    return torch.lerp((predicted - lower).square(), (predicted - upper).square(), fraction).mean()


def score_loss(before, after, before_target, after_target):
    return 0.5 * (F.mse_loss(before, before_target.expand_as(before)) +
                  F.mse_loss(after, after_target.expand_as(after)))


def value_lr_at(initial, terminal, pairs, start, target):
    fraction = min(1.0, max(0.0, (pairs - start) / max(1, target - start)))
    return initial * (terminal / initial) ** fraction


class PairEncoder:
    def __init__(self, path, *, minimum_pieces=0):
        library = ct.CDLL(str(path))
        self.encode = library.value_delta_position
        pointer = ct.c_void_p
        self.encode.argtypes = [ct.c_char_p, ct.c_size_t, pointer, pointer, ct.c_int,
                                pointer, pointer, pointer, ct.POINTER(ct.c_int), ct.c_int]
        self.encode.restype = ct.c_int
        self.minimum_pieces = minimum_pieces
        self.before = np.empty((MAX_MOVES, 65), dtype=np.uint8)
        self.after = np.empty_like(self.before)
        self.targets = np.empty((MAX_MOVES, 3), dtype=np.float32)

    def append(self, before, after, targets, fen, moves=(), scores=()):
        ids, values = [], []
        for uci, value in zip(moves, scores, strict=True):
            move = chess.Move.from_uci(uci)
            if move.promotion not in (None, chess.QUEEN):
                continue
            if not 0 <= value <= 1:
                raise ValueError("ChessBench move scores must be between zero and one.")
            ids.append(64 * move.from_square + move.to_square)
            values.append(value)
        ids = np.asarray(ids, dtype=np.uint16)
        values = np.asarray(values, dtype=np.float32)
        fen_bytes = fen.encode("ascii")
        unscored = ct.c_int()
        count = self.encode(fen_bytes, len(fen_bytes), ids.ctypes.data, values.ctypes.data, len(ids),
                            self.before.ctypes.data, self.after.ctypes.data, self.targets.ctypes.data,
                            ct.byref(unscored), self.minimum_pieces)
        if count < 0:
            raise ValueError(f"Invalid FEN in score dataset: {fen}")
        before.extend(self.before[:count].tobytes())
        after.extend(self.after[:count].tobytes())
        targets.extend(self.targets[:count].tobytes())

    def chunk(self, batch, variants, seed):
        before, after, targets = bytearray(), bytearray(), bytearray()
        for row in batch.to_pylist():
            self.append(before, after, targets, row["fen"], row["moves"], row["p_win"])
        rng = np.random.default_rng(seed)
        if variants:
            for index in rng.integers(len(variants), size=len(batch) // 20):
                self.append(before, after, targets, variants[index])
        labels = np.frombuffer(targets, dtype=np.float32).reshape(-1, 3)
        order = rng.permutation(len(labels))
        return (np.frombuffer(before, dtype=np.uint8).reshape(-1, 65)[order],
                np.frombuffer(after, dtype=np.uint8).reshape(-1, 65)[order], labels[order])


def piece_count(fen):
    return sum(piece in "PNBRQKpnbrqk" for piece in fen.partition(" ")[0])


def filter_piece_rows(table, *, model_index, cache, revision):
    # A packed bitmap per model indexes the original row numbers without storing any scored data.
    if cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                if np.array_equal(saved["revision"], revision):
                    mask = np.unpackbits(saved["masks"][model_index], count=len(table))
                    return table.take(np.flatnonzero(mask))
        except (OSError, ValueError, KeyError):
            pass
    board = pc.struct_field(pc.extract_regex(table["fen"], r"^(?P<board>[^ ]+)"), 0)
    counts = pc.count_substring_regex(board, r"[PNBRQKpnbrqk]").to_numpy()
    masks = np.stack([np.packbits((counts >= max(3, low)) & (counts <= high)) for low, high in PIECE_RANGES])
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, revision=revision, masks=masks)
    temporary.replace(cache)
    return table.take(np.flatnonzero(np.unpackbits(masks[model_index], count=len(table))))


def variant_pool(directory, piece_range=None):
    if directory is None:
        return []
    manifest = json.loads((directory / "manifest.json").read_text())
    fens = []
    for shard in manifest["variants"]:
        with pa.CompressedInputStream(str(directory / "variants" / shard["fens"]), "zstd") as source:
            fens.extend(source.read(2**20).decode("ascii").splitlines()[:-1])
    if piece_range is None:
        return fens
    low, high = piece_range
    return [fen for fen in fens if max(3, low) <= piece_count(fen) <= high]


def train_piece_counts(args):
    series = args.output / "piece-count-series.json"
    if args.encoder is not None or args.resume != series.exists():
        raise ValueError("Choose a fresh output or resume an existing piece-count series without --encoder.")
    args.output.mkdir(parents=True, exist_ok=True)
    previous = json.loads(series.read_text()) if args.resume else {}
    architecture = previous.get("architecture", PIECE_ARCHITECTURE)
    if args.piece_binned or args.piece_layer_norm:
        selected = PIECE_BINNED_ARCHITECTURE if args.piece_binned else PIECE_NORM_ARCHITECTURE
        if args.resume and architecture != selected:
            raise ValueError("Choose a fresh output directory to change the piece-count model architecture.")
        architecture = selected
    index_dir = (args.piece_index_cache or Path(previous.get("index_cache", args.output / "piece-indices"))).resolve()
    index_dir.mkdir(parents=True, exist_ok=True)
    schedule = args.output / "piece-count-schedule.json"
    for index, (low, high) in enumerate(PIECE_RANGES):
        directory = args.output / f"pieces-{high:02d}-{low:02d}"
        checkpoint = (directory / "last.pt").is_file()
        settings = json.loads(schedule.read_text()).get(directory.name, {}) if schedule.exists() else {}
        stage_args = SimpleNamespace(**(vars(args) | {key: settings.get(key, getattr(args, key))
                                                      for key in ("pairs", "lr", "terminal_lr")}))
        stage_args.output, stage_args.resume = directory, checkpoint
        if checkpoint and args.resume and (directory / "progress.json").is_file():
            progress = json.loads((directory / "progress.json").read_text())
            if progress.get("status") == "completed" and progress["positions_trained"] >= stage_args.pairs:
                continue
        write_json(series, {"active": directory.name, "stage": index + 1, "total": len(PIECE_RANGES),
                            "architecture": architecture, "index_cache": str(index_dir)})
        if train(stage_args, model_index=index, index_dir=index_dir, piece_architecture=architecture) == "interrupted":
            return


def train(args, *, model_index=None, index_dir=None, piece_architecture=PIECE_ARCHITECTURE):
    if not math.isfinite(args.lr) or min(args.lr, args.batch_size, args.pairs) <= 0:
        raise ValueError("Use a positive learning rate, batch size, and pair budget.")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    manifest = json.loads((args.data / "download-manifest.json").read_text())
    paths = [args.data / shard["name"] for shard in manifest["shards"]]
    if not paths:
        raise ValueError("No input shards were listed in the download manifest.")
    piece_range = PIECE_RANGES[model_index] if model_index is not None else None
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "last.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Use --resume with an existing checkpoint or choose a fresh output directory.")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu") if args.resume else None
    architecture = {"embed128": ARCHITECTURE, "signed64": SIGNED_ARCHITECTURE,
                    "signed64-shared": SHARED_ARCHITECTURE, "signed64-scalar": SCALAR_ARCHITECTURE}.get(args.encoder)
    if piece_range is not None:
        architecture = piece_architecture
    if architecture is None:
        architecture = saved["setup"]["architecture"] if saved is not None else ARCHITECTURE
    signed = architecture in (SIGNED_ARCHITECTURE, SHARED_ARCHITECTURE, SCALAR_ARCHITECTURE)
    train_scores = architecture == SCALAR_ARCHITECTURE or piece_range is not None
    shuffle_rows = saved["setup"].get("shuffle_rows", False) if saved is not None else signed or piece_range is not None
    model = VALUE_EVALUATORS[architecture]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=True)
    setup = {"architecture": architecture, "dataset": str(args.data.resolve()), "seed": args.seed,
             "variants": str(args.variants.resolve()) if args.variants else None, "batch_size": args.batch_size,
             "lr": args.lr, "device": str(device), "pair_budget": args.pairs, "bins": len(getattr(model, "value_centers", ())),
             "delta_bins": DELTA_STEPS + 1, "checkpoint_seconds": CHECKPOINT_SECONDS, "shuffle_rows": shuffle_rows,
             "parameters": sum(parameter.numel() for parameter in model.parameters())}
    if signed:
        setup["encoder_blocks"] = len(model.blocks)
        setup["value_heads"] = len(model.heads)
        setup["shared_board"] = model.shared_board
    if architecture == SCALAR_ARCHITECTURE:
        setup.update(board_weights="scalar", score_loss_weight=0.5)
    if piece_range is not None:
        setup.update(piece_range=list(piece_range), score_loss_weight=0.5, layer_norm=model.use_layer_norm)
    cursor = dict(shard=0, chunk=0, offset=0, pairs=0, step=0, pass_index=0, pass_start=0)
    terminal_lr = args.terminal_lr
    schedule_start = 0
    if saved is not None:
        for key in ("architecture", "dataset", "seed", "variants", "batch_size"):
            if saved["setup"][key] != setup[key]:
                raise ValueError(f"Checkpoint {key} does not match this run.")
        if saved["setup"].get("piece_range") != setup.get("piece_range"):
            raise ValueError("Checkpoint piece range does not match this run.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        cursor.update(saved["cursor"])
        previous = saved["setup"]
        if terminal_lr is None:
            terminal_lr = previous.get("terminal_lr", args.lr)
        if (previous["lr"] == args.lr and previous.get("terminal_lr") == terminal_lr and
                previous["pair_budget"] == args.pairs):
            schedule_start = previous["schedule_start_pairs"]
        else:
            schedule_start = cursor["pairs"]
        trim_history(args.output / "events.jsonl", "global_step", cursor["step"])
    if terminal_lr is None:
        terminal_lr = args.lr
    if not 0 < terminal_lr <= args.lr:
        raise ValueError("Use a terminal learning rate greater than zero and at most the initial rate.")
    setup.update(terminal_lr=terminal_lr, schedule_start_pairs=schedule_start)

    def shuffled_shards():
        seed = [args.seed, cursor["pass_index"]] if cursor["pass_index"] else args.seed
        return np.random.default_rng(seed).permutation(len(paths))

    order = shuffled_shards()

    def update_lr():
        optimizer.param_groups[0]["lr"] = value_lr_at(args.lr, terminal_lr, cursor["pairs"], schedule_start, args.pairs)

    update_lr()
    write_json(args.output / "config.json", setup)
    monitor = Monitor(args.output)
    monitor.update({"status": "loading", "pid": os.getpid(), "positions_trained": cursor["pairs"]})
    totals = torch.zeros(5 if train_scores else 3, device=device)
    measured = 0
    initial_pairs = cursor["pairs"]
    started = last_report = last_save = time.monotonic()

    def report(status="training"):
        nonlocal measured
        info = {"status": status, "positions_trained": cursor["pairs"], "global_step": cursor["step"],
                "effective_lr": optimizer.param_groups[0]["lr"],
                "positions_per_second": (cursor["pairs"] - initial_pairs) / max(time.monotonic() - started, 1e-6)}
        if piece_range is not None:
            info["data_pass"] = cursor["pass_index"] + 1
        if measured:
            loss, mae, accuracy, *score_metrics = (totals / measured).tolist()
            info.update(train_loss=loss, value_delta_mae=mae, value_delta_accuracy=accuracy)
            if train_scores:
                info.update(value_score_loss=score_metrics[0], value_score_mae=score_metrics[1])
            totals.zero_()
        monitor.update(info, event=bool(measured))
        measured = 0

    def save():
        atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "cursor": cursor.copy(), "setup": setup})
        monitor.update({"checkpoint_at": monitor.state["updated_at"]})

    try:
        with ExitStack() as stack:
            stopped = stopping_signals(stack)
            folder = Path(stack.enter_context(TemporaryDirectory()))
            library = folder / "value_delta.so"
            compile_generator(library, Path(__file__).with_suffix(".c"))
            encoder = PairEncoder(library, minimum_pieces=piece_range[0] if piece_range is not None else 0)
            variants = variant_pool(args.variants, piece_range)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            while cursor["pairs"] < args.pairs and not stopped.is_set():
                if cursor["shard"] == len(order):
                    if piece_range is None:
                        break
                    if cursor["pairs"] == cursor["pass_start"]:
                        raise ValueError(f"No scored pairs match piece range {piece_range}.")
                    cursor.update(shard=0, chunk=0, offset=0, pass_index=cursor["pass_index"] + 1,
                                  pass_start=cursor["pairs"])
                    order = shuffled_shards()
                shard = int(order[cursor["shard"]])
                monitor.update({"active_file": paths[shard].name})
                pass_seed = [cursor["pass_index"]] if cursor["pass_index"] else []
                shuffle_seed = [args.seed, shard, *pass_seed] if shuffle_rows else None
                filter_rows = None
                if piece_range is not None:
                    stat = paths[shard].stat()
                    filter_rows = partial(filter_piece_rows, model_index=model_index,
                                          cache=index_dir / f"{paths[shard].name}.npz",
                                          revision=(stat.st_size, stat.st_mtime_ns))
                with closing(ordered_batches(paths[shard], POSITIONS_PER_CHUNK,
                                             cursor["chunk"] * POSITIONS_PER_CHUNK, shuffle_seed,
                                             columns=("fen", "moves", "p_win"), filter_rows=filter_rows)) as rows:
                    batches = enumerate(rows, start=cursor["chunk"])

                    def prepare(entry):
                        index, (batch, _) = entry
                        return encoder.chunk(batch, variants, [args.seed, shard, index, *pass_seed])

                    pending = pool.submit(prepare, entry) if (entry := next(batches, None)) is not None else None
                    exhausted = pending is None
                    while pending is not None and cursor["pairs"] < args.pairs and not stopped.is_set():
                        before, after, labels = pending.result()
                        pending = pool.submit(prepare, entry) if (entry := next(batches, None)) is not None else None
                        for start in range(cursor["offset"], len(labels), args.batch_size):
                            count = min(args.batch_size, len(labels) - start, args.pairs - cursor["pairs"])
                            if stopped.is_set() or not count:
                                break
                            batch = slice(start, start + count)
                            left, right, targets = (torch.from_numpy(array[batch]).to(device)
                                                    for array in (before, after, labels))
                            target, before_target, after_target = targets.unbind(dim=1)
                            optimizer.zero_grad(set_to_none=True)
                            before_score, after_score = model.pair_values(left, right)
                            predicted = 1 - after_score - before_score
                            loss = delta_loss(predicted, target[:, None] if signed else target)
                            if train_scores:
                                score_targets = (before_target[:, None], after_target[:, None]) if signed else (before_target, after_target)
                                absolute_loss = score_loss(before_score, after_score,
                                                           *score_targets)
                                loss = 0.5 * (loss + absolute_loss)
                            loss.backward()
                            optimizer.step()
                            with torch.no_grad():
                                if signed:
                                    predicted = predicted[:, -1]
                                scale = DELTA_STEPS / 2
                                correct = ((predicted * scale).round() == (target * scale).round()).sum()
                                metrics = [loss.detach() * count, (predicted - target).abs().sum(), correct]
                                if train_scores:
                                    if signed:
                                        before_score, after_score = before_score[:, -1], after_score[:, -1]
                                    absolute_error = 0.5 * ((before_score - before_target).abs().sum() +
                                                            (after_score - after_target).abs().sum())
                                    metrics.extend((absolute_loss.detach() * count, absolute_error))
                                totals.add_(torch.stack(metrics))
                            measured += count
                            cursor.update(pairs=cursor["pairs"] + count, offset=start + count, step=cursor["step"] + 1)
                            update_lr()
                            now = time.monotonic()
                            if cursor["step"] == 1 or now - last_report >= 3:
                                report()
                                last_report = now
                            if cursor["step"] == 1 or now - last_save >= CHECKPOINT_SECONDS:
                                save()
                                last_save = now
                        if cursor["offset"] == len(labels):
                            cursor.update(chunk=cursor["chunk"] + 1, offset=0)
                            exhausted = pending is None
                    if exhausted:
                        cursor.update(shard=cursor["shard"] + 1, chunk=0)
            status = "interrupted" if stopped.is_set() else "completed"
            report(status)
            save()
            return status
    except Exception as error:
        monitor.update({"status": "failed", "error": str(error)})
        raise
