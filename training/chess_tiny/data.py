"""Replay PGNs, keeping only the requested player's pre-move positions."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable

import chess
import chess.pgn
import numpy as np

from .merge import lichess_game_id


FEATURE_KEYS = ("pieces", "turn", "castling", "ep_file", "halfmove", "fullmove")
DTYPES = {
    "pieces": np.uint8, "turn": np.uint8, "castling": np.uint8,
    "ep_file": np.uint8, "halfmove": np.int32, "fullmove": np.int32,
    "from_square": np.uint8, "to_square": np.uint8, "promotion": np.uint8,
    "game_id": np.int32,
}


def encode_board(board: chess.Board) -> dict:
    """Losslessly retain all six standard FEN fields. Square order is a1..h8."""
    pieces = np.zeros(64, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        pieces[square] = piece.piece_type + (0 if piece.color == chess.WHITE else 6)
    return {
        "pieces": pieces,
        "turn": int(board.turn == chess.BLACK),
        "castling": np.array([
            board.has_kingside_castling_rights(chess.WHITE),
            board.has_queenside_castling_rights(chess.WHITE),
            board.has_kingside_castling_rights(chess.BLACK),
            board.has_queenside_castling_rights(chess.BLACK),
        ], dtype=np.uint8),
        # 0 = absent; 1..8 = a..h. Turn determines the EP target rank.
        "ep_file": 0 if board.ep_square is None else chess.square_file(board.ep_square) + 1,
        "halfmove": board.halfmove_clock,
        "fullmove": board.fullmove_number,
    }


def decode_board(features: dict) -> chess.Board:
    """Reconstruct standard FEN, including an uncapturable en passant target."""
    board = chess.Board(None)
    for square, code in enumerate(features["pieces"]):
        code = int(code)
        if code:
            board.set_piece_at(square, chess.Piece((code - 1) % 6 + 1, code <= 6))
    board.turn = int(features["turn"]) == 0
    board.castling_rights = 0
    for active, square in zip(features["castling"], (chess.H1, chess.A1, chess.H8, chess.A8)):
        if active:
            board.castling_rights |= chess.BB_SQUARES[square]
    ep_file = int(features["ep_file"])
    board.ep_square = None if not ep_file else chess.square(ep_file - 1, 5 if board.turn else 2)
    board.halfmove_clock = int(features["halfmove"])
    board.fullmove_number = int(features["fullmove"])
    return board


def game_fingerprint(game: chess.pgn.Game, moves: list[chess.Move]) -> str:
    # Replay identity also deduplicates copies with missing or different Site tags.
    content = "\n".join([
        game.headers.get("White", "").casefold(),
        game.headers.get("Black", "").casefold(),
        game.headers.get("UTCDate", game.headers.get("Date", "?")),
        game.headers.get("UTCTime", "?"),
        game.board().fen(en_passant="fen"),
        " ".join(move.uci() for move in moves),
    ])
    return sha256(content.encode()).hexdigest()


def parse_pgns(paths: Iterable[Path], output: Path, player: str = "simsim314") -> dict:
    paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
    if not paths:
        raise ValueError("Provide at least one PGN file.")
    rows = {key: [] for key in DTYPES}
    seen_ids, seen_replays = set(), set()
    summary = Counter()
    files, games = [], []
    player = player.casefold()
    for path in paths:
        counts = Counter()
        dates = []
        with path.open(encoding="utf-8-sig") as handle:
            while (game := chess.pgn.read_game(handle)) is not None:
                counts["games_read"] += 1
                dates.append(game.headers.get("Date", "?"))
                if game.errors:
                    counts["malformed_games"] += 1
                    continue
                if game.headers.get("Variant", "Standard").casefold() not in ("standard", "chess"):
                    counts["nonstandard_games"] += 1
                    continue
                white = game.headers.get("White", "").casefold() == player
                black = game.headers.get("Black", "").casefold() == player
                if not (white or black):
                    counts["other_player_games"] += 1
                    continue
                board = game.board()
                if board.chess960 or not board.is_valid():
                    counts["invalid_start_games"] += 1
                    continue
                moves = list(game.mainline_moves())
                fingerprint = game_fingerprint(game, moves)
                site = game.headers.get("Site", "?").rstrip("/")
                site_id = lichess_game_id(game.headers)
                if (site_id and site_id in seen_ids) or (not site_id and fingerprint in seen_replays):
                    counts["duplicate_games"] += 1
                    continue
                # The PGN reader checks move legality and reports errors above.
                # Reject analysis null moves, which its parser also accepts.
                if any(not move or move.drop is not None for move in moves):
                    counts["illegal_move_games"] += 1
                    continue
                seen_replays.add(fingerprint)
                if site_id:
                    seen_ids.add(site_id)
                game_id = len(games)
                games.append({"site": site, "date": game.headers.get("Date", "?"), "fingerprint": fingerprint})
                counts["unique_games"] += 1
                board = game.board()
                for move in moves:
                    is_player = white if board.turn == chess.WHITE else black
                    underpromotion = move.promotion not in (None, chess.QUEEN)
                    if underpromotion:
                        counts["underpromotion_moves"] += 1
                    if is_player and underpromotion:
                        counts["player_underpromotions_skipped"] += 1
                    elif is_player:
                        for key, value in encode_board(board).items():
                            rows[key].append(value)
                        rows["from_square"].append(move.from_square)
                        rows["to_square"].append(move.to_square)
                        rows["promotion"].append(move.promotion or 0)
                        rows["game_id"].append(game_id)
                        counts["samples"] += 1
                    else:
                        counts["opponent_moves_skipped"] += 1
                    # Always replay the actual move, including underpromotions.
                    board.push(move)
                if counts["games_read"] % 1000 == 0:
                    print(f"{path.name}: {counts['games_read']:,} games, {counts['samples']:,} samples", flush=True)
        summary.update(counts)
        files.append({"path": str(path), "earliest_date": min(dates, default=None),
                      "latest_date": max(dates, default=None), **dict(counts)})
    if not rows["game_id"]:
        raise ValueError(f"No usable moves found for player {player!r}.")
    metadata = {"format_version": 1, "player": player, "counts": dict(summary),
                "files": files, "games": games, "underpromotion_policy": "skip_target_replay_actual_move"}
    arrays = {key: np.asarray(value, dtype=DTYPES[key]) for key, value in rows.items()}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        np.savez_compressed(handle, **arrays, metadata=np.array(json.dumps(metadata)))
    report = {key: value for key, value in metadata.items() if key != "games"}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report




def packed_move_masks(blobs):
    moves = np.frombuffer(b"".join(blobs), dtype="<u2")
    lengths = np.fromiter((len(blob) // 2 for blob in blobs), dtype=np.int32)
    rows = np.repeat(np.arange(len(blobs)), lengths)
    packed = np.zeros((len(blobs), 512), dtype=np.uint8)
    np.bitwise_or.at(packed, (rows, moves // 8), (1 << (moves % 8)).astype(np.uint8))
    return packed
