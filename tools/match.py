"""Matches between the engine under test (--hybrid, default build/sfgpu) and an opponent (--stockfish: any UCI
engine, full strength or at a UCI_Elo level). Every opening is played twice, once with each colour.

Time: --hybrid-movetime / --sf-movetime seconds per move, or a clock --tc seconds+increment kept by the runner.
Games end by the rules (mate, stalemate, threefold repetition, 50 moves, insufficient material) or by adjudication
on the opponent's search score: a win once it has been at least --adjudicate cp for one side on 6 consecutive
opponent moves; a draw once it has been exactly 0.00 on --draw-moves consecutive moves after move --draw-after; a
draw after move 300. Writes games.pgn and games.jsonl to --output and prints the score and performance.

  python3 tools/match.py --hybrid build/sfgpu --name sfgpu --hybrid-movetime 0.8 --engine-option GpuMB=3000 \
      --stockfish /path/to/opponent --sf-name opponent --sf-movetime 0.2 --sf-threads 6 --levels full \
      --games 40 --concurrency 1 --output matches/sfgpu-vs-opponent
"""

import argparse
import concurrent.futures
import datetime
import json
import math
from pathlib import Path
import threading
import time
import traceback

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
HYBRID = ROOT / "build/sfgpu"
STOCKFISH = Path("stockfish")

# Common, roughly balanced openings (UCI moves), each played with both colours.
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",                  # Ruy Lopez
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",                  # Italian
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",        # Sicilian, open
    "e2e4 c7c5 b1c3 b8c6 g2g3",                       # Sicilian, closed
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",                  # French
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5",                  # Caro-Kann, advance
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6",                  # Pirc
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",                  # Scandinavian
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",                  # Queen's Gambit Declined
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",                  # Slav
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6",                  # Queen's Gambit Accepted
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",        # King's Indian
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",                  # Nimzo-Indian
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",                  # Queen's Indian
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5",                  # Grünfeld
    "d2d4 f7f5 g2g3 g8f6 f1g2",                       # Dutch
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",                  # English, four knights
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6",                  # English, symmetrical
    "g1f3 d7d5 g2g3 g8f6 f1g2 c7c6",                  # Réti
    "d2d4 d7d5 g1f3 g8f6 c1f4 e7e6",                  # London
]


def parse_tc(text):
    base, _, inc = text.partition("+")
    return float(base), float(inc or 0)


def expected(rating, opponent):
    return 1 / (1 + 10 ** ((opponent - rating) / 400))


def performance(scores, opponents, low=0.0, high=4000.0):
    """The rating whose expected total score against these opponents equals the scored total."""
    total = sum(scores)
    if total <= 0:
        return low
    if total >= len(scores):
        return high
    for _ in range(60):
        middle = (low + high) / 2
        if sum(expected(middle, o) for o in opponents) < total:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def rating_range(scores, opponents):
    """The ML rating and a 95% range from the observed information (Fisher, per-game variance of the score)."""
    rating = performance(scores, opponents)
    information = sum(expected(rating, o) * (1 - expected(rating, o)) for o in opponents) * (math.log(10) / 400) ** 2
    # Draws make the score less noisy than a win/loss coin: scale by the observed variance over the expected one.
    n = len(scores)
    mean = sum(scores) / n
    observed = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
    p = sum(expected(rating, o) for o in opponents) / n
    ratio = observed / max(p * (1 - p), 1e-9) if 0 < mean < 1 else 1.0
    se = math.sqrt(ratio / information) if information > 0 else float("inf")
    return rating, rating - 1.96 * se, rating + 1.96 * se


def open_hybrid(args):
    engine = chess.engine.SimpleEngine.popen_uci(str(args.hybrid))
    options = {"Threads": args.threads, "Hash": args.hash}
    options = {k: v for k, v in options.items() if k in engine.options}
    for item in args.engine_option:  # e.g. WeightsFile=/path/net.pb.gz for lc0
        name, _, value = item.partition("=")
        options[name] = value
    engine.configure(options)
    return engine


def open_stockfish(args, elo):
    engine = chess.engine.SimpleEngine.popen_uci(str(args.stockfish))
    # only the options this engine has (any UCI engine); a level adds the UCI_Elo limit
    options = {k: v for k, v in {"Threads": args.sf_threads, "Hash": args.sf_hash}.items() if k in engine.options}
    if elo != "full":
        options.update({"UCI_LimitStrength": True, "UCI_Elo": elo})
    for item in args.sf_option:  # e.g. SyzygyPath=/path for the opponent
        name, _, value = item.partition("=")
        options[name] = value
    engine.configure(options)
    return engine


LIVE = {"records": [], "current": None}
LIVE_LOCK = threading.Lock()


def write_live(args):
    """Writes the live state (current game plus finished games) atomically, for the live viewer."""
    if not args.live:
        return
    with LIVE_LOCK:  # the game threads and the main thread both write; one writer at a time
        text = json.dumps({"setup": {"name": args.name, "nodes": args.hybrid_nodes, "tc": args.tc,
                                     "sf_movetime": args.sf_movetime, "movetime": args.hybrid_movetime, "sf_name": args.sf_name,
                                     "sf_threads": args.sf_threads, "total": args.total_games},
                           "updated": time.time(), **LIVE})
        tmp = args.live.with_name(args.live.name + f".{threading.get_ident()}.tmp")
        tmp.write_text(text)
        tmp.replace(args.live)


def play_game(args, index, opening, hybrid_white, elo):
    """One game; returns (record, pgn game)."""
    base, inc = parse_tc(args.tc)
    # an opening is either UCI moves from the start position or a FEN (--openings-file)
    board = chess.Board(opening) if "/" in opening else chess.Board()
    moves = []
    for uci in ([] if "/" in opening else opening.split()):
        move = chess.Move.from_uci(uci)
        moves.append({"uci": uci, "san": board.san(move), "by": "book"})
        board.push(move)
    live = {"index": index, "elo": str(elo), "opening": opening, "hybrid_white": hybrid_white,
            "white": args.name if hybrid_white else f"{args.sf_name} {elo}",
            "black": f"{args.sf_name} {elo}" if hybrid_white else args.name,
            "fen": board.fen(), "moves": moves, "result": None, "termination": None}
    LIVE["current"] = live
    write_live(args)
    hybrid = open_hybrid(args)
    stockfish = open_stockfish(args, elo)
    clocks = {chess.WHITE: base, chess.BLACK: base}
    hybrid_color = chess.WHITE if hybrid_white else chess.BLACK
    result, termination, lopsided, last_sign, dead = None, None, 0, 0, 0
    hybrid_nodes, hybrid_moves = 0, 0
    try:
        while result is None:
            if board.is_game_over(claim_draw=True):
                outcome = board.outcome(claim_draw=True)
                result, termination = outcome.result(), outcome.termination.name.lower()
                break
            if board.fullmove_number > 300:
                result, termination = "1/2-1/2", "move limit"
                break
            side = board.turn
            engine = hybrid if side == hybrid_color else stockfish
            if engine is hybrid and args.hybrid_nodes:  # fixed nodes per move; its clock is not kept
                limit = chess.engine.Limit(nodes=args.hybrid_nodes)
            elif engine is hybrid and args.hybrid_movetime:  # fixed time per move; its clock is not kept
                limit = chess.engine.Limit(time=args.hybrid_movetime)
            elif engine is stockfish and args.sf_nodes:  # fixed nodes per move; its clock is not kept
                limit = chess.engine.Limit(nodes=args.sf_nodes)
            elif engine is stockfish and args.sf_movetime:  # fixed time per move; its clock is not kept
                limit = chess.engine.Limit(time=args.sf_movetime)
            else:
                limit = chess.engine.Limit(white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                                           white_inc=inc, black_inc=inc)
            start = time.monotonic()
            played = engine.play(board, limit, info=chess.engine.INFO_SCORE | chess.engine.INFO_BASIC)
            used = time.monotonic() - start
            clocks[side] -= used
            if (engine is hybrid and (args.hybrid_nodes or args.hybrid_movetime)) or (engine is stockfish and (args.sf_movetime or args.sf_nodes)):
                clocks[side] = base
            elif clocks[side] < 0:
                result = "0-1" if side == chess.WHITE else "1-0"
                termination = "time forfeit"
                break
            clocks[side] += inc
            if played.move is None or played.move not in board.legal_moves:
                result = "0-1" if side == chess.WHITE else "1-0"
                termination = "illegal move"
                break
            if engine is hybrid:
                hybrid_nodes += played.info.get("nodes", 0)
                hybrid_moves += 1
            else:
                score = played.info.get("score")
                if score is not None:
                    cp = score.pov(chess.WHITE).score(mate_score=100000)
                    sign = 1 if cp >= args.adjudicate else -1 if cp <= -args.adjudicate else 0
                    lopsided = lopsided + 1 if sign != 0 and sign == last_sign else (1 if sign else 0)
                    last_sign = sign
                    if lopsided >= 6:
                        result = "1-0" if sign > 0 else "0-1"
                        termination = "adjudication"
                    # Dead draw: Stockfish's score exactly 0.00, move after move, past the opening and middlegame.
                    dead = dead + 1 if cp == 0 and not score.is_mate() and board.fullmove_number > args.draw_after else 0
                    if args.draw_moves and dead >= args.draw_moves and result is None:
                        result, termination = "1/2-1/2", "draw adjudication"
            score = played.info.get("score")
            moves.append({"uci": played.move.uci(), "san": board.san(played.move),
                          "by": "engine" if engine is hybrid else "stockfish",
                          "cp": score.pov(chess.WHITE).score(mate_score=100000) if score is not None else None,
                          "nodes": played.info.get("nodes"), "time": round(used, 3)})
            board.push(played.move)
            live["fen"] = board.fen()
            write_live(args)
    finally:
        hybrid.quit()
        stockfish.quit()
    hybrid_score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    if not hybrid_white:
        hybrid_score = 1 - hybrid_score
    game = chess.pgn.Game.from_board(board)
    hybrid_limit = (f"{args.hybrid_nodes} nodes/move" if args.hybrid_nodes else
                    f"{args.hybrid_movetime} s/move" if args.hybrid_movetime else args.tc)
    sf_limit = (f"{args.sf_nodes} nodes/move" if args.sf_nodes else
                f"{args.sf_movetime} s/move" if args.sf_movetime else args.tc)
    game.headers["Event"] = f"{args.name} ({hybrid_limit}) vs {args.sf_name} {'full strength' if elo == 'full' else f'UCI_Elo {elo}'} ({sf_limit})"
    game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
    game.headers["White"] = args.name if hybrid_white else f"{args.sf_name} {elo}"
    game.headers["Black"] = f"{args.sf_name} {elo}" if hybrid_white else args.name
    game.headers["Result"] = result
    game.headers["Termination"] = termination
    engine_moves = [m for m in moves if m["by"] == "engine"]
    sf_moves = [m for m in moves if m["by"] == "stockfish"]
    record = {"index": index, "elo": elo, "opening": opening, "hybrid_white": hybrid_white, "result": result,
              "termination": termination, "score": hybrid_score, "plies": board.ply(),
              "hybrid_nodes_per_move": hybrid_nodes / max(hybrid_moves, 1),
              "hybrid_time_per_move": sum(m["time"] for m in engine_moves) / max(len(engine_moves), 1),
              "sf_time_per_move": sum(m["time"] for m in sf_moves) / max(len(sf_moves), 1)}
    live["result"], live["termination"] = result, termination
    return record, game


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", default="1350,1700,2000,2300", help="Stockfish UCI_Elo values; 'full' = full strength")
    parser.add_argument("--games", type=int, default=20, help="games per level (pairs of openings)")
    parser.add_argument("--tc", default="10+0.1", help="seconds+increment for each side")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4, help="the hybrid engine's CPU threads")
    parser.add_argument("--hash", type=int, default=256, help="the hybrid engine's storage budget, MB")
    parser.add_argument("--hybrid-nodes", type=int, default=0,
                        help="the hybrid engine searches this many nodes per move instead of using its clock")
    parser.add_argument("--hybrid-movetime", type=float, default=0,
                        help="the hybrid engine thinks this many seconds per move instead of using its clock")
    parser.add_argument("--sf-movetime", type=float, default=0,
                        help="Stockfish thinks this many seconds per move instead of using its clock")
    parser.add_argument("--stockfish", type=Path, default=STOCKFISH, help="the Stockfish binary")
    parser.add_argument("--sf-name", default="Stockfish 14.1", help="Stockfish's name in the PGN")
    parser.add_argument("--sf-nodes", type=int, default=0,
                        help="Stockfish searches this many nodes per move instead of using its clock")
    parser.add_argument("--sf-threads", type=int, default=1)
    parser.add_argument("--sf-hash", type=int, default=64, help="Stockfish's hash, MB")
    parser.add_argument("--sf-option", action="append", default=[], help="opponent UCI option NAME=VALUE at full strength (repeatable)")
    parser.add_argument("--live", type=Path, help="write the live game and stats here (JSON) after every move")
    parser.add_argument("--adjudicate", type=int, default=1000, help="cp for win adjudication")
    parser.add_argument("--draw-after", type=int, default=40, help="draw adjudication counts only after this move")
    parser.add_argument("--draw-moves", type=int, default=20,
                        help="draw once Stockfish's score is exactly 0 on this many consecutive moves (0: never)")
    parser.add_argument("--hybrid", type=Path, default=HYBRID, help="the engine under test (any UCI engine)")
    parser.add_argument("--name", default="hybrid", help="the engine's name in the PGN")
    parser.add_argument("--engine-option", action="append", default=[], help="UCI option NAME=VALUE (repeatable)")
    parser.add_argument("--stop-after", type=int, default=0,
                        help="early stop: after at least this many games, stop if the score fraction is <= --stop-below")
    parser.add_argument("--stop-below", type=float, default=0.15)
    parser.add_argument("--openings-file", type=Path,
                        help="file with one FEN per line, used instead of the built-in openings (each played with both colours)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="continue a stopped match: keep the games already in --output/games.jsonl, play the rest")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    global OPENINGS
    if args.openings_file:
        OPENINGS = [l.strip() for l in args.openings_file.read_text().splitlines() if l.strip() and not l.startswith("#")]
    levels = [x if x == "full" else int(x) for x in args.levels.split(",")]
    jobs = []
    for elo in levels:
        for i in range(args.games):
            jobs.append((len(jobs) + 1, OPENINGS[(i // 2) % len(OPENINGS)], i % 2 == 0, elo))
    args.total_games = len(jobs)
    (args.output / "setup.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                        "openings": OPENINGS}, indent=1))
    lock = threading.Lock()
    records = []
    if args.resume and (args.output / "games.jsonl").exists():
        for line in (args.output / "games.jsonl").read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                records.append(record)
                LIVE["records"].append({**record, "elo": str(record["elo"])})
        finished = {r["index"] for r in records}
        jobs = [job for job in jobs if job[0] not in finished]
        print(f"resuming: {len(records)} games kept, {len(jobs)} to play", flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        futures = [pool.submit(play_game, args, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            try:
                record, game = future.result()
            except Exception:  # a failed game must not stop the bookkeeping of the others
                traceback.print_exc()
                continue
            with lock:
                records.append(record)
                LIVE["records"].append({**record, "elo": str(record["elo"])})
                write_live(args)
                with (args.output / "games.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                with (args.output / "games.pgn").open("a") as f:
                    print(game, file=f, end="\n\n")
                done = [r for r in records if r["elo"] == record["elo"]]
                print(f"[{len(records)}/{len(jobs)}] SF {record['elo']}: {args.name} {'W' if record['hybrid_white'] else 'B'} "
                      f"{record['result']} ({record['termination']}, {record['plies']} plies, "
                      f"{record['hybrid_nodes_per_move']:.0f} nodes/move); level score "
                      f"{sum(r['score'] for r in done):.1f}/{len(done)}", flush=True)
                if args.stop_after and len(records) >= args.stop_after \
                        and sum(r["score"] for r in records) <= args.stop_below * len(records):
                    print(f"early stop: {sum(r['score'] for r in records):.1f}/{len(records)} "
                          f"<= {args.stop_below:.0%} after {len(records)} games", flush=True)
                    for f2 in futures:
                        f2.cancel()
                    break
    print("\nlevel  games  score   performance")
    for elo in levels:
        done = [r for r in records if r["elo"] == elo]
        if done:
            s = [r["score"] for r in done]
            perf = "-" if elo == "full" else f"{performance(s, [elo] * len(s)):.0f}"
            print(f"{elo!s:>5}  {len(done):5d}  {sum(s):5.1f}   {perf}")
    rated = [r for r in records if r["elo"] != "full"]  # full strength has no UCI_Elo rating
    if rated:
        rating, low, high = rating_range([r["score"] for r in rated], [r["elo"] for r in rated])
        print(f"\n{args.name}: Elo {rating:.0f} (95% {low:.0f}-{high:.0f}) over {len(rated)} rated games, "
              f"Stockfish 14.1 UCI_Elo scale, {args.tc}")
    terminations = {}
    for r in records:
        terminations[r["termination"]] = terminations.get(r["termination"], 0) + 1
    print("terminations:", terminations)


if __name__ == "__main__":
    main()
