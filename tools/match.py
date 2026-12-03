"""Matches between tiny-chess (build/tiny-chess) and Stockfish 14.1 at its calibrated strength levels.

Stockfish plays with UCI_LimitStrength and UCI_Elo (1350-2850, calibrated by the Stockfish team against CCRL 40/4
at 60s+0.6s). Every opening is played twice, once with each colour. The runner keeps the clocks itself: a side
whose clock runs out loses. Games end by the rules (mate, stalemate, threefold repetition, 50 moves, insufficient
material) or by adjudication: a win once Stockfish's full-strength search score (it searches at full strength and
weakens only its move choice) has been at least --adjudicate cp for one side on 6 consecutive Stockfish moves, a
draw after move 300.

Writes games.pgn and games.jsonl to --output and prints, per level, the score and the performance rating, then
the engine's maximum-likelihood Elo over all games with a 95% range.

  python3 tools/match.py --levels 1350,1700,2000,2300 --games 20 --tc 10+0.1 --output matches/ladder
"""

import os
import argparse
import concurrent.futures
import datetime
import json
import math
from pathlib import Path
import threading
import time

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
HYBRID = ROOT / "build/tiny-chess"
STOCKFISH = Path(os.environ.get("STOCKFISH", "stockfish"))  # Stockfish 14.1 was used for every result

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
    engine.configure({k: v for k, v in options.items() if k in engine.options})
    return engine


def open_stockfish(elo):
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    engine.configure({"Threads": 1, "Hash": 64, "UCI_LimitStrength": True, "UCI_Elo": elo})
    return engine


def play_game(args, opening, hybrid_white, elo):
    """One game; returns (record, pgn game)."""
    base, inc = parse_tc(args.tc)
    board = chess.Board()
    for uci in opening.split():
        board.push_uci(uci)
    hybrid = open_hybrid(args)
    stockfish = open_stockfish(elo)
    clocks = {chess.WHITE: base, chess.BLACK: base}
    hybrid_color = chess.WHITE if hybrid_white else chess.BLACK
    result, termination, lopsided, last_sign = None, None, 0, 0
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
            else:
                limit = chess.engine.Limit(white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                                           white_inc=inc, black_inc=inc)
            start = time.monotonic()
            played = engine.play(board, limit, info=chess.engine.INFO_SCORE | chess.engine.INFO_BASIC)
            used = time.monotonic() - start
            clocks[side] -= used
            if engine is hybrid and args.hybrid_nodes:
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
            board.push(played.move)
    finally:
        hybrid.quit()
        stockfish.quit()
    hybrid_score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    if not hybrid_white:
        hybrid_score = 1 - hybrid_score
    game = chess.pgn.Game.from_board(board)
    hybrid_limit = f"{args.hybrid_nodes} nodes/move" if args.hybrid_nodes else args.tc
    game.headers["Event"] = f"hybrid ({hybrid_limit}) vs Stockfish 14.1 UCI_Elo {elo} ({args.tc})"
    game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
    game.headers["White"] = "hybrid" if hybrid_white else f"Stockfish {elo}"
    game.headers["Black"] = f"Stockfish {elo}" if hybrid_white else "hybrid"
    game.headers["Result"] = result
    game.headers["Termination"] = termination
    record = {"elo": elo, "opening": opening, "hybrid_white": hybrid_white, "result": result,
              "termination": termination, "score": hybrid_score, "plies": board.ply(),
              "hybrid_nodes_per_move": hybrid_nodes / max(hybrid_moves, 1)}
    return record, game


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", default="1350,1700,2000,2300", help="Stockfish UCI_Elo values")
    parser.add_argument("--games", type=int, default=20, help="games per level (pairs of openings)")
    parser.add_argument("--tc", default="10+0.1", help="seconds+increment for each side")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4, help="the hybrid engine's CPU threads")
    parser.add_argument("--hash", type=int, default=256, help="the hybrid engine's storage budget, MB")
    parser.add_argument("--hybrid-nodes", type=int, default=0,
                        help="the hybrid engine searches this many nodes per move instead of using its clock")
    parser.add_argument("--adjudicate", type=int, default=1000, help="cp for win adjudication")
    parser.add_argument("--hybrid", type=Path, default=HYBRID)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    levels = [int(x) for x in args.levels.split(",")]
    jobs = []
    for elo in levels:
        for i in range(args.games):
            jobs.append((OPENINGS[(i // 2) % len(OPENINGS)], i % 2 == 0, elo))
    (args.output / "setup.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                        "openings": OPENINGS}, indent=1))
    lock = threading.Lock()
    records = []
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        futures = [pool.submit(play_game, args, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            record, game = future.result()
            with lock:
                records.append(record)
                with (args.output / "games.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                with (args.output / "games.pgn").open("a") as f:
                    print(game, file=f, end="\n\n")
                done = [r for r in records if r["elo"] == record["elo"]]
                print(f"[{len(records)}/{len(jobs)}] SF {record['elo']}: hybrid {'W' if record['hybrid_white'] else 'B'} "
                      f"{record['result']} ({record['termination']}, {record['plies']} plies, "
                      f"{record['hybrid_nodes_per_move']:.0f} nodes/move); level score "
                      f"{sum(r['score'] for r in done):.1f}/{len(done)}", flush=True)
    print("\nlevel  games  score   performance")
    for elo in levels:
        done = [r for r in records if r["elo"] == elo]
        if done:
            s = [r["score"] for r in done]
            print(f"{elo:5d}  {len(done):5d}  {sum(s):5.1f}   {performance(s, [elo] * len(s)):.0f}")
    rating, low, high = rating_range([r["score"] for r in records], [r["elo"] for r in records])
    print(f"\nhybrid: Elo {rating:.0f} (95% {low:.0f}-{high:.0f}) over {len(records)} games, "
          f"Stockfish 14.1 UCI_Elo scale, {args.tc}")
    terminations = {}
    for r in records:
        terminations[r["termination"]] = terminations.get(r["termination"], 0) + 1
    print("terminations:", terminations)


if __name__ == "__main__":
    main()
