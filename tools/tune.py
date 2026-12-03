"""Tunes the hybrid search's UCI parameters on the graded positions (positions.py) at a fixed node count.

The positions are split by game: even games tune, odd games check. One parameter at a time, every candidate
value is measured on the tuning half (mean win probability lost against Stockfish's best move; the search is
deterministic, so all settings see identical positions and differences are not search noise); the best is kept
if it beats the current value by more than --min-gain. After each round the current setting is measured on the
check half. Results go to stdout and --log (one JSON line per measurement).

  python3 tools/tune.py --positions tests/data/positions.jsonl --nodes 30000 --rounds 2
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from move_quality import Engine, HYBRID  # noqa: E402

# Parameter -> candidate values (the default first).
SPACE = {
    "ProbeWeight": [0.7, 0.4, 0.55, 0.85, 1.0],
    "ExpandCost": [3, 1.5, 2, 5, 8],
    "SigmaVRatio": [0.6, 0.3, 0.45, 0.8, 1.0],
    "Kappa": [0.25, 0, 0.5, 1.0],
    "Rho": [1.0, 0.5, 0.75, 1.5],
    "TrendMax": [0.3, 0, 0.15, 0.6],
    "Beta": [0.5, 0.35, 0.65],
    "ShareMin": [0.02, 0.005, 0.01, 0.04],
    "PiViable": [0.02, 0.01, 0.05],
    "Margin": [0.05, 0.02, 0.1],
    "TailSigma": [1.5, 1.0, 2.5],
    "EpochGrowth": [0.25, 0.1, 0.5],
    "KStore": [16, 8, 12, 24],
    "PiCut": [0.0001, 0.00001, 0.001],
}


def measure(rows, setting, nodes, engine_path):
    engine = Engine(engine_path, list(setting.items()))
    losses, hits = [], 0
    for row in rows:
        grades = row["grades"]
        move = engine.move(row["fen"], nodes)
        best = max(grades.values())
        got = grades.get(move, min(grades.values()))
        losses.append(best - got)
        hits += got >= best - 1e-9
    engine.quit()
    return losses, hits / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=30000)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--min-gain", type=float, default=0.0005)
    parser.add_argument("--params", default=",".join(SPACE), help="which parameters, in order")
    parser.add_argument("--engine", type=Path, default=HYBRID)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.positions.open()]
    tune = [r for r in rows if r["game"] % 2 == 0]
    check = [r for r in rows if r["game"] % 2 == 1]
    names = args.params.split(",")
    current = {name: SPACE[name][0] for name in names}

    def log(record):
        if args.log:
            with args.log.open("a") as handle:
                handle.write(json.dumps(record) + "\n")

    def mean(xs):
        return sum(xs) / len(xs)

    print(f"{len(tune)} tuning positions, {len(check)} check positions, {args.nodes} nodes", flush=True)
    base, base_hit = measure(tune, current, args.nodes, args.engine)
    held, held_hit = measure(check, current, args.nodes, args.engine)
    print(f"default: tune loss {mean(base):.4f} best {base_hit:.1%} | check loss {mean(held):.4f} best {held_hit:.1%}",
          flush=True)
    log({"round": 0, "setting": current, "tune": mean(base), "check": mean(held)})
    for round_ in range(1, args.rounds + 1):
        for name in names:
            results = {}
            for value in SPACE[name]:
                if value == current[name]:
                    results[value] = (base, base_hit)
                    continue
                start = time.monotonic()
                trial = dict(current, **{name: value})
                results[value] = measure(tune, trial, args.nodes, args.engine)
                diff = [a - b for a, b in zip(results[value][0], base)]
                se = (sum((d - mean(diff)) ** 2 for d in diff) / (len(diff) - 1) / len(diff)) ** 0.5
                print(f"  {name}={value}: loss {mean(results[value][0]):.4f} ({mean(diff):+.4f} ± {se:.4f}) "
                      f"best {results[value][1]:.1%}  [{time.monotonic() - start:.0f} s]", flush=True)
                log({"round": round_, "param": name, "value": value, "tune": mean(results[value][0]),
                     "diff": mean(diff), "se": se})
            best_value = min(results, key=lambda v: mean(results[v][0]))
            if best_value != current[name] and mean(results[best_value][0]) < mean(base) - args.min_gain:
                current[name] = best_value
                base, base_hit = results[best_value]
                print(f"{name} -> {best_value}: tune loss {mean(base):.4f}", flush=True)
            else:
                print(f"{name} stays {current[name]}", flush=True)
        held, held_hit = measure(check, current, args.nodes, args.engine)
        print(f"round {round_}: {current}\n  tune loss {mean(base):.4f} best {base_hit:.1%} | check loss {mean(held):.4f} "
              f"best {held_hit:.1%}", flush=True)
        log({"round": round_, "setting": current, "tune": mean(base), "check": mean(held)})


if __name__ == "__main__":
    main()
