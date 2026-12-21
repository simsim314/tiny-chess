"""Move quality of the lazy search (lc0 `lazy` plugin on the tiny-chess network) at a fixed compute budget.

Each config plays every position of a graded set (every legal move's win probability) once and reports the
mean win probability lost by its moves, together with the compute it used: multiply-adds (MACs, counted by the
search: ~56K per value, ~60K + 4.8K per move per expansion, cache hits free), visits and wall time.
Budgets: --macs M (million MACs per move, LazyMacBudget) or --visits N (go nodes N).

  python3 lazy_bench.py --configs lazy-configs.jsonl --macs 3000 --workers 3 --out lazy-results.jsonl
A config is a JSON object of UCI options for the lazy search (plus "BackendOptions"), and a "name".
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np

ENGINE = os.environ.get("BENCH_ENGINE", str(Path(__file__).resolve().parent / "tiny-chess"))
POSITIONS = Path(__file__).resolve().parent / "data/positions-holdout1000.jsonl"
LOCK = threading.Lock()


class Engine:
    def __init__(self, options):
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(os.environ.get("BENCH_STDERR", os.devnull), "a"), text=True, bufsize=1)
        self.send("uci")
        self.until("uciok")
        for name, value in options.items():
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.until("readyok")

    def send(self, text):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def until(self, token):
        while line := self.p.stdout.readline():
            if line.startswith(token):
                return line
        raise RuntimeError("engine exited")

    def search(self, fen, go):
        """(move, macs, visits, values, expansions)."""
        position = fen if fen.startswith("position ") else f"position fen {fen}"  # a full command: game history
        self.send(f"{position}\n{go}")
        macs = visits = values = expansions = 0
        self.timing = {}
        while line := self.p.stdout.readline():
            if line.startswith("info") and " string macs " in line:
                parts = line.split()
                visits = int(parts[parts.index("nodes") + 1])
                tail = line.split(" string ")[1].split()
                macs, values, expansions = float(tail[1]), int(tail[3]), int(tail[5])
                self.timing = {tail[i]: float(tail[i + 1]) for i in range(0, len(tail) - 1, 2) if tail[i].endswith("_ms")}
                self.timing["time"] = float(parts[parts.index("time") + 1])
            if line.startswith("bestmove"):
                return line.split()[1], macs, visits, values, expansions
        raise RuntimeError("engine exited")

    def quit(self):
        self.send("quit")
        self.p.wait(timeout=10)


def run(config, rows, go, extra):
    opts = {k: v for k, v in config.items() if k != "name"}
    opts.update(extra)
    engine = Engine(opts)
    engine.search(rows[0].get("position") or rows[0]["fen"], go)  # warm-up: the backend loads on the first search
    start = time.monotonic()
    losses, best, macs, visits, values, expansions = [], 0, [], [], [], []
    timing = {}
    for row in rows:
        move, m, n, v, e = engine.search(row.get("position") or row["fen"], go)
        for k, x in engine.timing.items():
            timing[k] = timing.get(k, 0) + x / len(rows)
        grades = row["grades"]
        top = max(grades.values())
        got = grades.get(move, min(grades.values()))
        losses.append(top - got)
        best += got >= top - 1e-9
        macs.append(m)
        visits.append(n)
        values.append(v)
        expansions.append(e)
    engine.quit()
    seconds = time.monotonic() - start
    return {"name": config.get("name", ""), "config": config, "go": go, "extra": extra,
            "loss": float(np.mean(losses)), "best": best / len(rows), "blunders": float(np.mean(np.array(losses) > 0.10)),
            "gmacs": float(np.mean(macs)) / 1e9, "visits": float(np.mean(visits)), "values": float(np.mean(values)),
            "expansions": float(np.mean(expansions)), "ms_per_move": 1000 * seconds / len(rows), "timing": timing, "losses": losses}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", type=Path, required=True)
    parser.add_argument("--macs", type=float, default=0, help="million MACs per move")
    parser.add_argument("--visits", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--positions", type=Path, default=POSITIONS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.positions.open()]
    if args.limit:
        rows = rows[: args.limit]
    if args.macs:
        go, extra = "go nodes 100000000", {"LazyMacBudget": args.macs}
    else:
        go, extra = f"go nodes {args.visits}", {"LazyMacBudget": 0}
    configs = [json.loads(line) for line in args.configs.open() if line.strip()]
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, c, rows, go, extra) for c in configs]
        for f in as_completed(futures):
            r = f.result()
            with LOCK, args.out.open("a") as out:
                out.write(json.dumps(r) + "\n")
            print(f"[{r['name']}] loss {r['loss']:.4f} best {r['best']:.1%} >0.10 {r['blunders']:.1%}  "
                  f"{r['gmacs']:.2f} GMAC  visits {r['visits']:.0f} (values {r['values']:.0f}, expansions "
                  f"{r['expansions']:.0f})  {r['ms_per_move']:.0f} ms/move", flush=True)
            if os.environ.get("BENCH_TIMING"):
                print("   " + " ".join(f"{k} {v:.1f}" for k, v in r["timing"].items()), flush=True)


if __name__ == "__main__":
    main()
