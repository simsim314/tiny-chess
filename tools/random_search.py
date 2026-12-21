"""Random search of lc0's PUCT settings for the tiny-chess network, then a quadratic fit to locate the best.

Every trial draws random settings, plays `go nodes N` on each graded position (engine/tests/data/positions.jsonl,
every legal move graded by Stockfish) and scores the mean win probability lost by the chosen moves (lower is
better). Trials run in parallel, one lc0 per worker, and are appended to trials.jsonl as they finish, so the run
can be stopped and resumed. `--fit` fits a full quadratic in the transformed settings (log scales for
temperature and cpuct) by least squares and prints the predicted best, inside the box and slightly beyond it.

  python3 random_search.py --trials 60 --workers 3        # sample
  python3 random_search.py --fit                           # fit and predict
  python3 random_search.py --confirm "temp=0.2 cpuct=2.5 fpu=0.3 factor=3.9" --repeats 3
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import json
import math
from pathlib import Path
import random
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from move_quality import Engine  # noqa: E402

HERE = Path(__file__).resolve().parent
POSITIONS = HERE / "data/positions.jsonl"
ENGINE = HERE / "tiny-chess-classic"
TRIALS = HERE / "trials.jsonl"

# name: (low, high, log scale, how it is passed to lc0)
SPACE = {
    "temp": (0.05, 1.5, True),     # tiny backend policy_temp
    "cpuct": (0.5, 8.0, True),     # CPuct
    "fpu": (0.0, 1.5, False),      # FpuValue (relative FPU reduction)
    "factor": (0.0, 10.0, False),  # CPuctFactor (growth of cpuct with visits)
}
LOCK = threading.Lock()


def options(s):
    backend = f"policy_temp={s['temp']:.4f}"
    if "leaf_mix" in s:
        backend += f",leaf_mix={s['leaf_mix']:.4f}"
    out = [("BackendOptions", backend), ("CPuct", f"{s['cpuct']:.4f}"),
           ("FpuValue", f"{s['fpu']:.4f}"), ("CPuctFactor", f"{s['factor']:.4f}")]
    if "seed_w" in s:  # the network's move values as unvisited moves' placeholder evals
        out += [("QSeedWeight", f"{s['seed_w']:.4f}"), ("QSeedReduction", f"{s.get('seed_red', 0.0):.4f}")]
    return out
    # lc0's smart pruning stays on (as in games): a search may stop before `nodes`; the nodes used are recorded.


def to_unit(s):
    """Settings -> [-1, 1] per axis (log axes in log space)."""
    out = []
    for k, (lo, hi, log) in SPACE.items():
        v, a, b = (math.log(s[k]), math.log(lo), math.log(hi)) if log else (s[k], lo, hi)
        out.append(2 * (v - a) / (b - a) - 1)
    return np.array(out)


def from_unit(u):
    s = {}
    for x, (k, (lo, hi, log)) in zip(u, SPACE.items()):
        if log:
            a, b = math.log(lo), math.log(hi)
            s[k] = math.exp(a + (x + 1) / 2 * (b - a))
        else:
            s[k] = lo + (x + 1) / 2 * (hi - lo)
    return s


def search(engine, fen, limit):
    """`go nodes limit` on one position: (best move, nodes actually searched)."""
    engine.send(f"position fen {fen}\ngo nodes {limit}")
    searched = 0
    while line := engine.process.stdout.readline():
        if line.startswith("info") and " nodes " in line:
            searched = int(line.split(" nodes ")[1].split()[0])
        if line.startswith("bestmove"):
            return line.split()[1], searched
    raise RuntimeError("engine exited")


def calibrate(engine, sample, nodes, tol=0.03, rounds=5):
    """lc0's smart pruning stops a search early, by an amount that depends on the settings, so the actual nodes
    grow slower than the limit. Finds the limit whose mean actual nodes on `sample` is within `tol` of `nodes`:
    log(mean) is treated as linear in log(limit), its slope measured from the last two rounds.
    Returns (limit, slope)."""
    limit, slope, points = nodes, 1.0, []
    for _ in range(rounds):
        mean = float(np.mean([search(engine, row["fen"], limit)[1] for row in sample]))
        points.append((math.log(limit), math.log(max(mean, 1))))
        if abs(mean / nodes - 1) <= tol:
            break
        if len(points) >= 2 and abs(points[-1][0] - points[-2][0]) > 1e-6:
            slope = (points[-1][1] - points[-2][1]) / (points[-1][0] - points[-2][0])
            slope = min(max(slope, 0.2), 1.5)
        step = min(max((nodes / mean) ** (1 / slope), 0.5), 2.0)  # at most 2x per round
        limit = min(max(int(limit * step), nodes // 2), 10 * nodes)
    return limit, slope


def evaluate(settings, rows, nodes, sample):
    engine = Engine(ENGINE, options(settings))
    start = time.monotonic()
    limit, slope = calibrate(engine, sample, nodes)
    for attempt in range(3):  # one fixed limit for every position; rerun (up to twice) if the mean misses by > 5%
        losses, best, counts = [], 0, []
        for row in rows:
            grades = row["grades"]
            move, searched = search(engine, row["fen"], limit)
            counts.append(searched)
            top = max(grades.values())
            got = grades.get(move, min(grades.values()))
            losses.append(top - got)
            best += got >= top - 1e-9
        mean = float(np.mean(counts))
        if abs(mean / nodes - 1) <= 0.05 or attempt == 2:
            break
        step = min(max((nodes / mean) ** (1 / slope), 0.5), 2.0)
        limit = min(max(int(limit * step), nodes // 2), 10 * nodes)
    engine.quit()
    return {"settings": settings, "nodes": nodes, "limit": limit, "runs": attempt + 1, "loss": float(np.mean(losses)),
            "best": best / len(rows), "blunders": float(np.mean(np.array(losses) > 0.10)), "losses": losses,
            "seconds": time.monotonic() - start, "nodes_min": min(counts), "nodes_max": max(counts),
            "nodes_mean": float(np.mean(counts))}


def record(result, tag):
    result["tag"] = tag
    with LOCK, TRIALS.open("a") as f:
        f.write(json.dumps(result) + "\n")
    s = result["settings"]
    print(f"[{tag}] loss {result['loss']:.4f}  best {result['best']:.1%}  >0.10 {result['blunders']:.1%}  "
          + "  ".join(f"{k} {v:.3f}" for k, v in s.items()) + f"  limit {result['limit']} mean nodes {result['nodes_mean']:.0f} runs {result['runs']}  ({result['seconds']:.0f} s)", flush=True)


def features(u):
    """Full quadratic: 1, x_i, x_i x_j (i <= j)."""
    terms = [1.0, *u]
    terms += [u[i] * u[j] for i, j in itertools.combinations_with_replacement(range(len(u)), 2)]
    return np.array(terms)


def fit(trials, margin=0.25):
    X = np.array([features(to_unit(t["settings"])) for t in trials])
    y = np.array([t["loss"] for t in trials])
    ridge = 1e-4 * np.eye(X.shape[1])
    ridge[0, 0] = 0
    coef = np.linalg.solve(X.T @ X + ridge, X.T @ y)
    pred = X @ coef
    resid = y - pred
    dof = max(len(y) - X.shape[1], 1)
    sigma = math.sqrt(float(resid @ resid) / dof)
    # The minimum over a grid of the box (and `margin` beyond it, in unit coordinates).
    best = None
    axis = np.linspace(-1 - margin, 1 + margin, 25)
    for u in itertools.product(axis, repeat=len(SPACE)):
        v = float(features(np.array(u)) @ coef)
        if best is None or v < best[0]:
            best = (v, np.array(u))
    return coef, sigma, best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=0, help="random trials to run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--nodes", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--confirm", help="settings to rerun, e.g. 'temp=0.2 cpuct=2.5 fpu=0.3 factor=3.9'")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--positions", type=Path, default=POSITIONS)
    parser.add_argument("--tag", default="cloud", help="tag for --settings-file trials")
    parser.add_argument("--settings-file", type=Path, help="JSON lines of settings to run (tag 'cloud')")
    parser.add_argument("--box", help="sampling range, e.g. 'temp=0.3:5 cpuct=1.5:25 fpu=0:2' (others unchanged)")
    parser.add_argument("--calibration", type=int, default=100, help="positions used to calibrate each node limit")
    parser.add_argument("--trials-file", type=Path, default=TRIALS)
    args = parser.parse_args()
    globals()["TRIALS"] = args.trials_file
    rows = [json.loads(line) for line in args.positions.open()]

    jobs = []
    rng = random.Random(args.seed)
    box = dict(SPACE)
    for item in (args.box or "").split():
        name, bounds = item.split("=")
        lo, hi = (float(v) for v in bounds.split(":"))
        box[name] = (lo, hi, SPACE[name][2])
    for _ in range(args.trials):  # uniform in the box (log axes in log space)
        s = {}
        for name, (lo, hi, log) in box.items():
            s[name] = math.exp(rng.uniform(math.log(lo), math.log(hi))) if log else rng.uniform(lo, hi)
        jobs.append((s, "random2" if args.box else "random"))
    if args.settings_file:
        jobs += [(json.loads(line), args.tag) for line in args.settings_file.open()]
    if args.confirm:
        s = {k: float(v) for k, v in (item.split("=") for item in args.confirm.split())}
        jobs += [(s, "confirm")] * args.repeats
    if jobs:
        sample = random.Random(0).sample(rows, args.calibration)
        run_jobs(jobs, rows, args.nodes, args.workers, sample)
    if args.fit:
        trials = [json.loads(line) for line in args.trials_file.open() if json.loads(line)["nodes"] == args.nodes]
        coef, sigma, (value, u) = fit(trials)
        s = from_unit(u)
        print(f"{len(trials)} trials at {args.nodes} nodes; quadratic fit residual sd {sigma:.4f}")
        ranked = sorted(trials, key=lambda t: t["loss"])[:5]
        print("best measured:")
        for t in ranked:
            print(f"  loss {t['loss']:.4f}  " + "  ".join(f"{k} {v:.3f}" for k, v in t["settings"].items()))
        edge = [k for k, x in zip(SPACE, u) if abs(x) > 1]
        print(f"predicted best: loss {value:.4f}  " + "  ".join(f"{k} {v:.3f}" for k, v in s.items())
              + (f"  (beyond the sampled box in: {', '.join(edge)})" if edge else ""))


def run_jobs(jobs, rows, nodes, workers, sample):
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, s, rows, nodes, sample): tag for s, tag in jobs}
        for future in as_completed(futures):
            record(future.result(), futures[future])


if __name__ == "__main__":
    main()
