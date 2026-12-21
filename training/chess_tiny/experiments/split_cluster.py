"""Split one material cluster into two halves, `<id>.A` and `<id>.B`.

A cluster is an AND of range tests and every inventory must match exactly one
cluster, so two halves that partition a parent differ by one test on one
feature: ``f <= t`` for A and ``f >= t + 1`` for B. The feature may be any
integer combination of piece counts (material balance, per-color counts,
piece-type totals ...). Every candidate threshold is scored, weighting each
inventory by its number of positions:

    objective = within-half material variance / parent variance        (centered)
              + 0.6 * ((W_A - W_B) / W) ** 2                           (equal weight)
              + 3 * share of positions outside each half's largest     (connected)
                    capture-connected component

The weights are those of the original 30-cluster search. Two inventories are
connected when they differ by exactly one non-king piece of one color.
"""

import csv
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


FIELDS = tuple(f"{color}_{piece}" for color in ("white", "black")
               for piece in ("pawn", "knight", "bishop", "rook", "queen", "king"))
KINGS = (5, 11)
VARIANCE_WEIGHTS = np.array([1, 3, 3, 5, 9, 1] * 2, dtype=np.float64)
OBJECTIVE = {"variance": 1.0, "size_imbalance": 0.6, "fragmented_share": 3.0}
MIN_SHARE = 0.2  # Each half keeps at least this share of the parent's positions.
MAX_TESTS = 6


def candidate_features():
    """Integer linear features: per color, totals and balances of piece groups."""
    groups = {"pawns": {"pawn": 1}, "knights": {"knight": 1}, "bishops": {"bishop": 1}, "rooks": {"rook": 1},
              "queens": {"queen": 1}, "minors": {"knight": 1, "bishop": 1}, "majors": {"rook": 1, "queen": 1},
              "officers": {"knight": 1, "bishop": 1, "rook": 1, "queen": 1},
              "material": {"pawn": 1, "knight": 3, "bishop": 3, "rook": 5, "queen": 9}}
    features = {"pieces": ({field: 1 for field in FIELDS}, "Total pieces")}
    for name, parts in groups.items():
        white = {f"white_{piece}": weight for piece, weight in parts.items()}
        black = {f"black_{piece}": weight for piece, weight in parts.items()}
        features[f"white_{name}"] = (white, f"White {name}")
        features[f"black_{name}"] = (black, f"Black {name}")
        features[f"total_{name}"] = ({**white, **black}, f"Total {name}")
        features[f"{name}_balance"] = ({**white, **{key: -value for key, value in black.items()}},
                                       f"White minus Black {name}")
    return features


def vector(sum_of):
    return np.array([sum_of.get(field, 0) for field in FIELDS], dtype=np.int64)


def load_inventories(path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [([int(row[field]) for field in FIELDS], int(row["total_positions"]), row.get("cluster")) for row in reader]
    counts = np.array([row[0] for row in rows], dtype=np.int64)
    weights = np.array([row[1] for row in rows], dtype=np.float64)
    return counts, weights


def matches(rules, counts):
    """Boolean (inventories, clusters) membership under a rules specification."""
    features = {name: vector(feature["sum_of"]) for name, feature in rules["feature_formulae"].items()}
    columns = []
    for cluster in rules["clusters"]:
        member = np.ones(len(counts), dtype=bool)
        for test in cluster["criteria"]:
            value = counts @ features[test["feature"]]
            if test["min"] is not None:
                member &= value >= test["min"]
            if test["max"] is not None:
                member &= value <= test["max"]
        columns.append(member)
    return np.stack(columns, axis=1)


def capture_edges(counts):
    index = {tuple(row): i for i, row in enumerate(counts.tolist())}
    first, second = [], []
    for i, row in enumerate(counts.tolist()):
        for field in range(12):
            if field in KINGS or not row[field]:
                continue
            row[field] -= 1
            j = index.get(tuple(row))
            row[field] += 1
            if j is not None:
                first.append(i)
                second.append(j)
    return np.array(first, dtype=np.int64), np.array(second, dtype=np.int64)


def fragmented_share(member, weights, edges):
    """Share of the member positions outside their largest connected component."""
    nodes = np.flatnonzero(member)
    if not len(nodes):
        return 1.0
    local = np.full(len(member), -1)
    local[nodes] = np.arange(len(nodes))
    keep = member[edges[0]] & member[edges[1]]
    graph = coo_matrix((np.ones(keep.sum()), (local[edges[0][keep]], local[edges[1][keep]])),
                       shape=(len(nodes), len(nodes)))
    _, labels = connected_components(graph, directed=False)
    component = np.bincount(labels, weights=weights[nodes])
    return 1 - component.max() / component.sum()


def score_splits(counts, weights, edges, features):
    """Every threshold of every feature, with its objective terms."""
    values = counts * VARIANCE_WEIGHTS
    total = weights.sum()
    mean = (weights @ values) / total
    parent_ss = float(weights @ ((values - mean) ** 2).sum(axis=1))
    candidates = []
    for name, (sum_of, description) in features.items():
        feature = counts @ vector(sum_of)
        order = np.argsort(feature, kind="stable")
        f, w, y = feature[order], weights[order], values[order]
        s0, s1 = np.cumsum(w), np.cumsum(w[:, None] * y, axis=0)
        s2 = np.cumsum(w * (y ** 2).sum(axis=1))
        cuts = np.flatnonzero(np.diff(f)) # Last row of each "f <= threshold" prefix.
        for cut in cuts:
            low_weight = s0[cut]
            share = low_weight / total
            if not MIN_SHARE <= share <= 1 - MIN_SHARE:
                continue
            high_weight = total - low_weight
            low_ss = s2[cut] - (s1[cut] ** 2).sum() / low_weight
            high_s1 = s1[-1] - s1[cut]
            high_ss = (s2[-1] - s2[cut]) - (high_s1 ** 2).sum() / high_weight
            threshold = int(f[cut])
            low = feature <= threshold
            fragmented = (low_weight * fragmented_share(low, weights, edges) +
                          high_weight * fragmented_share(~low, weights, edges)) / total
            terms = {"variance": float((low_ss + high_ss) / parent_ss),
                     "size_imbalance": float(((low_weight - high_weight) / total) ** 2),
                     "fragmented_share": float(fragmented)}
            candidates.append({"feature": name, "description": description, "threshold": threshold,
                               "a_positions": int(low_weight), "b_positions": int(high_weight),
                               "a_inventories": int(low.sum()), "b_inventories": int((~low).sum()),
                               **terms, "objective": sum(OBJECTIVE[key] * terms[key] for key in OBJECTIVE)})
    return sorted(candidates, key=lambda row: row["objective"]), parent_ss


def describe(test, description):
    low, high = test["min"], test["max"]
    if low is not None and high is not None:
        return f"{low} ≤ {description.lower()} ≤ {high}" if low != high else f"{description} = {low}"
    return f"{description} ≤ {high}" if high is not None else f"{description} ≥ {low}"


def highest_error_cluster(run, rules):
    errors = {}
    for cluster in rules["clusters"]:
        key = cluster["cluster"]
        name = f"cluster-{key:02d}" if isinstance(key, int) else f"cluster-{key}"
        try:
            progress = json.loads((Path(run) / name / "progress.json").read_text())
        except FileNotFoundError:
            continue
        if progress.get("status") == "completed" and progress.get("value_score_mae") is not None:
            errors[key] = progress["value_score_mae"]
    if not errors:
        raise ValueError(f"No completed clusters with a score error in {run}.")
    key = max(errors, key=errors.get)
    return key, errors[key], errors


def split(args):
    rules = json.loads(Path(args.rules).read_text())
    counts, weights = load_inventories(args.inventories)
    membership = matches(rules, counts)
    if not (membership.sum(axis=1) == 1).all():
        raise ValueError("The input rules must assign every inventory to exactly one cluster.")
    errors = {}
    if args.cluster is None:
        parent, parent_error, errors = highest_error_cluster(args.from_run, rules)
    else:
        parent = int(args.cluster) if str(args.cluster).isdigit() else args.cluster
        parent_error = None
    position = next(i for i, cluster in enumerate(rules["clusters"]) if cluster["cluster"] == parent)
    original = rules["clusters"][position]
    if len(original["criteria"]) + 1 > MAX_TESTS:
        raise ValueError(f"Cluster {parent} already has {len(original['criteria'])} tests; the limit is {MAX_TESTS}.")
    member = membership[:, position]
    parent_counts, parent_weights = counts[member], weights[member]
    edges = capture_edges(parent_counts)
    features = candidate_features()
    candidates, parent_ss = score_splits(parent_counts, parent_weights, edges, features)
    if not candidates:
        raise ValueError(f"No threshold leaves both halves of cluster {parent} with ≥ {MIN_SHARE:.0%} of its positions.")
    best = candidates[0]

    # Reuse an existing formula with the same weights, so rule files stay readable.
    sum_of, description = features[best["feature"]]
    name = next((key for key, feature in rules["feature_formulae"].items()
                 if np.array_equal(vector(feature["sum_of"]), vector(sum_of))), best["feature"])
    if name not in rules["feature_formulae"]:
        rules["feature_formulae"][name] = {"description": description, "sum_of": sum_of}
    description = rules["feature_formulae"][name]["description"]
    halves = []
    for suffix, test in (("A", {"feature": name, "min": None, "max": best["threshold"]}),
                         ("B", {"feature": name, "min": best["threshold"] + 1, "max": None})):
        criteria = [*original["criteria"], test]
        halves.append({**{key: value for key, value in original.items() if key not in ("cluster", "criteria", "rule")},
                       "cluster": f"{parent}.{suffix}", "criteria": criteria,
                       "rule": f"{original.get('rule', f'Cluster {parent}')} and {describe(test, description)}",
                       "positions": best[f"{suffix.lower()}_positions"],
                       "inventories": best[f"{suffix.lower()}_inventories"], "split_from": parent})
    rules["clusters"][position:position + 1] = halves
    rules["cluster_count"] = len(rules["clusters"])
    rules.setdefault("splits", []).append({"parent": parent, "rule": original.get("rule"), "objective_weights": OBJECTIVE,
                                           "chosen": best, "parent_score_mae": parent_error})

    check = matches(rules, counts)
    if not (check.sum(axis=1) == 1).all():
        raise ValueError("The split rules do not assign every inventory to exactly one cluster.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "material-clusters.json").write_text(json.dumps(rules, indent=2, ensure_ascii=False) + "\n")
    report = {"parent": parent, "parent_rule": original.get("rule"), "parent_positions": int(parent_weights.sum()),
              "parent_inventories": int(member.sum()), "parent_capture_edges": int(len(edges[0])),
              "parent_fragmented_share": fragmented_share(np.ones(len(parent_counts), bool), parent_weights, edges),
              "parent_score_mae": parent_error, "cluster_errors": errors, "objective_weights": OBJECTIVE,
              "candidates_scored": len(candidates), "chosen": best, "halves": halves, "top_candidates": candidates[:15]}
    (output / "split-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    if args.run is not None:
        prepare_run(Path(args.run), Path(args.from_run), rules, parent, report)
    return report


def prepare_run(run, source, rules, parent, report):
    """New run directory: unchanged clusters are copied from the source run; only the halves train.

    Only the checkpoint and its status files are copied (the data drive does not
    support links); per-cluster row-index caches stay in the source run.
    """
    run.mkdir(parents=True, exist_ok=True)
    for cluster in rules["clusters"]:
        key = cluster["cluster"]
        name = f"cluster-{key:02d}" if isinstance(key, int) else f"cluster-{key}"
        target, copy = source / name, run / name
        if not (target / "last.pt").is_file() or (copy / "last.pt").exists():
            continue
        copy.mkdir()
        for filename in ("last.pt", "progress.json", "config.json"):
            if (target / filename).is_file():
                shutil.copy2(target / filename, copy / filename)
    (run / "split-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def print_report(report):
    best = report["chosen"]
    print(f"Parent cluster {report['parent']}: {report['parent_rule']}")
    print(f"  {report['parent_positions']:,} positions, {report['parent_inventories']:,} inventories, "
          f"{report['parent_capture_edges']:,} capture edges, "
          f"{100 * (1 - report['parent_fragmented_share']):.3f}% connected"
          + (f", final score MAE {report['parent_score_mae']:.4f}" if report["parent_score_mae"] else ""))
    print(f"  {report['candidates_scored']} candidate splits scored; best ten:")
    print("    objective  variance  imbalance  fragmented   A share  split")
    for row in report["top_candidates"][:10]:
        share = row["a_positions"] / (row["a_positions"] + row["b_positions"])
        print(f"    {row['objective']:9.4f}  {row['variance']:8.4f}  {row['size_imbalance']:9.4f}  "
              f"{row['fragmented_share']:10.5f}  {share:7.1%}  {row['description']} ≤ {row['threshold']}")
    for half in report["halves"]:
        print(f"  {half['cluster']}: {half['positions']:,} positions · {half['rule']}")
