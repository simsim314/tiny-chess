"""Read-only localhost dashboard for a training run, with no extra dependencies."""

from datetime import datetime, timezone
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from os import fstat
from pathlib import Path
import threading


ASSETS = Path(__file__).with_suffix("")
CHART_KEYS = ("epoch", "step", "global_step", "positions_trained", "updated_at", "train_loss", "training",
              "raw_illegal_rate", "raw_from_illegal_rate", "raw_to_illegal_rate_given_valid_from",
              "personal_move_accuracy",
              "main_source_loss", "main_to_loss", "main_raw_from_illegal_rate", "main_raw_to_illegal_rate",
              "source_branch_illegal_rates", "destination_branch_illegal_rates",
              "source_branch_losses", "destination_branch_losses",
              "auxiliary_weight",
              "previous_policy_loss", "previous_policy_weight",
              "imitation_weight", "source_only_loss",
              "legal_probability", "from_loss", "to_loss", "illegal_probability_mass",
              "prediction_loss", "legality_loss", "legal_list", "source", "source_loss", "source_legality_loss",
              "side_source", "side_legality_loss", "destination", "positions", "baseline_illegal", "baseline_side_illegal",
              "parallel_illegal", "main_illegal", "training_stage", "reconstruction", "validation", "ema_probe",
              "weight_average_probe", "value_delta_mae", "value_delta_accuracy",
              "value_score_mae", "value_score_accuracy", "cross_cluster_pairs",
              "pair_mae", "pair_order_accuracy", "score_mae", "effective_experts", "experts_per_board", "bin_cross_entropy",
              "holdout_pair_mae", "holdout_score_mae", "holdout_pair_order_accuracy", "recent_positions_per_second",
              "rl_steps", "games_played", "labelled_moves", "game_score", "recent_games", "elo", "game_win_rate", "game_draw_rate",
              "game_loss_rate", "game_regret", "game_best_move", "game_mistake_rate", "game_blunder_rate",
              "game_holdout_regret", "game_holdout_best_move", "mistake_pair_mae", "mistake_order_accuracy",
              "replay_pair_mae", "phase", "side_bce", "side_loss", "side_pair_mae", "side_holdout_best_move",
              "side_holdout_regret", "side_holdout_pair_mae", "route_bias_spread",
              "play_elo", "play_elo_running", "best_elo", "play_games", "play_score", "play_regret", "play_side_regret", "play_value_regret",
              "play_best_chosen", "play_best_in_value_moves",
              "side_top1", "side_top2", "side_top4", "side_top8", "side_rank_hinge", "side_rank_weight", "side_rank_share",
              "value_pick_hinge", "value_pick_weight", "value_pick_share", "value_pick_best",
              "side_holdout_top2", "side_holdout_top4", "side_holdout_top8", "holdout_top2", "holdout_top4", "holdout_top8",
              "cycle", "cycles_completed", "cycle_score", "cycle_regret", "cycle_mistakes_fixed", "window_mistakes_fixed",
              *(f"{base}{scope}_{metric}" for base in ("", "base_") for scope in ("chunk", "holdout")
                for metric in ("loss", "best_move", "regret")))


def cluster_name(key):
    return f"cluster-{key:02d}" if isinstance(key, int) else f"cluster-{key}"


def cluster_order(key):
    head, _, tail = str(key).partition(".")
    return int(head), tail


def compact(records):
    return [{key: record[key] for key in CHART_KEYS if key in record} for record in records]


class ChartHistory:
    """Incrementally read metrics, retaining long-run coverage and the latest point.

    Keep each supervised epoch, and one point per 100 RL updates. Recent events
    supply finer detail, without re-reading an ever-growing per-update log.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.identity = None
        self.offset = 0
        self.points = []
        self.latest = {}

    def read(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self.identity, self.offset, self.points, self.latest = None, 0, [], {}
            return [], {}
        identity = (stat.st_dev, stat.st_ino)
        if identity != self.identity or stat.st_size < self.offset:
            self.identity, self.offset, self.points, self.latest = identity, 0, [], {}
        if stat.st_size > self.offset:
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                while line := handle.readline():
                    # Leave an unfinished record for the next request.
                    if not line.endswith(b"\n"):
                        break
                    self.offset = handle.tell()
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    self.latest = record
                    step = record.get("step")
                    if not self.points or step is None or step % 100 == 0:
                        self.points.extend(compact([record]))
        points = list(self.points)
        key = "step" if "step" in self.latest else "epoch"
        if self.latest and (not points or points[-1].get(key) != self.latest.get(key)):
            points.extend(compact([self.latest]))
        return points, self.latest


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def read_history(path, limit=2000):
    if limit <= 0:
        return []
    try:
        # Read only the tail: a long run can produce hundreds of MB of logs.
        with path.open("rb") as handle:
            position = handle.seek(0, 2)
            blocks, newlines = [], 0
            while position and newlines <= limit:
                length = min(position, 65536)
                position -= length
                handle.seek(position)
                block = handle.read(length)
                blocks.append(block)
                newlines += block.count(b"\n")
        lines = b"".join(reversed(blocks)).splitlines()[-limit:]
    except FileNotFoundError:
        return []
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # The writer may still be appending the last line.
    return records


def create_server(run, port=8765, architecture=None):
    run = Path(run).resolve()
    generation = architecture == "king-capture-data"
    history_lock = threading.Lock()
    history = ChartHistory(run / "metrics.jsonl")

    def epoch_history(directory):
        nonlocal history
        with history_lock:
            if history.path.parent != directory:
                history = ChartHistory(directory / "metrics.jsonl")
            return history.read()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = self.path.split("?", 1)[0]
            compressed = False
            if route == "/api/state" and generation:
                progress_path = run / "progress.json"
                try:
                    with progress_path.open() as stream:
                        progress = json.load(stream)
                        updated = fstat(stream.fileno()).st_mtime
                except (FileNotFoundError, json.JSONDecodeError):
                    progress, updated = {}, None
                body = json.dumps({"progress": progress, "updated_unix": updated}).encode()
                content_type = "application/json"
            elif route == "/api/state":
                series = read_json(run / "piece-count-series.json", {})
                material_series = read_json(run / "material-cluster-series.json", {})
                active = (series or material_series).get("active")
                directory = run / active if active else run
                progress = read_json(directory / "progress.json", {})
                age = None
                if progress.get("updated_at"):
                    age = (datetime.now(timezone.utc) - datetime.fromisoformat(progress["updated_at"])).total_seconds()
                epochs, latest = epoch_history(directory)
                config = read_json(directory / "config.json", {})
                if not config and architecture in ("deep36", "deep68", "deep68-wide", "legal-list10", "legal-list-probe", "legal-list-wide", "legal-list-source32", "legal-list-source32-side", "legal-list-destination32", "destination-resnet32"):
                    # A waiting view supplies architecture labels, never invented metrics.
                    config = {"architecture": architecture, "training_stage": "deep_supervised"}
                payload = {"progress": progress, "config": config,
                           "epochs": epochs, "latest_epoch": latest,
                           "events": compact(read_history(directory / "events.jsonl", limit=3000)),
                           "heartbeat_age_seconds": age}
                elo_history = directory / (config.get("play") or {}).get("folder", "play") / "elo-history.jsonl"
                if elo_history.exists():  # Side-net games: the rating over the last 500 games, every 100.
                    payload["play_elo_history"] = [json.loads(line) for line in elo_history.read_text().splitlines()
                                                   if line.strip()]
                if series:
                    payload["piece_count_series"] = series
                if material_series:
                    payload["material_cluster_series"] = material_series
                    results = []
                    for cluster in sorted(material_series["completed"], key=cluster_order):
                        result = read_json(run / cluster_name(cluster) / "progress.json", {})
                        if result.get("status") == "completed" and result.get("value_score_mae") is not None:
                            results.append({"cluster": cluster, "final_score_mae": result["value_score_mae"]})
                    split = read_json(run / "split-report.json", {})
                    if split.get("parent_score_mae") is not None:
                        # The parent's error sits just above its halves for comparison.
                        halves = [i for i, row in enumerate(results) if str(row["cluster"]).startswith(f"{split['parent']}.")]
                        results.insert(halves[0] if halves else len(results),
                                       {"cluster": f"{split['parent']} · before split", "final_score_mae": split["parent_score_mae"]})
                    payload["material_cluster_results"] = results
                if config.get("architecture") == "expert-stockfish-rl":
                    payload["cycles"] = read_history(directory / "cycles.jsonl", limit=20)
                if config.get("architecture") == "stockfish-side-finetune":
                    payload["validation"] = read_json(run / "validation.json", {})
                    payload["validation_history"] = read_history(run / "validation.jsonl", limit=1000)
                if progress.get("status") == "interrupted":
                    pending = read_json(run / "next-training.json", {})
                    if pending and pending.get("global_step") == progress.get("global_step"):
                        payload["next_training"] = pending
                body, content_type = json.dumps(payload).encode(), "application/json"
                accepted = self.headers.get("Accept-Encoding", "").lower().split(",")
                compressed = any(encoding.strip() == "gzip" for encoding in accepted)
                if compressed:
                    body = gzip.compress(body, compresslevel=3)
            elif route in ("/", "/index.html", "/app.js", "/chart-range.js", "/style.css"):
                name = "index.html" if route == "/" else route[1:]
                if generation and name == "index.html":
                    name = "generation.html"
                body = (ASSETS / name).read_bytes()
                content_type = {"html": "text/html", "js": "text/javascript", "css": "text/css"}[name.rsplit(".", 1)[1]]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            if route == "/api/state":
                self.send_header("Vary", "Accept-Encoding")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(run, port=8765, architecture=None):
    server = create_server(run, port, architecture)
    title = "Dataset generation dashboard" if architecture == "king-capture-data" else "Training dashboard"
    print(f"{title}: http://127.0.0.1:{server.server_port} (run: {Path(run).resolve()})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
