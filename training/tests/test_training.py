from argparse import Namespace
import io
import json
from pathlib import Path
import shutil
import signal
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
import torch

from chess_tiny.data import parse_pgns
from chess_tiny.dashboard import ChartHistory, create_server, read_history
from chess_tiny.predict import load_model
from chess_tiny.train import train


def options(tmp_path, name, **overrides):
    pgn = tmp_path / "game.pgn"
    pgn.write_text('[Event "Test"]\n[White "simsim314"]\n[Black "Other"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. d3 d6 *\n')
    data = tmp_path / "data.npz"
    if not data.exists():
        parse_pgns([pgn], data)
    values = dict(data=data, output=tmp_path / name, epochs=3, batch_size=2,
                  lr=0.003, weight_decay=0.0001, max_batches=0, threads=1,
                  seed=314, device="cpu", no_fullmove=False, log_every=1,
                  legality_samples=2, resume=None, checkpoint_seconds=300)
    values.update(overrides)
    return Namespace(**values)


def test_all_positions_training_accuracy_legality_and_timed_saves(tmp_path, monkeypatch):
    from chess_tiny import train as module
    writes = []
    original = module.atomic_checkpoint

    def capture(path, checkpoint):
        writes.append(path.name)
        original(path, checkpoint)

    monkeypatch.setattr(module, "atomic_checkpoint", capture)
    args = options(tmp_path, "run")
    train(args)
    assert writes == ["last.pt", "best.pt"]  # Short runs save only at completion.
    progress = json.loads((args.output / "progress.json").read_text())
    assert progress["status"] == "completed"
    assert progress["positions_trained"] == 12
    assert progress["unique_positions"] == 4
    assert progress["legality"]["selected_legal_rate"] == 1
    assert progress["legality"]["recorded_legal_count"] == 2
    records = [json.loads(line) for line in (args.output / "metrics.jsonl").read_text().splitlines()]
    assert len(records) == 3
    assert all(record["train_samples"] == 4 and "validation" not in record for record in records)
    assert all(0 <= record["training"]["move_accuracy"] <= 1 for record in records)
    load_model(args.output / "last.pt")


def test_mid_epoch_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    from chess_tiny import train as module
    original = module.atomic_checkpoint
    mid = tmp_path / "mid.pt"

    def capture(path, checkpoint):
        original(path, checkpoint)
        if path.name == "last.pt" and checkpoint["epoch_state"] and not mid.exists():
            shutil.copyfile(path, mid)

    monkeypatch.setattr(module, "atomic_checkpoint", capture)
    uninterrupted = options(tmp_path, "uninterrupted", epochs=2, checkpoint_seconds=1e-9)
    train(uninterrupted)
    saved = torch.load(mid, weights_only=True)
    assert saved["epoch"] == 0 and saved["epoch_state"]["offset"] == 2
    resumed = options(tmp_path, "resumed", epochs=2, resume=mid)
    train(resumed)
    expected = load_model(uninterrupted.output / "last.pt").state_dict()
    actual = load_model(resumed.output / "last.pt").state_dict()
    for key in expected:
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    checkpoint = torch.load(resumed.output / "last.pt", weights_only=True)
    assert checkpoint["positions_trained"] == 8


def test_dashboard_serves_live_metrics_and_blocks_other_files(tmp_path):
    (tmp_path / "progress.json").write_text(json.dumps({"status": "training", "positions_trained": 123}))
    (tmp_path / "metrics.jsonl").write_text('{"epoch":1}\n{"epoch":')
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url + "/") as response:
            assert response.status == 200 and b"Training room" in response.read()
        with urlopen(url + "/app.js") as response:
            assert response.status == 200
        with urlopen(url + "/api/state") as response:
            payload = json.load(response)
        assert payload["progress"]["positions_trained"] == 123
        assert payload["epochs"] == [{"epoch": 1}]
        with pytest.raises(HTTPError) as error:
            urlopen(url + "/../README.md")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_graceful_stop_saves_current_batch_and_restores_signal_handler(tmp_path, monkeypatch):
    from chess_tiny import train as module
    original = module.correct_predictions
    handler_before = signal.getsignal(signal.SIGTERM)

    def stop_after_prediction(*args):
        result = original(*args)
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return result

    monkeypatch.setattr(module, "correct_predictions", stop_after_prediction)
    args = options(tmp_path, "stopped")
    train(args)
    progress = json.loads((args.output / "progress.json").read_text())
    assert progress["status"] == "interrupted"
    checkpoint = torch.load(args.output / "last.pt", weights_only=True)
    assert checkpoint["positions_trained"] == 2
    assert checkpoint["epoch_state"]["offset"] == 2
    assert signal.getsignal(signal.SIGTERM) == handler_before


def test_dashboard_history_reads_only_recent_bytes():
    content = b"".join((json.dumps({"epoch": i, "note": "a" * 200}) + "\n").encode()
                       for i in range(20000))
    content += b'{"epoch":'
    bytes_read = 0

    class CountedFile(io.BytesIO):
        def read(self, size=-1):
            nonlocal bytes_read
            result = super().read(size)
            bytes_read += len(result)
            return result

    source = Namespace(open=lambda mode: CountedFile(content))
    assert [record["epoch"] for record in read_history(source, limit=4)] == [19997, 19998, 19999]
    assert bytes_read < len(content) / 10


def test_dashboard_keeps_rl_loss_and_raw_illegal_plot_data(tmp_path):
    record = {"step": 10, "positions_trained": 1280, "train_loss": 0.75,
              "raw_illegal_rate": 0.625, "from_loss": 0.25, "to_loss": 0.5}
    (tmp_path / "config.json").write_text(json.dumps({"training_stage": "legality_rl"}))
    for name in ("metrics.jsonl", "events.jsonl"):
        (tmp_path / name).write_text(json.dumps(record) + "\n")
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/state") as response:
            payload = json.load(response)
        assert payload["epochs"] == [record]
        assert payload["events"] == [record]
        assert payload["latest_epoch"] == record
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_dashboard_chart_history_preserves_long_run_coverage(tmp_path):
    path = tmp_path / "metrics.jsonl"
    with path.open("w") as handle:
        for step in range(1, 20002):
            handle.write(json.dumps({"step": step, "positions_trained": step * 128,
                                     "train_loss": 0.5, "raw_illegal_rate": 0.25}) + "\n")
    history = ChartHistory(path)
    points, latest = history.read()
    assert points[0]["step"] == 1
    assert points[-1]["step"] == 20001
    assert len(points) == 202
    assert latest["positions_trained"] == 20001 * 128
    assert history.offset == path.stat().st_size
    with path.open("a") as handle:
        handle.write(json.dumps({"step": 20002, "positions_trained": 20002 * 128}) + "\n")
    points, latest = history.read()
    assert points[0]["step"] == 1 and points[-1]["step"] == 20002
    assert latest["step"] == 20002 and len(points) == 202


def test_dashboard_chart_history_handles_partial_writes_and_resume_truncation(tmp_path):
    path = tmp_path / "metrics.jsonl"
    first = json.dumps({"step": 1, "positions_trained": 128}) + "\n"
    second = json.dumps({"step": 2, "positions_trained": 256}) + "\n"
    path.write_text(first + second[:8])
    history = ChartHistory(path)
    assert history.read()[1]["step"] == 1
    assert history.offset == len(first.encode())
    with path.open("a") as handle:
        handle.write(second[8:])
    assert history.read()[1]["step"] == 2
    path.write_text(json.dumps({"step": 1, "positions_trained": 128}) + "\n")
    points, latest = history.read()
    assert latest["step"] == 1 and len(points) == 1
