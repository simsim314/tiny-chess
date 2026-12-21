from argparse import Namespace
import gzip
import json
import shutil
import signal
import threading
from urllib.request import Request, urlopen

import chess
import torch

from chess_tiny.data import parse_pgns
from chess_tiny.dashboard import create_server
from chess_tiny.experiments.deep_train import train_deep
from chess_tiny.predict import load_model, rank_legal_moves


def options(tmp_path, name, **overrides):
    data = tmp_path / "data.npz"
    if not data.exists():
        pgn = tmp_path / "games.pgn"
        pgn.write_text('[Event "White"]\n[White "simsim314"]\n[Black "Other"]\n\n1. e4 e5 2. Nf3 Nc6 *\n\n'
                       '[Event "Black"]\n[White "Other"]\n[Black "simsim314"]\n\n1. d4 d5 2. c4 e6 *\n')
        parse_pgns([pgn], data)
    values = dict(data=data, output=tmp_path / name, epochs=2, batch_size=2,
                  lr=None, seed=314, threads=1, device="cpu", max_batches=0,
                  no_fullmove=False, cache_positions=4, log_every=1,
                  checkpoint_seconds=300, resume=None)
    values.update(overrides)
    return Namespace(**values)


def test_standalone_destination_trains_on_all_recorded_sources_without_a_source_model(tmp_path):
    args = options(tmp_path, "destination", architecture="destination-resnet32", epochs=1, destination_side_lr=0.0001)
    train_deep(args)
    path = args.output / "last.pt"
    saved = torch.load(path, weights_only=True, mmap=True)
    setup, metrics = saved["setup"], saved["metrics"]
    assert setup["config"]["destination_blocks"] == 8 and setup["config"]["destination_side_block"] == 3
    assert setup["destination_head_weights"] == {"original": 1.0, "side": 0.1}
    assert setup["destination_loss_weights"] == {"recorded": 0.5, "legality": 0.5}
    assert "source_init" not in setup and "legal_list" not in metrics
    assert metrics["destination"]["labelled_positions"] == metrics["train_samples"] == 4
    assert all(name.startswith("destination_") for name in saved["model"])
    (args.output / "next-training.json").write_text(json.dumps({
        "resume": str(path.resolve()), "global_step": saved["global_step"], "destination_objective": "legality",
    }))
    args.resume, args.epochs = path, 2
    train_deep(args)
    assert json.loads((args.output / "progress.json").read_text())["positions_trained"] == 8
    assert json.loads((args.output / "config.json").read_text())["destination_loss_weights"] == {"legality": 1.0}


def test_deep_training_all_positions_metrics_checkpoints_and_inference(tmp_path, monkeypatch):
    from chess_tiny import deep_train
    original, writes = deep_train.atomic_checkpoint, []

    def capture(path, checkpoint):
        writes.append(path.name)
        original(path, checkpoint)

    monkeypatch.setattr(deep_train, "atomic_checkpoint", capture)
    args = options(tmp_path, "run")
    train_deep(args)
    assert writes == ["last.pt"]
    progress = json.loads((args.output / "progress.json").read_text())
    assert progress["status"] == "completed" and progress["positions_trained"] == 8
    assert 0 <= progress["illegal_probability_mass"] <= 1
    assert 0 <= progress["training"]["move_accuracy"] <= 1
    assert "exits" not in progress
    assert abs(progress["train_loss"] - progress["prediction_loss"] - progress["legality_loss"]) < 1e-5
    saved = torch.load(args.output / "last.pt", weights_only=True)
    assert saved["setup"]["architecture"] == "deep36"
    assert saved["setup"]["schedule"][-1] == [32, 36]
    assert saved["setup"]["config"]["feedback"] == "board"
    assert saved["setup"]["parameters"] == 204640
    assert all(weight > 0 for weight in saved["setup"]["prediction_weights"])
    assert saved["epoch"] == 2 and saved["global_step"] == 4
    assert not any("validation" in key for key in saved["setup"])
    model = load_model(args.output / "last.pt")
    assert model.architecture == "deep36"
    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    predictions = rank_legal_moves(model, board, top_k=100)
    moves = [chess.Move.from_uci(record["uci"]) for record in predictions]
    assert all(move in board.legal_moves and move.promotion in (None, chess.QUEEN) for move in moves)
    assert abs(sum(record["probability_among_legal_moves"] for record in predictions) - 1) < 1e-6


def test_deep_mid_epoch_resume_reproduces_uninterrupted_weights(tmp_path, monkeypatch):
    from chess_tiny import deep_train
    original = deep_train.atomic_checkpoint
    mid = tmp_path / "mid.pt"

    def capture(path, checkpoint):
        original(path, checkpoint)
        if checkpoint["epoch_state"] and not mid.exists():
            shutil.copyfile(path, mid)

    monkeypatch.setattr(deep_train, "atomic_checkpoint", capture)
    whole = options(tmp_path, "whole", checkpoint_seconds=1e-9)
    train_deep(whole)
    partial = torch.load(mid, weights_only=True)
    assert partial["epoch"] == 0 and partial["epoch_state"]["offset"] == 2
    resumed = options(tmp_path, "resumed", resume=mid)
    train_deep(resumed)
    expected, actual = load_model(whole.output / "last.pt"), load_model(resumed.output / "last.pt")
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(value, actual.state_dict()[key], rtol=0, atol=0)


def test_deep_graceful_stop_and_resume_at_epoch_end_without_repeating_batch(tmp_path, monkeypatch):
    from chess_tiny import deep_train
    original = deep_train.deeply_supervised_loss

    def stop_after_loss(*args):
        result = original(*args)
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return result

    args = options(tmp_path, "stopped", epochs=1, batch_size=4)
    with monkeypatch.context() as patch:
        patch.setattr(deep_train, "deeply_supervised_loss", stop_after_loss)
        train_deep(args)
    state = torch.load(args.output / "last.pt", weights_only=True)
    assert state["epoch"] == 0 and state["epoch_state"]["offset"] == 4
    args.resume = args.output / "last.pt"
    train_deep(args)
    state = torch.load(args.output / "last.pt", weights_only=True)
    assert state["epoch"] == 1 and state["positions_trained"] == 4 and state["global_step"] == 1
    assert json.loads((args.output / "progress.json").read_text())["status"] == "completed"


def test_prepared_deep_dashboard_does_not_start_training_or_create_run_files(tmp_path):
    run = tmp_path / "not_started"
    server = create_server(run, port=0, architecture="deep36")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/state") as response:
            payload = json.load(response)
        request = Request(f"http://127.0.0.1:{server.server_port}/api/state", headers={"Accept-Encoding": "gzip, deflate"})
        with urlopen(request) as response:
            assert response.headers["Content-Encoding"] == "gzip"
            assert json.loads(gzip.decompress(response.read())) == payload
        assert payload["config"]["architecture"] == "deep36"
        assert payload["progress"] == {} and payload["epochs"] == []
        assert not run.exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_source_training_preserves_optimizer_history_and_independent_rates(tmp_path):
    from chess_tiny.legal_list import LegalListSource32

    baseline = options(tmp_path, "baseline", epochs=1, architecture="legal-list-wide")
    train_deep(baseline)
    source = options(tmp_path, "source", epochs=1, architecture="legal-list-source32",
                     legal_list_init=baseline.output / "last.pt")
    train_deep(source)
    source.resume, source.legal_list_init = source.output / "last.pt", None
    previous = torch.load(source.resume, weights_only=True)
    early, *legality, tail = previous["optimizer"]["param_groups"]
    assert len(tail["params"]) == 15 * 4 + 2
    early_slots, tail_slots = iter(early["params"]), iter(tail["params"])
    # Reconstruct the single source optimizer group used by older checkpoints.
    all_slots = [next(early_slots if name.startswith(("layers.0.", "position.", "own_squares.")) else tail_slots)
                 for name, _ in LegalListSource32().source.named_parameters()]
    previous["optimizer"]["param_groups"] = [{**early, "params": all_slots}, *legality]
    torch.save(previous, source.resume)
    del previous
    source.epochs, source.lr = 2, 0.0005
    source.source_recorded_weight = 0.1
    source.source_tail_lr = 0.0001
    train_deep(source)
    snapshot = torch.load(source.resume, weights_only=True)
    rates = {"source_branch": 0.0005, "position_encoder": 0.0001,
             "original_blocks": 0.000001, "legality_decoder": 0.00001, "source_tail": 0.0001}
    assert snapshot["setup"]["learning_rates"] == rates
    for group in snapshot["optimizer"]["param_groups"]:
        assert group["lr"] == rates[group["name"]]
        step = snapshot["optimizer"]["state"][group["params"][0]]["step"]
        assert step.item() == (4 if group["name"].startswith("source_") else 6)
    metrics = snapshot["metrics"]
    assert snapshot["setup"]["source_loss_weights"] == {"recorded_source": 0.1, "illegal_source": 10.0}
    assert snapshot["setup"]["objective_changed_at_position"] == 4
    assert abs(metrics["train_loss"] - metrics["legal_list_loss"] - 0.1 * metrics["source_loss"]
               - 10 * metrics["source_legality_loss"]) < 1e-5
    assert snapshot["verified_legal_list"]["positions_checked"] == 4
    assert all(0 <= value <= 1 for value in metrics["source"].values())


def test_source_checkpoint_restores_verified_legality_if_candidate_regresses(tmp_path, monkeypatch):
    from chess_tiny import deep_train

    baseline = options(tmp_path, "baseline", epochs=1, architecture="legal-list-wide")
    train_deep(baseline)
    original_path = baseline.output / "last.pt"
    audit_counts = iter((4, 3))

    def audit(*_):
        exact = next(audit_counts)
        return {"positions_checked": 4, "exact_positions": exact, "exact_match": exact / 4}

    monkeypatch.setattr(deep_train, "verify_legal_list", audit)
    args = options(tmp_path, "source", epochs=1, architecture="legal-list-source32", legal_list_init=original_path)
    train_deep(args)

    original = torch.load(original_path, weights_only=True, mmap=True)
    saved = torch.load(args.output / "last.pt", weights_only=True, mmap=True)
    for name, value in original["model"].items():
        torch.testing.assert_close(saved["model"][name], value, rtol=0, atol=0)
    assert saved["verified_legal_list"]["exact_match"] == 1.0
    assert "source.classifier.weight" in saved["model"]
    progress = json.loads((args.output / "progress.json").read_text())
    assert progress["candidate_legal_list"]["exact_match"] == 0.75


def test_parallel_source_head_trains_and_resumes_with_all_original_weights_frozen(tmp_path):
    baseline = options(tmp_path, "baseline", epochs=1, architecture="legal-list-wide")
    train_deep(baseline)
    original = options(tmp_path, "original", epochs=1, architecture="legal-list-source32",
                       legal_list_init=baseline.output / "last.pt", source_recorded_weight=0.001, source_tail_lr=1e-5)
    train_deep(original)
    args = options(tmp_path, "side", epochs=1, architecture="legal-list-source32-side",
                   source_side_init=original.output / "last.pt", lr=1e-5)
    train_deep(args)
    initial = json.loads((args.output / "config.json").read_text())
    assert initial["source_loss_weights"] == {"recorded_source": 0.001, "illegal_source": 10.0}
    args.epochs, args.resume, args.source_side_init = 2, args.output / "last.pt", None
    args.source_recorded_weight = 0
    train_deep(args)

    baseline_state = torch.load(original.output / "last.pt", weights_only=True, mmap=True)
    checkpoint = torch.load(args.resume, weights_only=True, mmap=True)
    for name, expected in baseline_state["model"].items():
        torch.testing.assert_close(checkpoint["model"][name], expected, rtol=0, atol=0)
    setup = checkpoint["setup"]
    assert setup["trainable_parameters"] == 550_464
    assert setup["config"]["source_side_widths"] == [32, 256, 1024, 256, 64]
    assert setup["source_loss_weights"] == {"recorded_source": 0, "illegal_source": 10.0}
    assert checkpoint["verified_legal_list"] == baseline_state["verified_legal_list"]
    metrics = checkpoint["metrics"]
    assert set(metrics["source"]) == {"illegal_rate"} and "source_loss" not in metrics
    assert abs(metrics["train_loss"] - metrics["legal_list_loss"] - 10 * metrics["source_legality_loss"]) < 1e-5
    optimizer = checkpoint["optimizer"]
    assert len(optimizer["param_groups"]) == 1 and optimizer["param_groups"][0]["name"] == "source_side"
    assert len(optimizer["state"]) == 8 and all(state["step"].item() == 4 for state in optimizer["state"].values())

    joint = options(tmp_path, "joint", epochs=3, architecture="legal-list-source32-side",
                    resume=args.resume, unfreeze_source_tail=True)
    train_deep(joint)
    together = torch.load(joint.output / "last.pt", weights_only=True, mmap=True)
    assert together["setup"]["source_head_weights"] == {"original": 1.0, "side": 0.1}
    assert together["setup"]["learning_rates"] == {"source_side": 1e-5, "source_tail": 1e-5}
    assert together["verified_legal_list"] == checkpoint["verified_legal_list"]
    for name, expected in checkpoint["model"].items():
        if name.startswith(("head.", "blocks.", "position.", "source.layers.0.", "source.position.", "source.own_squares.")):
            torch.testing.assert_close(together["model"][name], expected, rtol=0, atol=0)
    result = together["metrics"]
    assert 0 <= result["side_source"]["illegal_rate"] <= 1
    assert abs(result["train_loss"] - result["legal_list_loss"] - 10 * result["source_legality_loss"]
               - result["side_legality_loss"]) < 1e-5
    for group in together["optimizer"]["param_groups"]:
        step = together["optimizer"]["state"][group["params"][0]]["step"].item()
        assert step == (6 if group["name"] == "source_side" else 4)

    dest = options(tmp_path, "destination", epochs=1, architecture="legal-list-destination32",
                   destination_init=joint.output / "last.pt")
    train_deep(dest)
    dest.epochs, dest.resume, dest.destination_init = 2, dest.output / "last.pt", None
    legacy = torch.load(dest.resume, weights_only=True)
    small, side = legacy["optimizer"]["param_groups"]
    legacy["optimizer"]["param_groups"] = [{**small, "params": small["params"] + side["params"]}]
    legacy["setup"]["learning_rates"].pop("destination_side")
    torch.save(legacy, dest.resume)
    del legacy
    train_deep(dest)
    destination = torch.load(dest.resume, weights_only=True, mmap=True)
    assert destination["setup"]["config"]["destination_blocks"] == 2
    assert destination["setup"]["config"]["destination_side_widths"] == [32, 256, 1024, 256, 64]
    assert destination["setup"]["config"]["destination_source_conditioning"] == "softmax_weighted_board"
    assert destination["setup"]["destination_objective"] == "mixed"
    assert destination["setup"]["destination_loss_weights"] == {"recorded": 0.5, "legality": 0.5}
    assert destination["setup"]["learning_rates"] == {"destination": 0.001, "destination_side": 0.001}
    for name, expected in together["model"].items():
        torch.testing.assert_close(destination["model"][name], expected, rtol=0, atol=0)
    dest_metrics = destination["metrics"]
    dest_result = dest_metrics["destination"]
    assert 0 <= dest_result["matched_source_positions"] <= dest_result["eligible_positions"]
    assert abs(dest_result["loss"] - 0.5 * (dest_result["recorded_loss"] + dest_result["legality_loss"])) < 1e-6
    assert abs(dest_result["side_loss"] - 0.5 * (dest_result["side_recorded_loss"] + dest_result["side_legality_loss"])) < 1e-6
    assert 0 <= dest_metrics["destination"]["eligible_positions"] <= 4
    assert abs(dest_metrics["train_loss"] - dest_metrics["destination"]["loss"]
               - 0.1 * dest_metrics["destination"]["side_loss"]) < 1e-6
    assert "source_loss" not in dest_metrics
    dest.epochs, dest.destination_recorded_weight = 3, 0.01
    train_deep(dest)
    reweighted = torch.load(dest.resume, weights_only=True, mmap=True)
    assert reweighted["setup"]["destination_loss_weights"] == {"recorded": 0.01, "legality": 1.0}
    assert reweighted["setup"]["objective_changed_at_position"] == 8
    metrics = reweighted["metrics"]["destination"]
    assert abs(metrics["loss"] - (0.01 * metrics["recorded_loss"] + metrics["legality_loss"])) < 1e-6
    assert abs(metrics["side_loss"] - (0.01 * metrics["side_recorded_loss"] + metrics["side_legality_loss"])) < 1e-6
    dest.epochs, dest.destination_objective, dest.destination_recorded_weight = 4, "legality", None
    dest.destination_side_lr = 0.0001
    train_deep(dest)
    legality = torch.load(dest.resume, weights_only=True, mmap=True)
    assert legality["setup"]["destination_loss_weights"] == {"legality": 1.0}
    assert legality["setup"]["learning_rates"] == {"destination": 0.001, "destination_side": 0.0001}
    for group in legality["optimizer"]["param_groups"]:
        assert legality["optimizer"]["state"][group["params"][0]]["step"].item() == 8
    assert "accuracy" not in legality["metrics"]["destination"]
