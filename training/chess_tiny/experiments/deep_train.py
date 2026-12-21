"""Train board-attention models and report final-output metrics."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import threading
import time

import torch

from ..auxiliary_legality import AuxiliaryLegality, DEFAULT_HIDDEN_WIDTH
from ..data import FEATURE_KEYS
from ..deep_model import DeepChess, training_model_config
from .deep_loss import deeply_supervised_loss, exit_weights, loss_metrics
from .legality_cache import ProcessLegalityCache
from ..legal_list import (
    GivenSourceDestination32, LegalListChess, LegalListDestination32, LegalListProbe, LegalListSource32,
    LegalListSourceSide32, LegalListWide, destination_square_loss, given_source_destination_loss,
    legal_list_counts, legal_list_loss, legal_list_quality_penalties,
    recorded_destination_loss, source_square_losses,
)
from ..monitor import Monitor, write_json
from ..train import atomic_checkpoint, load_data, trim_history


METRICS = ("train_loss", "prediction_loss", "legality_loss", "illegal_probability_mass",
           "raw_illegal_rate", "raw_from_illegal_rate", "move_accuracy")
LEGALITY_GROUPS = {"position_encoder", "original_blocks", "legality_decoder"}


def train_deep(args):
    stopped = threading.Event()
    handlers = {sig: signal.signal(sig, lambda *_: stopped.set())
                for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return _train(args, stopped)
    except BaseException as error:
        path = args.output / "progress.json"
        if path.exists():
            monitor = Monitor(args.output)
            monitor.state = json.loads(path.read_text())
            if monitor.state.get("pid") == os.getpid():
                monitor.update({"status": "failed", "error": str(error)})
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


@torch.no_grad()
def verify_legal_list(model, data, oracle, batch_size, device):
    """Measure a fixed set of weights against every training position."""
    positions = len(data["turn"])
    matched = predicted = legal_moves = exact = 0
    for indices, legal in oracle.batches(torch.arange(positions), batch_size, device):
        batch = {key: data[key].index_select(0, indices).to(device) for key in FEATURE_KEYS}
        counts = legal_list_counts(model.head(model.encode(batch)), legal)
        matched += counts[0]
        predicted += counts[1]
        legal_moves += counts[2]
        exact += counts[3]
    return {"positions_checked": positions, "exact_positions": exact, "exact_match": exact / positions,
            "precision": matched / max(predicted, 1), "recall": matched / max(legal_moves, 1)}


def restore_original_optimizer(optimizer, original_parameters, state):
    groups = state["param_groups"]
    if len(groups) == 1:
        original = torch.optim.Adam(original_parameters)
    else:
        # Strip the source parameters while preserving the legality Adam moments.
        groups = [group for group in groups if group["name"] in LEGALITY_GROUPS]
        state = {"param_groups": groups, "state": {key: state["state"][key]
                 for group in groups for key in group["params"] if key in state["state"]}}
        original = torch.optim.Adam([{"params": group["params"]} for group in optimizer.param_groups
                                     if group["name"] in LEGALITY_GROUPS])
    original.load_state_dict(state)
    for parameter in original_parameters:
        optimizer.state.pop(parameter, None)
    optimizer.state.update(original.state)


def split_source_optimizer_state(state, source_parameters, tail_ids):
    """Preserve Adam state when loading a checkpoint with one source parameter group."""
    groups = state["param_groups"]
    if any(group["name"] == "source_tail" for group in groups):
        return state
    source_group = groups[0]
    assert source_group["name"] == "source_branch"
    parameter_slots = list(zip(source_group["params"], source_parameters, strict=True))
    early = [slot for slot, parameter in parameter_slots if id(parameter) not in tail_ids]
    tail = [slot for slot, parameter in parameter_slots if id(parameter) in tail_ids]
    return {**state, "param_groups": [{**source_group, "params": early}, *groups[1:],
                                      {**source_group, "name": "source_tail", "params": tail}]}


def join_source_optimizer_state(side_state, original_state):
    """Keep both Adam histories while allocating distinct state slots for the two groups."""
    tail = next(group for group in original_state["param_groups"] if group["name"] == "source_tail")
    offset = max(side_state["param_groups"][0]["params"]) + 1
    ids = tail["params"]
    return {"param_groups": [*side_state["param_groups"], {**tail, "params": [slot + offset for slot in ids]}],
            "state": {**side_state["state"], **{slot + offset: original_state["state"][slot]
                       for slot in ids if slot in original_state["state"]}}}


def _train(args, stopped):
    lr = 0.001 if args.lr is None else args.lr
    if min(args.epochs, args.batch_size, lr, args.threads, args.log_every,
           args.checkpoint_seconds, args.cache_positions) <= 0 or args.max_batches < 0:
        raise ValueError("Training options must be positive; max batches must be nonnegative.")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run or explicitly resume.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    data, metadata = load_data(args.data)
    size = len(data["turn"])
    if not size:
        raise ValueError("The dataset has no training positions.")
    epoch_size = min(size, args.max_batches * args.batch_size) if args.max_batches else size
    digest = sha256()
    with args.data.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    architecture = getattr(args, "architecture", "deep36")
    use_probe = architecture == LegalListProbe.architecture
    standalone_destination = architecture == GivenSourceDestination32.architecture
    attached_destination = architecture == LegalListDestination32.architecture
    use_destination = standalone_destination or attached_destination
    destination_objectives = {"mixed": "recorded_and_legal_destination_v1",
                              "legality": "conditional_destination_top_choice_v1"}
    destination_defaults = {"mixed": {"recorded": 0.5, "legality": 0.5}, "legality": {"legality": 1.0}}
    use_side = architecture == LegalListSourceSide32.architecture or attached_destination
    use_source = architecture == LegalListSource32.architecture or use_side
    train_shared = use_source and not use_side
    use_wide_decoder = architecture == LegalListWide.architecture or use_probe or use_source
    predict_legal_list = architecture == LegalListChess.architecture or use_wide_decoder
    source_tail_lr = getattr(args, "source_tail_lr", None)
    if source_tail_lr is not None and (not train_shared or not math.isfinite(source_tail_lr) or source_tail_lr <= 0):
        raise ValueError("--source-tail-lr must be finite and positive and is only for legal-list-source32.")
    destination_side_lr = getattr(args, "destination_side_lr", None)
    if destination_side_lr is not None and (not use_destination or not math.isfinite(destination_side_lr) or destination_side_lr <= 0):
        raise ValueError("--destination-side-lr must be finite and positive and requires a destination model.")
    # CPU loading lets Adam move moment buffers onto the model device while
    # leaving its non-capturable step counters on the CPU.
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    destination_mode = getattr(args, "destination_objective", None)
    if destination_mode is not None and not use_destination:
        raise ValueError("--destination-objective requires a destination model.")
    if use_destination and saved and destination_mode is None:
        pending_path = args.output / "next-training.json"
        if pending_path.is_file():
            pending = json.loads(pending_path.read_text())
            if (pending.get("resume") == str(args.resume.resolve())
                    and pending.get("global_step") == saved["global_step"]):
                destination_mode = pending["destination_objective"]
    old_destination_mode = saved["setup"].get("destination_objective", "legality") if use_destination and saved else None
    old_destination_weights = (saved["setup"].get("destination_loss_weights", destination_defaults[old_destination_mode])
                               if old_destination_mode is not None else None)
    if use_destination:
        destination_mode = destination_mode or old_destination_mode or "mixed"
        destination_weights = (old_destination_weights if old_destination_mode == destination_mode
                               else destination_defaults[destination_mode])
    train_recorded_destination = destination_mode == "mixed"
    recorded_weight = getattr(args, "destination_recorded_weight", None)
    if recorded_weight is not None:
        if not train_recorded_destination or not math.isfinite(recorded_weight) or recorded_weight <= 0:
            raise ValueError("--destination-recorded-weight must be finite and positive and requires the mixed destination objective.")
        destination_weights = {"recorded": recorded_weight, "legality": 1.0}
    unfreeze_tail = getattr(args, "unfreeze_source_tail", False)
    if unfreeze_tail and (not use_side or use_destination or saved is None):
        raise ValueError("--unfreeze-source-tail requires a parallel source checkpoint via --resume.")
    joint_checkpoint = use_side and saved is not None and "source_head_weights" in saved["setup"]
    joint_heads = joint_checkpoint or unfreeze_tail or attached_destination
    joint_transition = unfreeze_tail and not joint_checkpoint
    side_head_weight = 0.1
    source_init = getattr(args, "legal_list_init", None)
    side_init = getattr(args, "source_side_init", None)
    destination_init = getattr(args, "destination_init", None)
    hard_destination_source = getattr(args, "destination_hard_source", False)
    if source_init is not None and (not train_shared or saved is not None):
        raise ValueError("--legal-list-init is only for a new legal-list-source32 run.")
    if side_init is not None and (not use_side or use_destination or saved is not None):
        raise ValueError("--source-side-init is only for a new legal-list-source32-side run.")
    if destination_init is not None and (not attached_destination or saved is not None):
        raise ValueError("--destination-init is only for a new legal-list-destination32 run.")
    if hard_destination_source and (not attached_destination or saved is not None):
        raise ValueError("--destination-hard-source is only for a new legal-list-destination32 run.")
    if attached_destination:
        source_init = destination_init
    elif use_side:
        source_init = side_init
    source_weight_overrides = {"recorded_source": getattr(args, "source_recorded_weight", None),
                               "illegal_source": getattr(args, "source_illegal_weight", None)}
    source_weights = {"recorded_source": 1.0, "illegal_source": 10.0}
    if saved:
        source_weights.update(saved["setup"].get("source_loss_weights", {}))
    for loss_name, weight in source_weight_overrides.items():
        if weight is not None:
            if not use_source or not math.isfinite(weight) or weight < 0 or (loss_name == "illegal_source" and weight == 0):
                raise ValueError("Source loss weights are only for source-square runs; legality must be positive and recorded loss may be zero.")
            source_weights[loss_name] = weight
    if use_destination and source_weight_overrides["recorded_source"] not in (None, 0):
        raise ValueError("Destination legality training does not use recorded source squares.")
    pretrained = None
    probe_source = None
    if standalone_destination:
        model = GivenSourceDestination32(encode_fullmove=not args.no_fullmove).to(device)
    elif use_source:
        if use_destination:
            if saved is not None:
                mode = saved["setup"]["config"].get("destination_source_conditioning")
                hard_destination_source = mode == "softmax_weighted_board_and_selected_square"
            model = LegalListDestination32(encode_fullmove=not args.no_fullmove,
                                           hard_source=hard_destination_source).to(device)
        elif use_side:
            model = LegalListSourceSide32(encode_fullmove=not args.no_fullmove, train_source_tail=joint_heads).to(device)
        else:
            model = LegalListSource32(encode_fullmove=not args.no_fullmove).to(device)
        if saved is None:
            if source_init is None:
                option = "--destination-init" if use_destination else "--source-side-init" if use_side else "--legal-list-init"
                raise ValueError(f"A fresh {architecture} run requires {option}.")
            pretrained = torch.load(source_init, map_location="cpu", weights_only=True)
            old = pretrained["setup"]
            base_model = LegalListSourceSide32 if use_destination else LegalListSource32 if use_side else LegalListWide
            if (old["architecture"] != base_model.architecture or old["dataset_sha256"] != digest.hexdigest()
                    or old["config"] != base_model.config_dict(model)):
                raise ValueError(f"Source initialization requires a matching {base_model.architecture} checkpoint for this dataset.")
            missing, unexpected = model.load_state_dict(pretrained["model"], strict=False)
            new_prefix = "destination_" if use_destination else "side." if use_side else "source."
            expected_missing = {key for key in model.state_dict() if key.startswith(new_prefix)}
            if set(missing) != expected_missing or unexpected:
                raise ValueError("Source initialization checkpoint does not match the existing encoder and decoder.")
            if use_destination and "source_head_weights" not in old:
                raise ValueError("Destination training requires the completed joint source stage as its starting point.")
            if use_side:
                source_weights.update({name: weight for name, weight in old["source_loss_weights"].items()
                                       if source_weight_overrides[name] is None})
    elif use_probe:
        model = LegalListProbe(encode_fullmove=not args.no_fullmove)
        if saved is None:
            source = getattr(args, "probe_encoder", None)
            if source is None:
                raise ValueError("A fresh legality probe requires --probe-encoder.")
            teacher = torch.load(source, map_location="cpu", weights_only=True)
            teacher_setup = teacher["setup"]
            if teacher_setup["architecture"] != LegalListChess.architecture or teacher_setup["dataset_sha256"] != digest.hexdigest():
                raise ValueError("Probe source must be a legal-list10 checkpoint for this dataset.")
            if teacher_setup["config"]["encode_fullmove"] != model.encode_fullmove:
                raise ValueError("Probe source uses a different position encoder configuration.")
            model.load_encoder(teacher["model"])
            probe_source = {"checkpoint": str(source.resolve()), "epoch": teacher["epoch"],
                            "global_step": teacher["global_step"], "positions_trained": teacher["positions_trained"],
                            "metrics": teacher.get("metrics", {}).get("legal_list", {})}
        else:
            probe_source = saved["setup"].get("probe_source")
        model = model.to(device)
    elif predict_legal_list:
        if use_wide_decoder:
            saved_config = saved["setup"]["config"] if saved is not None else {}
            model = LegalListWide(encode_fullmove=not args.no_fullmove,
                                  encoder_width=saved_config.get("width"),
                                  encoder_bottleneck=saved_config.get("bottleneck"),
                                  decoder_blocks=saved_config.get("decoder_blocks"),
                                  decoder_width=saved_config.get("head_width"),
                                  decoder_bottleneck=saved_config.get("decoder_bottleneck")).to(device)
        else:
            model = LegalListChess(encode_fullmove=not args.no_fullmove).to(device)
    else:
        model_config = training_model_config(architecture, encode_fullmove=not args.no_fullmove)
        if saved is not None:
            model_config.board_pool_weight = saved["setup"]["config"].get("board_pool_weight", 0.0)
        model = DeepChess(model_config).to(device)
    if use_destination:
        source_weights["recorded_source"] = 0.0
    top_choice_only = architecture == "deep68-wide"
    use_auxiliary = getattr(args, "aux_legality", False)
    if use_auxiliary and not top_choice_only:
        raise ValueError("Auxiliary legal-mask heads are available for deep68-wide.")
    embedding_names = ["initial", *model.board_feedbacks] if use_auxiliary else []
    auxiliary_hidden_width = DEFAULT_HIDDEN_WIDTH
    if use_auxiliary and saved is not None and "auxiliary_legality" in saved:
        # Older decoder checkpoints predate the hidden-width field.
        auxiliary_hidden_width = saved["setup"]["auxiliary_legality"].get("hidden_width", model.config.width)
    auxiliary = AuxiliaryLegality(model.config.width, len(embedding_names), auxiliary_hidden_width).to(device) if use_auxiliary else None
    auxiliary_optimizer = torch.optim.Adam(auxiliary.parameters(), lr=lr, foreach=True) if use_auxiliary else None
    auxiliary_weight = 0.5 if use_auxiliary else 0.0
    combined_objective = "all_pairs_target_and_legality_v1"
    legal_set_objective = "equal_target_and_legal_set_teacher_v1"
    auxiliary_objective = "equal_target_and_embedding_legal_masks_v1"
    earlier_wide_objectives = ("all_pairs_target_final_legality_0.1_v1",
                               "all_pairs_target_top_choice_legality_v1",
                               "all_pairs_target_top_choice_legality_v2",
                               "equal_target_and_top_choice_legality_v1", legal_set_objective,
                               "equal_target_and_auxiliary_legal_mask_v1", auxiliary_objective)
    objective = auxiliary_objective if use_auxiliary else legal_set_objective if top_choice_only else combined_objective
    training_stage = "deep_supervised"
    legal_bce_objective = "balanced_bce_legal_move_list_v1"
    precision_weight = exact_weight = 0.25
    if predict_legal_list:
        objective = "balanced_bce_precision_exact_list_v1" if use_wide_decoder else legal_bce_objective
        training_stage = "legal_list"
    if use_source:
        objective = "legal_list_and_recorded_source_top_choice_v1"
        training_stage = "legal_list_source"
    if use_side:
        objective = "joint_source_heads_top_choice_v1" if joint_heads else "frozen_source_side_top_choice_v1"
    if use_destination:
        objective = destination_objectives[destination_mode]
        training_stage = "provided_source_destination" if standalone_destination else "legal_list_destination"
    train_recorded_source = use_source and not use_destination and source_weights["recorded_source"] > 0
    weight_options = {}
    if top_choice_only:
        intermediate_fraction = 0.1
        # The penalty already multiplies an illegal source by two. Normalize its
        # weights across depths to sum to one, like the prediction weights.
        final_weight = (1 - auxiliary_weight) * 0.5 / (1 + intermediate_fraction * (len(model.schedule) - 1))
        weight_options = {"final_legality_weight": final_weight,
                          "intermediate_legality_weight": intermediate_fraction * final_weight}
    loss_options = {**weight_options, "top_choice_only": True} if top_choice_only else {}
    metric_keys = tuple(key for key in METRICS if not top_choice_only or key != "illegal_probability_mass")
    if predict_legal_list:
        metric_keys = ("train_loss", "matched_moves", "predicted_moves", "legal_moves", "exact_positions")
        if use_wide_decoder:
            metric_keys += ("label_loss", "precision_penalty", "exact_list_penalty")
    if standalone_destination:
        metric_keys = ("train_loss",)
    if use_source:
        metric_keys += ("legal_list_loss", "source_legality_loss", "source_illegal_rate")
    if train_recorded_source:
        metric_keys += ("source_loss", "source_accuracy")
    if joint_heads:
        metric_keys += ("side_legality_loss", "side_illegal_rate")
    if use_destination:
        metric_keys += ("destination_loss", "destination_side_loss", "destination_eligible",
                        "destination_illegal", "destination_side_illegal")
    if train_recorded_destination:
        metric_keys += ("destination_matches", "destination_correct", "destination_side_correct",
                        "destination_recorded_loss", "destination_side_recorded_loss",
                        "destination_legality_loss", "destination_side_legality_loss")
    if use_auxiliary:
        metric_keys += ("auxiliary_legality_loss",)
    if train_shared:
        original_parameters = [*model.position.parameters(), *model.blocks.parameters(), *model.head.parameters()]
        source_parameters = list(model.source.parameters())
        tail_parameters = list(model.source.tail_parameters())
        tail_ids = {id(parameter) for parameter in tail_parameters}
        early_parameters = [parameter for parameter in source_parameters if id(parameter) not in tail_ids]
        optimizer = torch.optim.Adam([
            {"name": "source_branch", "params": early_parameters, "lr": lr},
            {"name": "position_encoder", "params": model.position.parameters(), "lr": 1e-4},
            {"name": "original_blocks", "params": model.blocks.parameters(), "lr": 1e-6},
            {"name": "legality_decoder", "params": model.head.parameters(), "lr": 1e-5},
            {"name": "source_tail", "params": tail_parameters, "lr": source_tail_lr or lr},
        ], foreach=True)
        if pretrained is not None:
            restore_original_optimizer(optimizer, original_parameters, pretrained["optimizer"])
    elif use_destination:
        destination_parameters = [p for name, p in model.named_parameters()
                                  if p.requires_grad and not name.startswith("destination_side.")]
        optimizer = torch.optim.Adam([
            {"name": "destination", "params": destination_parameters, "lr": lr},
            {"name": "destination_side", "params": model.destination_side.parameters(), "lr": destination_side_lr or lr},
        ], foreach=True)
    elif use_side:
        groups = [{"name": "source_side", "params": model.side.parameters()}]
        if joint_heads:
            tail_parameters = list(model.source.tail_parameters())
            groups.append({"name": "source_tail", "params": tail_parameters})
        optimizer = torch.optim.Adam(groups, lr=lr, foreach=True)
    else:
        optimizer = torch.optim.Adam([parameter for parameter in model.parameters() if parameter.requires_grad], lr=lr, foreach=True)
    first_epoch, processed, step, partial = 1, 0, 0, None
    objective_changed_at = None
    objective_changed = False
    if saved is not None:
        old = saved["setup"]
        old_objective = old.get("objective_version", combined_objective)
        objective_changed = top_choice_only and old_objective != objective and old_objective in earlier_wide_objectives
        objective_changed |= use_probe and old_objective == legal_bce_objective
        objective_changed |= use_source and old.get("source_loss_weights") != source_weights
        objective_changed |= joint_transition and old_objective == "frozen_source_side_top_choice_v1"
        objective_changed |= (use_destination and old_objective in destination_objectives.values()
                              and (old_objective != objective or destination_weights != old_destination_weights))
        if old.get("architecture") != architecture or (old_objective != objective and not objective_changed):
            raise ValueError("Resume checkpoint must match the selected architecture and objective.")
        old_model_config = old["config"] if predict_legal_list or standalone_destination else {"board_pool_weight": 0.0, **old["config"]}
        if old["dataset_sha256"] != digest.hexdigest() or old_model_config != model.config_dict():
            raise ValueError("Resume dataset or model configuration does not match.")
        if old["player"] != metadata["player"]:
            raise ValueError("Resume player does not match the dataset.")
        model.load_state_dict(saved["model"])
        optimizer_state = saved["optimizer"]
        if train_shared:
            optimizer_state = split_source_optimizer_state(optimizer_state, source_parameters, tail_ids)
        if use_destination and len(optimizer_state["param_groups"]) == 1:
            # The earlier optimizer registered the parallel head last in its single group.
            group, = optimizer_state["param_groups"]
            split = len(destination_parameters)
            slots = group["params"]
            optimizer_state = {**optimizer_state, "param_groups": [
                {**group, "params": slots[:split]}, {**group, "name": "destination_side", "params": slots[split:]},
            ]}
        if joint_transition:
            reference_info = old["source_init"]
            reference = torch.load(reference_info["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
            if (reference["global_step"] != reference_info["global_step"]
                    or reference["setup"]["architecture"] != LegalListSource32.architecture
                    or reference["setup"]["dataset_sha256"] != old["dataset_sha256"]):
                raise ValueError("The original source checkpoint no longer matches the parallel head's initialization.")
            original_state = split_source_optimizer_state(reference["optimizer"], list(model.source.parameters()),
                                                          {id(parameter) for parameter in tail_parameters})
            optimizer_state = join_source_optimizer_state(optimizer_state, original_state)
        optimizer.load_state_dict(optimizer_state)
        if use_auxiliary and old_objective == auxiliary_objective:
            auxiliary.load_state_dict(saved["auxiliary_legality"])
            auxiliary_optimizer.load_state_dict(saved["auxiliary_optimizer"])
        for group in optimizer.param_groups:
            group["foreach"] = True
        if args.lr is not None:
            optimizer.param_groups[0]["lr"] = args.lr
        if source_tail_lr is not None:
            optimizer.param_groups[-1]["lr"] = source_tail_lr
        if destination_side_lr is not None:
            optimizer.param_groups[1]["lr"] = destination_side_lr
        if use_auxiliary:
            auxiliary_optimizer.param_groups[0]["lr"] = optimizer.param_groups[0]["lr"]
        first_epoch, processed, step = saved["epoch"] + 1, saved["positions_trained"], saved["global_step"]
        partial = saved.get("epoch_state")
        objective_changed_at = processed if objective_changed else old.get("objective_changed_at_position")
        if partial and (old["batch_size"] != args.batch_size or old["positions_per_epoch"] != epoch_size):
            raise ValueError("Keep batch size and epoch size unchanged when resuming within an epoch.")
        if args.epochs < first_epoch:
            raise ValueError("Increase --epochs beyond the completed checkpoint epoch.")
        torch.set_rng_state(saved["rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in saved:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng_state"]])
    setup = {"architecture": architecture, "training_stage": training_stage,
             "config": model.config_dict(),
             "parameters": sum(parameter.numel() for parameter in model.parameters()),
             "objective_version": objective,
             "player": metadata["player"], "dataset": str(args.data.resolve()),
             "dataset_sha256": digest.hexdigest(), "train_samples": size,
             "train_games": len(torch.unique(data["game_id"])), "device": str(device),
             "epochs": args.epochs, "batch_size": args.batch_size, "positions_per_epoch": epoch_size,
             "max_batches": args.max_batches, "lr": optimizer.param_groups[0]["lr"], "seed": args.seed,
             "checkpoint_seconds": args.checkpoint_seconds, "threads": args.threads,
             "legality_workers": getattr(args, "legality_workers", 2),
             "legality_prefetch": getattr(args, "legality_prefetch", 8)}
    if predict_legal_list:
        setup.update(metric_scope="legal list precision, recall, and exact match on training batches",
                     legality_probability_threshold=0.5)
        if use_probe:
            setup["probe_source"] = probe_source
            setup["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if use_wide_decoder:
            setup["list_loss_weights"] = {"balanced_bce": 1.0, "precision": precision_weight, "exact_list": exact_weight}
        if use_source:
            setup["metric_scope"] += "; illegal raw source choices"
            if train_recorded_source:
                setup["metric_scope"] += " and recorded source accuracy"
            setup["learning_rates"] = {group["name"]: group["lr"] for group in optimizer.param_groups}
            setup["source_loss_weights"] = source_weights
            if use_side:
                setup["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if joint_heads:
                setup["source_head_weights"] = {"original": 1.0, "side": side_head_weight}
                setup["metric_scope"] += " for both source heads"
            setup["source_init"] = (
                {"checkpoint": str(source_init.resolve()), "global_step": pretrained["global_step"],
                 "positions_trained": pretrained["positions_trained"], "legal_list": pretrained["metrics"]["legal_list"]}
                if pretrained is not None else saved["setup"]["source_init"]
            )
            pretrained = None
    elif not standalone_destination:
        prediction_weights, legality_weights = exit_weights(dtype=torch.float64, pairs=len(model.schedule), **weight_options)
        final_pair = "/".join(map(str, model.schedule[-1]))
        setup.update(schedule=[list(pair) for pair in model.schedule],
                     feedback="independent per-depth probability-weighted piece-square-turn embeddings",
                     prediction_weights=prediction_weights.tolist(), legality_weights=legality_weights.tolist(),
                     metric_scope=f"combined optimized loss; accuracy and raw illegality from final {final_pair} output only")
    if use_destination:
        setup["destination_objective"] = destination_mode
        setup["destination_head_weights"] = {"original": 1.0, "side": side_head_weight}
        setup["destination_loss_weights"] = destination_weights
        if standalone_destination:
            setup.update(metric_scope="destination legality and recorded destination accuracy with supplied sources",
                         learning_rates={group["name"]: group["lr"] for group in optimizer.param_groups},
                         trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        else:
            setup["metric_scope"] += ", plus illegal destinations given a legal selected source"
            if train_recorded_destination:
                setup["metric_scope"] += " and recorded destination accuracy given a matching source"
    if top_choice_only:
        setup["top_choice_weights"] = {"from": 2 * legality_weights[-1].item(), "to": legality_weights[-1].item()}
        setup["intermediate_top_choice_weights"] = {"from": 2 * legality_weights[0].item(), "to": legality_weights[0].item()}
        setup["objective_weights"] = {"prediction": 1.0, "legality": 1.0}
        setup["legality_teacher"] = "all_legal_alternatives_on_illegal_top_choice"
    if use_auxiliary:
        setup["auxiliary_legality"] = {"heads": len(embedding_names), "outputs_per_head": 4096,
                                        "embeddings": embedding_names,
                                        "hidden_width": auxiliary_hidden_width,
                                        "initial_relative_weight": 10,
                                        "weight": auxiliary_weight,
                                        "parameters": sum(parameter.numel() for parameter in auxiliary.parameters())}
    if objective_changed_at is not None:
        setup["objective_changed_at_position"] = objective_changed_at
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        trim_history(args.output / "metrics.jsonl", "epoch", first_epoch - 1)
        trim_history(args.output / "events.jsonl", "global_step", step)
    else:
        (args.output / "events.jsonl").write_text("")
    write_json(args.output / "config.json", setup)
    monitor = Monitor(args.output)
    monitor.update({"status": "training", "architecture": architecture, "training_stage": training_stage,
                    "epoch": first_epoch, "epochs": args.epochs, "epoch_positions": 0,
                    "positions_per_epoch": epoch_size, "unique_positions": size,
                    "positions_trained": processed, "global_step": step, "lr": setup["lr"],
                    "checkpoint_seconds": args.checkpoint_seconds, "pid": os.getpid(), "device": str(device)})
    cache_directory = getattr(args, "legality_cache", None) or args.data.parent / "legality-cache"
    oracle = ProcessLegalityCache(data, cache_directory, digest.hexdigest(),
                                  workers=getattr(args, "legality_workers", 2),
                                  prefetch=getattr(args, "legality_prefetch", 8))
    monitor.update({"legality_cache": oracle.stats()})
    verified_legal_list = None
    verified_path = None

    def restore_verified_legality(reference):
        weights = {key: value for key, value in reference["model"].items() if not key.startswith("source.")}
        model.load_state_dict(weights, strict=False)
        restore_original_optimizer(optimizer, original_parameters, reference["optimizer"])

    if use_side:
        verified_legal_list = saved.get("verified_legal_list") if saved else None
        if verified_legal_list is None:
            verified_legal_list = verify_legal_list(model, data, oracle, args.batch_size, device)
    elif use_source:
        if saved and "verified_legal_list" in saved:
            verified_path, verified_legal_list = args.resume, saved["verified_legal_list"]
        elif saved:
            # Attach an audit to a source checkpoint made before checks at save time were available.
            verified_path = Path(setup["source_init"]["checkpoint"])
            reference = torch.load(verified_path, map_location="cpu", weights_only=True)
            baseline = LegalListWide(encode_fullmove=model.encode_fullmove).to(device)
            baseline.load_state_dict(reference["model"])
            verified_legal_list = verify_legal_list(baseline, data, oracle, args.batch_size, device)
            candidate = verify_legal_list(model, data, oracle, args.batch_size, device)
            if candidate["exact_positions"] >= verified_legal_list["exact_positions"]:
                verified_path, verified_legal_list = args.resume, candidate
            else:
                restore_verified_legality(reference)
            del reference, baseline
        else:
            verified_path = source_init
            verified_legal_list = verify_legal_list(model, data, oracle, args.batch_size, device)
    if use_source:
        monitor.update({"verified_legal_list": verified_legal_list})
    initial_processed = processed
    started = last_save = time.monotonic()
    print(json.dumps(setup), flush=True)

    def save(epoch, state, record):
        nonlocal last_save, verified_path, verified_legal_list
        if train_shared:
            candidate = verify_legal_list(model, data, oracle, args.batch_size, device)
            if candidate["exact_positions"] < verified_legal_list["exact_positions"]:
                fallback = torch.load(verified_path, map_location="cpu", weights_only=True)
                restore_verified_legality(fallback)
            else:
                verified_legal_list = candidate
            monitor.update({"verified_legal_list": verified_legal_list,
                            "candidate_legal_list": candidate})
        oracle.flush()
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "setup": setup,
                      "epoch": epoch, "epoch_state": state, "positions_trained": processed,
                      "global_step": step, "rng_state": torch.get_rng_state(), "metrics": record}
        if use_auxiliary:
            checkpoint["auxiliary_legality"] = auxiliary.state_dict()
            checkpoint["auxiliary_optimizer"] = auxiliary_optimizer.state_dict()
        if device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        if use_source:
            checkpoint["verified_legal_list"] = verified_legal_list
        atomic_checkpoint(args.output / "last.pt", checkpoint)
        if train_shared:
            verified_path = args.output / "last.pt"
        last_save = time.monotonic()
        monitor.update({"last_checkpoint": str((args.output / "last.pt").resolve()),
                        "checkpoint_at": datetime.now(timezone.utc).isoformat()})

    def destination_average(totals, count):
        eligible = totals["destination_eligible"]
        values = {"eligible_positions": round(eligible),
                  "illegal_rate": totals["destination_illegal"] / eligible if eligible else None,
                  "side_illegal_rate": totals["destination_side_illegal"] / eligible if eligible else None,
                  "loss": totals["destination_loss"] / count, "side_loss": totals["destination_side_loss"] / count}
        if train_recorded_destination:
            matches = totals["destination_matches"]
            values.update(accuracy=totals["destination_correct"] / matches if matches else None,
                          side_accuracy=totals["destination_side_correct"] / matches if matches else None,
                          recorded_loss=totals["destination_recorded_loss"] / count,
                          side_recorded_loss=totals["destination_side_recorded_loss"] / count,
                          legality_loss=totals["destination_legality_loss"] / count,
                          side_legality_loss=totals["destination_side_legality_loss"] / count)
            if standalone_destination:
                values["labelled_positions"] = round(matches)
            else:
                values.update(matched_source_positions=round(matches), source_match_rate=matches / count)
        return values

    def average(totals, count):
        if standalone_destination:
            return {"train_loss": totals["train_loss"] / count, "destination": destination_average(totals, count)}
        if predict_legal_list:
            matched, predicted, legal = (totals[key] for key in ("matched_moves", "predicted_moves", "legal_moves"))
            values = {"train_loss": totals["train_loss"] / count,
                      "legal_list": {"precision": matched / predicted if predicted else 0.0,
                                     "recall": matched / legal if legal else 0.0,
                                     "exact_match": totals["exact_positions"] / count}}
            for key in ("label_loss", "precision_penalty", "exact_list_penalty"):
                if key in totals:
                    values[key] = totals[key] / count
            if use_source:
                values.update(legal_list_loss=totals["legal_list_loss"] / count,
                              source_legality_loss=totals["source_legality_loss"] / count,
                              source={"illegal_rate": totals["source_illegal_rate"] / count})
            if train_recorded_source:
                values["source_loss"] = totals["source_loss"] / count
                values["source"]["accuracy"] = totals["source_accuracy"] / count
            if joint_heads:
                values["side_source"] = {"illegal_rate": totals["side_illegal_rate"] / count}
                values["side_legality_loss"] = totals["side_legality_loss"] / count
            if use_destination:
                values["destination"] = destination_average(totals, count)
            return values
        values = {key: value / count for key, value in totals.items()}
        values["training"] = {"move_accuracy": values.pop("move_accuracy")}
        return values

    batch_keys = (*FEATURE_KEYS, "from_square") if train_recorded_source else FEATURE_KEYS if predict_legal_list else data.keys()
    if standalone_destination:
        batch_keys = (*FEATURE_KEYS, "from_square")
    if train_recorded_destination:
        batch_keys = (*FEATURE_KEYS, "from_square", "to_square")
    with oracle, (args.output / "metrics.jsonl").open("a" if args.resume else "w") as log:
        for epoch in range(first_epoch, args.epochs + 1):
            model.train()
            completed_record = None
            if partial:
                order, count, totals = partial["order"].cpu(), partial["offset"], partial["totals"]
                metric_count = partial.get("metric_count", count)
                if objective_changed and count < epoch_size:
                    # Keep the shuffled offset, but average only batches using the new objective.
                    totals, metric_count = dict.fromkeys(metric_keys, 0.0), 0
                elif objective_changed:
                    completed_record = saved["metrics"]
                else:
                    totals = {key: totals[key] for key in metric_keys if key in totals}
                epoch_start = time.monotonic() - partial["seconds"]
                partial = None
            else:
                order = torch.randperm(size)[:epoch_size]
                count, metric_count, totals = 0, 0, dict.fromkeys(metric_keys, 0.0)
                epoch_start = time.monotonic()
            for indices, legal in oracle.batches(order[count:], args.batch_size, device):
                batch = {key: data[key].index_select(0, indices).to(device) for key in batch_keys}
                optimizer.zero_grad(set_to_none=True)
                if standalone_destination:
                    to_logits, side_to_logits = model(batch)
                    allowed = legal[torch.arange(len(indices), device=device), batch["from_square"].long()]
                    values = {}
                    if train_recorded_destination:
                        target = batch["to_square"].long()
                        destination_loss, wrong, eligible, labelled, correct, recorded, legality = given_source_destination_loss(
                            to_logits, allowed, target, destination_weights)
                        destination_side_loss, side_wrong, _, _, side_correct, side_recorded, side_legality = given_source_destination_loss(
                            side_to_logits, allowed, target, destination_weights)
                        labels, hits, side_hits, rec, side_rec, leg, side_leg = torch.stack((
                            labelled, correct, side_correct, recorded, side_recorded, legality, side_legality)).detach().tolist()
                        values.update(destination_matches=labels / len(indices), destination_correct=hits / len(indices),
                                      destination_side_correct=side_hits / len(indices), destination_recorded_loss=rec,
                                      destination_side_recorded_loss=side_rec, destination_legality_loss=leg,
                                      destination_side_legality_loss=side_leg)
                    else:
                        destination_loss, wrong, eligible = destination_square_loss(to_logits, allowed)
                        destination_side_loss, side_wrong, _ = destination_square_loss(side_to_logits, allowed)
                    small, side, errors, side_errors, valid = torch.stack((
                        destination_loss, destination_side_loss, wrong, side_wrong, eligible)).detach().tolist()
                    values.update(destination_loss=small, destination_side_loss=side, destination_illegal=errors / len(indices),
                                  destination_side_illegal=side_errors / len(indices), destination_eligible=valid / len(indices))
                    loss = destination_loss + side_head_weight * destination_side_loss
                elif predict_legal_list:
                    outputs = model(batch)
                    if use_source:
                        logits, source_logits, *side_outputs = outputs
                    else:
                        logits = outputs
                    loss = legal_list_loss(logits, legal)
                    counts = legal_list_counts(logits, legal)
                    values = {key: value / len(indices) for key, value in zip(metric_keys[1:5], counts)}
                    if use_wide_decoder:
                        precision_penalty, exact_penalty = legal_list_quality_penalties(logits, legal)
                        values.update(label_loss=loss.item(), precision_penalty=precision_penalty.item(),
                                      exact_list_penalty=exact_penalty.item())
                        loss = loss + precision_weight * precision_penalty + exact_weight * exact_penalty
                    if use_source:
                        targets = batch["from_square"].long() if train_recorded_source else None
                        source_loss, source_legality, source_metrics = source_square_losses(
                            source_logits, targets, legal)
                        losses = [loss, source_legality]
                        if train_recorded_source:
                            losses.append(source_loss)
                        list_value, penalty_value, *recorded = torch.stack(losses).detach().tolist()
                        *accuracy, illegal_rate = source_metrics.tolist()
                        values.update(legal_list_loss=list_value, source_legality_loss=penalty_value,
                                      source_illegal_rate=illegal_rate)
                        loss = loss + source_weights["illegal_source"] * source_legality
                        if train_recorded_source:
                            values.update(source_loss=recorded[0], source_accuracy=accuracy[0])
                            loss = loss + source_weights["recorded_source"] * source_loss
                        if joint_heads:
                            _, side_legality, side_metrics = source_square_losses(side_outputs[0], None, legal)
                            values.update(side_legality_loss=side_legality.item(), side_illegal_rate=side_metrics.item())
                            loss = loss + side_head_weight * source_weights["illegal_source"] * side_legality
                        if use_destination:
                            _, to_logits, side_to_logits, selected_from = side_outputs
                            allowed = legal[torch.arange(len(indices), device=device), selected_from]
                            destination_loss, wrong, eligible = destination_square_loss(to_logits, allowed)
                            destination_side_loss, side_wrong, _ = destination_square_loss(side_to_logits, allowed)
                            if train_recorded_destination:
                                source_matches = selected_from == batch["from_square"]
                                to_target = batch["to_square"].long()
                                recorded = recorded_destination_loss(to_logits, to_target, source_matches)
                                side_recorded = recorded_destination_loss(side_to_logits, to_target, source_matches)
                                matched, correct, side_correct, rec, side_rec, leg, side_leg = torch.stack((
                                    source_matches.sum(), (source_matches & (to_logits.detach().argmax(-1) == to_target)).sum(),
                                    (source_matches & (side_to_logits.detach().argmax(-1) == to_target)).sum(),
                                    recorded, side_recorded, destination_loss, destination_side_loss)).detach().tolist()
                                values.update(destination_matches=matched / len(indices), destination_correct=correct / len(indices),
                                              destination_side_correct=side_correct / len(indices), destination_recorded_loss=rec,
                                              destination_side_recorded_loss=side_rec, destination_legality_loss=leg,
                                              destination_side_legality_loss=side_leg)
                                destination_loss = (destination_weights["recorded"] * recorded
                                                    + destination_weights["legality"] * destination_loss)
                                destination_side_loss = (destination_weights["recorded"] * side_recorded
                                                         + destination_weights["legality"] * destination_side_loss)
                            dest_value, side_dest_value, wrong_count, side_wrong_count, eligible_count = torch.stack((
                                destination_loss, destination_side_loss, wrong, side_wrong, eligible)).detach().tolist()
                            values.update(destination_loss=dest_value, destination_side_loss=side_dest_value,
                                          destination_illegal=wrong_count / len(indices),
                                          destination_side_illegal=side_wrong_count / len(indices),
                                          destination_eligible=eligible_count / len(indices))
                            loss = destination_loss + side_head_weight * destination_side_loss
                else:
                    if use_auxiliary:
                        auxiliary_optimizer.zero_grad(set_to_none=True)
                        exits, embeddings = model.forward_exits(batch, return_board_embeddings=True)
                    else:
                        exits = model.forward_exits(batch)
                    loss, report = deeply_supervised_loss(exits, batch, legal, **loss_options)
                    values = loss_metrics(report)
                    values["move_accuracy"] = values.pop("training")["move_accuracy"]
                    if use_auxiliary:
                        auxiliary_loss = auxiliary_weight * auxiliary(embeddings, legal)
                        loss = loss + auxiliary_loss
                        values["auxiliary_legality_loss"] = auxiliary_loss.item()
                        values["legality_loss"] += values["auxiliary_legality_loss"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite {architecture} loss.")
                values["train_loss"] = loss.item()
                loss.backward()
                if train_shared:
                    torch.nn.utils.clip_grad_norm_(original_parameters, 1.0)
                    torch.nn.utils.clip_grad_norm_(model.source.parameters(), 1.0)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if use_auxiliary:
                    torch.nn.utils.clip_grad_norm_(auxiliary.parameters(), 1.0)
                    auxiliary_optimizer.step()
                count += len(indices)
                metric_count += len(indices)
                processed += len(indices)
                step += 1
                for key in metric_keys:
                    totals[key] += values[key] * len(indices)
                record = {"epoch": epoch, "global_step": step, "positions_trained": processed,
                          "train_samples": metric_count, **average(totals, metric_count)}
                if step % args.log_every == 0 or count == epoch_size or stopped.is_set():
                    monitor.update({**record, "epoch_positions": count,
                                    "positions_per_second": (processed - initial_processed) / max(time.monotonic() - started, .001)}, event=True)
                if stopped.is_set() or (count < epoch_size and time.monotonic() - last_save >= args.checkpoint_seconds):
                    save(epoch - 1, {"order": order, "offset": count, "totals": totals, "metric_count": metric_count,
                                     "seconds": time.monotonic() - epoch_start}, record)
                    if stopped.is_set():
                        monitor.update({"status": "interrupted"})
                        return setup
            record = completed_record or {"epoch": epoch, "global_step": step, "positions_trained": processed,
                                          "train_samples": metric_count, **average(totals, metric_count)}
            record = {**record, "seconds": round(time.monotonic() - epoch_start, 3)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            if time.monotonic() - last_save >= args.checkpoint_seconds or epoch == args.epochs:
                save(epoch, None, record)
            monitor.update({**record, "epoch_positions": count,
                            "status": "completed" if epoch == args.epochs else "training"})
    return setup
