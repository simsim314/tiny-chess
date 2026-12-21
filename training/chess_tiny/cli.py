import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Parse PGNs and train compact chess networks.")
    sub = parser.add_subparsers(dest="command", required=True)
    parse = sub.add_parser("parse", help="Extract only the requested player's moves")
    parse.add_argument("pgns", type=Path, nargs="+")
    parse.add_argument("--player", default="simsim314")
    parse.add_argument("--output", type=Path, default=Path("data/simsim314.npz"))

    merge = sub.add_parser("merge", help="Merge exports into one PGN, deduplicating game IDs")
    merge.add_argument("pgns", type=Path, nargs="+")
    merge.add_argument("--output", type=Path, required=True)

    train = sub.add_parser("train", help="Train on all eligible moves and report training accuracy")
    train.add_argument("data", type=Path)
    train.add_argument("--output", type=Path, default=Path("runs/all_games"))
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=2048)
    train.add_argument("--lr", type=float, default=0.003)
    train.add_argument("--weight-decay", type=float, default=0.0001)
    train.add_argument("--seed", type=int, default=314)
    train.add_argument("--threads", type=int, default=1)
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument("--max-batches", type=int, default=0, help="Cap training batches per epoch for smoke tests (0 = all)")
    train.add_argument("--no-fullmove", action="store_true", help="Omit the extra vector for FEN's fullmove counter")
    train.add_argument("--resume", type=Path, help="Resume a checkpoint; epochs is the total target epoch")
    train.add_argument("--log-every", type=int, default=10, help="Update live progress every N batches")
    train.add_argument("--legality-samples", type=int, default=128, help="Existing training positions checked after each epoch")
    train.add_argument("--checkpoint-seconds", type=float, default=300, help="Seconds between model checkpoints (default: 5 minutes); also save at completion")

    deep = sub.add_parser("train-deep", help="Train a move predictor or legal move list model")
    deep.add_argument("data", type=Path)
    deep.add_argument("--architecture", choices=("deep36", "deep68-wide", "legal-list10", "legal-list-probe", "legal-list-wide", "legal-list-source32", "legal-list-source32-side", "legal-list-destination32", "destination-resnet32"), default="deep36")
    deep.add_argument("--probe-encoder", type=Path, help="Legal-list checkpoint to freeze for a fresh decoder probe")
    deep.add_argument("--legal-list-init", type=Path, help="32D legal-list-wide checkpoint for a new source-square run")
    deep.add_argument("--source-side-init", type=Path, help="Source-square checkpoint to freeze for a new parallel source head")
    deep.add_argument("--destination-init", type=Path, help="Joint source checkpoint to freeze for a new destination run")
    deep.add_argument("--destination-hard-source", action="store_true", help="Add the selected-square embedding to a new destination run")
    deep.add_argument("--destination-objective", choices=("mixed", "legality"),
                      help="Use equal recorded-move and legality losses, or legality loss alone")
    deep.add_argument("--destination-recorded-weight", type=float,
                      help="Set the recorded destination loss weight with legality weighted at 1")
    deep.add_argument("--destination-side-lr", type=float, help="Learning rate for only the parallel destination head")
    deep.add_argument("--unfreeze-source-tail", action="store_true", help="Resume the parallel head with the original source tail trainable")
    deep.add_argument("--source-recorded-weight", type=float, help="Recorded source loss weight (0 trains source legality only)")
    deep.add_argument("--source-illegal-weight", type=float, help="Illegal source penalty weight for a source-square run")
    deep.add_argument("--output", type=Path, help="Defaults to runs/<architecture>")
    deep.add_argument("--epochs", type=int, default=20)
    deep.add_argument("--batch-size", type=int, default=4096)
    deep.add_argument("--lr", type=float, default=None, help="Base learning rate (0.001 for new runs)")
    deep.add_argument("--source-tail-lr", type=float, help="Rate for the last 15 source blocks and classifier of legal-list-source32")
    deep.add_argument("--seed", type=int, default=314)
    deep.add_argument("--threads", type=int, default=4)
    deep.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    deep.add_argument("--max-batches", type=int, default=0)
    deep.add_argument("--no-fullmove", action="store_true")
    deep.add_argument("--aux-legality", action="store_true", help="Train a removable legal-mask decoder from each Deep68 board embedding")
    deep.add_argument("--cache-positions", type=int, default=4096)
    deep.add_argument("--legality-workers", type=int, default=2, help="Background CPU processes for missing legality masks")
    deep.add_argument("--legality-prefetch", type=int, default=8, help="Number of batches to prepare ahead")
    deep.add_argument("--legality-cache", type=Path, default=None, help="Persistent cache root (default: beside the dataset)")
    deep.add_argument("--log-every", type=int, default=10)
    deep.add_argument("--checkpoint-seconds", type=float, default=300)
    deep.add_argument("--resume", type=Path)

    cache = sub.add_parser("cache-legality", help="Precompute all legality masks without training")
    cache.add_argument("data", type=Path)
    cache.add_argument("--output", type=Path, default=None)
    cache.add_argument("--workers", type=int, default=2)
    cache.add_argument("--prefetch", type=int, default=8)
    cache.add_argument("--batch-size", type=int, default=2048)

    collect = sub.add_parser("collect-stockfish", help="Collect depth-two Stockfish positions and audit a frozen source model")
    collect.add_argument("checkpoint", type=Path)
    collect.add_argument("--stockfish", default="stockfish")
    collect.add_argument("--output", type=Path, default=Path("data/stockfish-depth2"))
    collect.add_argument("--positions", type=int, default=1_000_000, help="Unique position target (0 collects continuously)")
    collect.add_argument("--workers", type=int, default=2)
    collect.add_argument("--seed", type=int, default=314)

    side = sub.add_parser("train-stockfish-side", help="Fine-tune only the parallel source head on Stockfish positions")
    side.add_argument("checkpoint", type=Path)
    side.add_argument("--data", type=Path, default=Path("data/stockfish-depth2"))
    side.add_argument("--output", type=Path, default=Path("runs/stockfish-side-depth2"))
    side.add_argument("--resume", type=Path)
    side.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    side.add_argument("--epochs", type=int, default=0, help="Total passes (0 trains continuously)")
    side.add_argument("--window", type=int, default=1_000_000, help="Number of newest positions kept in the training cache")

    joint = sub.add_parser("train-stockfish-joint", help="Train both source heads and the complete legal-move decoder")
    joint.add_argument("checkpoint", type=Path, help="Latest source training checkpoint")
    joint.add_argument("--baseline", type=Path, default=Path("runs/legal-list-source32-joint/last.pt"))
    joint.add_argument("--data", type=Path, default=Path("data/stockfish-depth2"))
    joint.add_argument("--output", type=Path, default=Path("runs/stockfish-side-depth2"))
    joint.add_argument("--helper-lr", type=float, default=1e-4)
    joint.add_argument("--main-lr", type=float, default=1e-4, help="Learning rate for the main from-square classifier")
    joint.add_argument("--rest-lr", type=float, default=1e-5)
    joint.add_argument("--batch-size", type=int, default=4096)
    joint.add_argument("--window", type=int, default=1_000_000)
    joint.add_argument("--epochs", type=int, default=0, help="Additional passes (0 trains continuously)")

    validate_side = sub.add_parser("validate-stockfish-side", help="Reserve a fixed self-play holdout and evaluate source checkpoints")
    validate_side.add_argument("checkpoint", type=Path, help="Original frozen source checkpoint")
    validate_side.add_argument("--data", type=Path, default=Path("data/stockfish-depth2"))
    validate_side.add_argument("--run", type=Path, default=Path("runs/stockfish-side-depth2"))
    validate_side.add_argument("--positions", type=int, default=100_000)
    validate_side.add_argument("--watch", action="store_true", help="Evaluate each new checkpoint as it is saved")

    chessbench = sub.add_parser("train-chessbench", help="Train the legal-list backbone on ChessBench Parquet shards")
    chessbench.add_argument("data", type=Path)
    chessbench.add_argument("checkpoint", type=Path, nargs="?", help="Pretrained legal-list checkpoint")
    chessbench.add_argument("--output", type=Path, default=Path("runs/chessbench-legal-list"))
    chessbench.add_argument("--lr", type=float, default=0.001)
    chessbench.add_argument("--batch-size", type=int, default=1024)
    chessbench.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    chessbench.add_argument("--resume", action="store_true")
    chessbench.add_argument("--from-scratch", action="store_true", help="Start with randomly initialized weights")
    chessbench.add_argument("--shuffle", action="store_true", help="Shuffle shard selection and all rows within each shard")
    chessbench.add_argument("--seed", type=int, default=314)
    chessbench.add_argument("--decoder-mlp", type=int, nargs="+", metavar="WIDTH",
                            help="Hidden widths for a new decoder without residual blocks")

    reconstruct = sub.add_parser("train-reconstruction", help="Train a 32D position autoencoder on ChessBench")
    reconstruct.add_argument("data", type=Path)
    reconstruct.add_argument("--encoder-init", type=Path, help="Initialize the encoder from a 32D legal-list checkpoint")
    reconstruct.add_argument("--output", type=Path, default=Path("runs/chessbench-reconstruction32"))
    reconstruct.add_argument("--lr", type=float, default=0.001)
    reconstruct.add_argument("--batch-size", type=int, default=2048)
    reconstruct.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    reconstruct.add_argument("--resume", action="store_true")
    reconstruct.add_argument("--additional-positions", type=int, help="Train this many more positions, reshuffling for additional passes")

    value_delta = sub.add_parser("train-value-delta", help="Train a shared board evaluator on move-score differences")
    value_delta.add_argument("data", type=Path)
    value_delta.add_argument("--variants", type=Path)
    value_delta.add_argument("--output", type=Path, required=True)
    value_delta.add_argument("--encoder", choices=("embed128", "signed64", "signed64-shared", "signed64-scalar"),
                             help="Board encoder architecture")
    value_delta.add_argument("--pairs", type=int, default=5_000_000, help="Cumulative training pair budget")
    value_delta.add_argument("--batch-size", type=int, default=1024)
    value_delta.add_argument("--lr", type=float, default=0.001)
    value_delta.add_argument("--terminal-lr", type=float, help="Learning rate at the pair target, using logarithmic decay")
    value_delta.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    value_delta.add_argument("--seed", type=int, default=314)
    value_delta.add_argument("--resume", action="store_true")
    value_delta.add_argument("--by-piece-count", action="store_true",
                             help="Train 15 independent 128-to-1 value models sequentially; --pairs applies to each model")
    value_delta.add_argument("--piece-layer-norm", action="store_true",
                             help="Apply LayerNorm to the 128D embedding in a new piece-count series")
    value_delta.add_argument("--piece-binned", action="store_true",
                             help="Use LayerNorm and a 10-bin softmax readout in a new piece-count series")
    value_delta.add_argument("--piece-index-cache", type=Path,
                             help="Reuse an existing piece-count shard row index directory")

    material_value = sub.add_parser("train-material-value", help="Train material-cluster models on position scores")
    material_value.add_argument("data", type=Path)
    material_value.add_argument("--variants", type=Path)
    material_value.add_argument("--rules", type=Path, required=True)
    material_selection = material_value.add_mutually_exclusive_group(required=True)
    material_selection.add_argument("--cluster", type=lambda text: int(text) if text.isdigit() else text,
                                    help="Cluster ID, e.g. 12 or a split half such as 12.A")
    material_selection.add_argument("--remaining", action="store_true",
                                    help="Train the remaining clusters sequentially under the output directory")
    material_value.add_argument("--output", type=Path, required=True)
    material_value.add_argument("--positions", type=int, default=100_000_000)
    material_value.add_argument("--batch-size", type=int, default=1024)
    material_value.add_argument("--lr", type=float, default=0.001)
    material_value.add_argument("--terminal-lr", type=float, default=0.0001)
    material_value.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    material_value.add_argument("--seed", type=int, default=314)
    material_value.add_argument("--scan-replays", type=int, help="Shuffled RAM replay passes per window while shards load")
    material_value.add_argument("--resume", action="store_true")
    material_value.add_argument("--init-run", type=Path,
                                help="Fine-tune: start each new cluster from this run's checkpoint of its parent (12.A from cluster-12)")
    material_value.add_argument("--write-cache", type=Path,
                                help="While scanning shards, also write every --cache-rules cluster's cache here")
    material_value.add_argument("--cache-rules", type=Path, help="Rules whose clusters --write-cache caches")
    material_value.add_argument("--cache", type=Path,
                                help="Parent cluster cache (from cache-cluster) to train from instead of scanning shards")
    material_value.add_argument("--restart-shard-scan", action="store_true",
                                help="Continue a replay checkpoint using shards from the beginning of the scan")

    king_capture = sub.add_parser("benchmark-king-capture", help="Benchmark native move lists and short king-capture rollouts")
    king_capture.add_argument("data", type=Path, help="ChessBench Parquet directory")
    king_capture.add_argument("--output", type=Path, help="Write the sampled augmented Parquet shards")
    king_capture.add_argument("--workers", type=int, default=6)
    king_capture.add_argument("--shards", type=int, default=12)
    king_capture.add_argument("--rows-per-shard", type=int, default=100_000)
    king_capture.add_argument("--rollout-rate", type=float, default=0.025)
    king_capture.add_argument("--miss-rate", type=float, default=0.10)
    king_capture.add_argument("--seed", type=int, default=314)

    king_capture_gpu = sub.add_parser("benchmark-king-capture-gpu", help="Benchmark CUDA move generation")
    king_capture_gpu.add_argument("data", type=Path, help="Parquet directory with a FEN column")
    king_capture_gpu.add_argument("--shards", type=int, default=12)
    king_capture_gpu.add_argument("--rows-per-shard", type=int, default=100_000)
    king_capture_gpu.add_argument("--batch-size", type=int, default=65_536)
    king_capture_gpu.add_argument("--readers", type=int, default=2, help="Parquet read-ahead threads (0 for serial reads)")
    king_capture_gpu.add_argument("--verify", action="store_true", help="Compare with the saved CPU move lists")

    king_capture_data = sub.add_parser("generate-king-capture", help="Generate compact CPU move-list shards and separate variant positions")
    king_capture_data.add_argument("data", type=Path, help="Downloaded ChessBench directory with its manifest")
    king_capture_data.add_argument("output", type=Path)
    king_capture_data.add_argument("--workers", type=int, default=6)
    king_capture_data.add_argument("--extra-shards", type=int, default=2)
    king_capture_data.add_argument("--rollout-rate", type=float, default=0.015)
    king_capture_data.add_argument("--miss-rate", type=float, default=0.10)
    king_capture_data.add_argument("--level", type=int, default=7, help="Zstandard compression level")
    king_capture_data.add_argument("--seed", type=int, default=314)

    king_capture_extra = sub.add_parser("extend-king-capture", help="Add two separate king-capture rollout shards")
    king_capture_extra.add_argument("data", type=Path, help="Downloaded ChessBench directory")
    king_capture_extra.add_argument("output", type=Path, help="Completed king-capture dataset directory")
    king_capture_extra.add_argument("--first-shard", type=int, required=True, help="Starting index for the new shard pair")
    king_capture_extra.add_argument("--workers", type=int, default=6)

    policy = sub.add_parser("train-permissive-policy", help="Train the signed 64-square king-capture policy")
    policy.add_argument("data", type=Path)
    policy.add_argument("--variants", type=Path)
    policy.add_argument("--personal", type=Path, default=Path("data/simsim314.npz"))
    policy.add_argument("--output", type=Path, required=True)
    policy.add_argument("--one-hot-policy", action="store_true",
                        help="Train the 16-block policy with a one-hot source and auxiliary taps at blocks 5 and 12")
    policy.add_argument("--deep-one-hot-policy", action="store_true",
                        help="Train the 32-block policy with a private 12-block source branch and legal exploration")
    policy.add_argument("--continue-one-hot-from", type=Path, help="Continue a 16-block checkpoint with a new position budget")
    policy.add_argument("--one-hot-positions", type=int, help="Position budget for the current 16-block training phase")
    policy.add_argument("--one-hot-terminal-lr", type=float, help="Learning rate at the end of the 16-block training phase")
    policy.add_argument("--ema-decay", type=float, help="Track and compare exponential moving-average weights for the 16-block policy")
    policy.add_argument("--weight-average-every", type=int,
                        help="Use a constant LR and sample every N updates for inverse-loss averaging in groups of 20")
    policy.add_argument("--weight-average-test-every", type=int, help="Compare averaged and live weights every N optimizer updates, default 250")
    policy.add_argument("--weight-average-holdout", type=int,
                        help="Reserve this many fixed unseen positions for testing and saving improved averaged weights")
    policy.add_argument("--weight-average-pull", type=float,
                        help="After each optimizer update, move live weights this fraction toward the latest average")
    policy.add_argument("--destination-ensemble", action="store_true",
                        help="Train eight block-16 destination branches with different learning rates")
    policy.add_argument("--source-ensemble", action="store_true",
                        help="Add matching block-8 source branches to a destination ensemble")
    policy.add_argument("--source-side", action="store_true",
                        help="Fine-tune a six-block source branch with a frozen-backbone warm-up")
    policy.add_argument("--lr", type=float, help="Initial learning rate, default 0.001 for a fresh run")
    policy.add_argument("--imitation-weight", type=float, help="Recorded move loss weight, default 1 for a fresh run")
    policy.add_argument("--auxiliary-checkpoint", type=Path, help="Freeze this backbone and train the block-8 and block-11 heads")
    policy.add_argument("--auxiliary-weight", type=float, help="Weight of the sum of the two auxiliary legality losses")
    policy.add_argument("--backbone-lr", type=float, help="Train the auxiliary run's backbone at this separate learning rate")
    policy.add_argument("--extension-checkpoint", type=Path, help="Extend this joint policy by eight residual blocks")
    policy.add_argument("--extension-lr", type=float, help="Learning rate for the added residual blocks and main heads")
    policy.add_argument("--previous-policy-weight", type=float, help="Weight of the first-stage policy loss in the extended run")
    policy.add_argument("--replace-extension-aux", type=Path, help="Train a replacement destination auxiliary head on this frozen 22-block checkpoint")
    policy.add_argument("--replacement-positions", type=int, help="Position budget for destination auxiliary training")
    policy.add_argument("--replacement-terminal-lr", type=float, help="Learning rate at the end of the auxiliary schedule")
    policy.add_argument("--replacement-lr-schedule", choices=("cosine", "linear", "log"),
                        help="Decay shape for the destination auxiliary learning rate, default cosine")
    policy.add_argument("--continue-auxiliary-from", type=Path, help="Continue trained replacement heads with a fresh schedule")
    policy.add_argument("--joint-replacement", action="store_true",
                        help="Train both second-stage auxiliary heads and fine-tune shared layers at --backbone-lr")
    policy.add_argument("--replacement-board-skip", action="store_true",
                        help="Add a learned board skip to the first 64 channels at every destination auxiliary stage")
    policy.add_argument("--replacement-source-skip", action="store_true",
                        help="Add the selected source to channels 65–128 of each wide destination auxiliary layer")
    policy.add_argument("--batch-size", type=int, default=2048)
    policy.add_argument("--epochs", type=int, default=1)
    policy.add_argument("--steps", type=int, help="Optional number of optimizer updates for this session")
    policy.add_argument("--seed", type=int, default=314)
    policy.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    policy.add_argument("--resume", action="store_true")

    side = sub.add_parser("train-side-moves",
                          help="Train the move side net on a top-3 expert checkpoint, frozen first, then jointly")
    side.add_argument("data", type=Path, nargs="?", default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates"))
    side.add_argument("--init", type=Path, help="Top-3 expert checkpoint to start from (fresh runs)")
    side.add_argument("--output", type=Path, required=True)
    side.add_argument("--frozen-positions", type=int, default=100_000_000,
                      help="Positions with the expert network frozen and only the side net learning")
    side.add_argument("--joint-positions", type=int, default=300_000_000,
                      help="Positions afterwards with both learning (half child pairs, half side)")
    side.add_argument("--position-budget", type=int,
                      help="Total positions of the run (frozen + joint); settable on resume to extend it. The "
                           "cosine then runs over the new length")
    side.add_argument("--side-batch", type=int, default=1024, help="Side-net positions per step (all their moves)")
    side.add_argument("--side-lr", type=float, default=1e-3, help="Constant learning rate of the frozen phase")
    side.add_argument("--joint-lr", type=float,
                      help="Starting learning rate of the joint phase for both nets (default: where the checkpoint's "
                           "own cosine schedule stopped)")
    side.add_argument("--terminal-lr", type=float, default=1e-4)
    side.add_argument("--pair-weight", type=float, default=1000.0)
    side.add_argument("--rank-share", type=float,
                      help="Share of the side net's loss for the hinge pushing the best move into its top 1/2/4/8 "
                           "(weights 1/k); settable on resume")
    side.add_argument("--pick-share", type=float,
                      help="Share of the value net's loss for the hinge on picking the best of its 5 in game "
                           "decisions (default: --rank-share); settable on resume")
    side.add_argument("--device", default="cuda")
    side.add_argument("--seed", type=int, default=2718, help="Shard order (another than the pretraining's)")
    side.add_argument("--resume", action="store_true")
    side.add_argument("--eval-seconds", type=float, default=120)
    side.add_argument("--play-from", type=int,
                      help="Games against Stockfish from this many positions on (joint phase); settable on resume")
    side.add_argument("--play-games", type=int, default=16, help="Games in parallel")
    side.add_argument("--play-label-workers", type=int, default=4, help="Stockfish processes labelling decisions")
    side.add_argument("--play-opponent-workers", type=int, default=2, help="Stockfish processes playing the opponent")
    side.add_argument("--play-movetime", type=float, default=10, help="Label search per decision, ms, MultiPV over the side top")
    side.add_argument("--play-side-top", default="10",
                      help="Side net moves labelled and trained: N, or LOW-HIGH drawn per game (e.g. 1-16)")
    side.add_argument("--play-value-top", default="5",
                      help="Best side moves the value net chooses from: N, or LOW-HIGH drawn per game")
    side.add_argument("--play-folder", default="play",
                      help="Folder (in the run) for games, labels, Elo history and best-Elo weights; a new one "
                           "starts a new rating window")
    side.add_argument("--records-folder",
                      help="Folder (in the play folder) for the top-10 best-Elo weights; a new name starts a new "
                           "top 10 from the games after it, leaving the old folder as it is; settable on resume")
    side.add_argument("--play-opponents", nargs="+", default=["1:0.3:1675", "2:0.6:1725", "3:0.1:1708"],
                      help="Stockfish opponents as depth:share:elo")
    side.add_argument("--play-elo-k", type=float, default=16)
    side.add_argument("--play-replay", type=float, default=8, help="Draws per labelled decision on average")
    side.add_argument("--play-share", type=float, default=0.25, help="Most of each half batch from games")
    side.add_argument("--play-capacity", type=int, default=50_000, help="Decisions kept in the rolling buffer")
    side.add_argument("--free-balance", type=float,
                      help="Faint balancing route-bias step per batch in free routing (e.g. 5e-5, 1/100 of DeepSeek's)")
    rl = sub.add_parser("rl", help="Explicitly start future legality-only RL (never automatic)")
    rl.add_argument("data", type=Path)
    rl.add_argument("checkpoint", type=Path, help="Converged SFT checkpoint, or an RL checkpoint with --resume")
    rl.add_argument("--output", type=Path, default=Path("runs/legality_rl"))
    rl.add_argument("--method", choices=("exact", "rloo"), default="exact")
    rl.add_argument("--steps", type=int, default=10000, help="Total RL optimizer steps, including resumed steps")
    rl.add_argument("--batch-size", type=int, default=128)
    rl.add_argument("--samples", type=int, default=8, help="Independent raw actions per position for RLOO")
    rl.add_argument("--from-weight", type=float, default=1.0)
    rl.add_argument("--to-weight", type=float, default=1.0)
    rl.add_argument("--lr", type=float, default=None, help="New runs default to 0.0001; on resume, an explicit value overrides the saved rate")
    rl.add_argument("--seed", type=int, default=314)
    rl.add_argument("--threads", type=int, default=1)
    rl.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    rl.add_argument("--cache-positions", type=int, default=4096)
    rl.add_argument("--log-every", type=int, default=10)
    rl.add_argument("--checkpoint-seconds", type=float, default=300)
    rl.add_argument("--resume", action="store_true", help="Resume RL model, optimizer, step, and random state")

    dashboard = sub.add_parser("dashboard", help="Serve a local training or dataset generation dashboard")
    dashboard.add_argument("run", type=Path, nargs="?", default=Path("runs/all_games"))
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument("--architecture", choices=("deep36", "deep68", "deep68-wide", "legal-list10", "legal-list-probe", "legal-list-wide", "legal-list-source32", "legal-list-source32-side", "legal-list-destination32", "destination-resnet32", "king-capture-data"), default=None, help="Choose the dashboard view")

    predict = sub.add_parser("predict", help="Rank legal moves; promotions are always queens")
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("--fen", default="startpos")
    predict.add_argument("--top-k", type=int, default=5)

    demo = sub.add_parser("play-demo", help="Play against a king-capture policy checkpoint in a browser")
    demo.add_argument("checkpoint", type=Path, help="Checkpoint file or specialist checkpoint directory")
    demo.add_argument("--port", type=int, default=8777)
    demo.add_argument("--policy", choices=("main", "auxiliary", "value", "piece-count", "material-cluster", "cluster-ensemble",
                               "expert-system"), default="main")
    demo.add_argument("--material-rules", type=Path, help="Material-clusters JSON for the material-cluster policy")

    system = sub.add_parser("train-cluster-system",
                            help="Fine-tune all material-cluster models jointly on move deltas and scores")
    system.add_argument("data", type=Path, nargs="?", default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates"))
    system.add_argument("--variants", type=Path, default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates-king-capture"))
    system.add_argument("--source", type=Path, default=Path("/mnt/verb/chess-tiny/runs/move-value-material-clusters"),
                        help="Directory with the cluster-NN/last.pt checkpoints to start from")
    system.add_argument("--rules", type=Path,
                        default=Path("/mnt/verb/chess-tiny/analysis/material-inventories-2026-11-24/material-clusters.json"))
    system.add_argument("--output", type=Path, required=True)
    system.add_argument("--pairs", type=int, default=200_000_000)
    system.add_argument("--batch-size", type=int, default=1024)
    system.add_argument("--lr", type=float, default=0.0003)
    system.add_argument("--terminal-lr", type=float, default=0.00003)
    system.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    system.add_argument("--seed", type=int, default=314)
    system.add_argument("--resume", action="store_true")
    system.add_argument("--eval-seconds", type=float, default=60, help="Held-out move-selection check interval")
    system.add_argument("--threads", type=int, default=2, help="CPU threads for torch")

    experts = sub.add_parser("train-expert-value",
                             help="Train the gated 64-expert value system on best-move vs other-move differences")
    experts.add_argument("data", type=Path, nargs="?", default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates"))
    experts.add_argument("--output", type=Path, required=True)
    experts.add_argument("--positions", type=int, default=250_000_000, help="Training positions (one pair each)")
    experts.add_argument("--batch-size", type=int, default=2048, help="Positions per step (two boards each)")
    experts.add_argument("--lr", type=float, default=0.001)
    experts.add_argument("--terminal-lr", type=float, default=0.0001)
    experts.add_argument("--score-weight", type=float, default=0.5, help="Weight of the child-score loss")
    experts.add_argument("--model", choices=("gated-experts", "residual-bins", "residual-top3"), default="gated-experts",
                         help="gated-experts: 64 x 256 gated experts; residual-bins: 32 residual 32-wide experts "
                              "over 32 win-probability bins; residual-top3: 80 residual experts of 10 blocks, the "
                              "gate's top 3 per board (resume keeps the checkpoint's model)")
    experts.add_argument("--pair-weight", type=float, default=10.0,
                         help="residual-bins: weight of the best-vs-other difference beside the bin cross-entropy")
    experts.add_argument("--balance-weight", type=float, default=0.0,
                         help="residual-bins: weight of the even-expert-usage term (1 when all experts share the batch)")
    experts.add_argument("--nudge", type=float,
                         help="residual-bins, training only: a nudged board hands a random gate share up to this to one "
                              "random expert, so no expert stops getting gradient (default 0; on resume, keeps the run's)")
    experts.add_argument("--nudge-rate", type=float,
                         help="residual-bins: chance that a training board is nudged (default 0.01)")
    experts.add_argument("--wake-rate", type=float,
                         help="residual-top3, training only: chance that a board wakes a random 4th expert (default 1/250)")
    experts.add_argument("--wake-share", type=float,
                         help="residual-top3: the woken expert's share of every slot (default 0.25)")
    experts.add_argument("--bias-until", type=int,
                         help="residual-top3: balance the load with the route bias until this many positions, then "
                              "let the gate choose freely (default: balance throughout)")
    experts.add_argument("--weak-ratio", type=float,
                         help="residual-top3: an expert is weak (woken, and lifted in free routing) when its running "
                              "load is below this fraction of the busiest expert's (default 0.005)")
    experts.add_argument("--bias-fade", type=int,
                         help="residual-top3, free routing: positions over which the route bias fades linearly to "
                              "zero after --bias-until (default: kept)")
    experts.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    experts.add_argument("--seed", type=int, default=314)
    experts.add_argument("--resume", action="store_true")
    experts.add_argument("--eval-seconds", type=float, default=90, help="Held-out move-selection check interval")
    experts.add_argument("--reference", type=Path, help="Material-cluster run scored once as the chart baseline")
    experts.add_argument("--reference-rules", type=Path,
                         default=Path("/mnt/verb/chess-tiny/analysis/material-inventories-2026-11-24/material-clusters.json"))

    rl = sub.add_parser("train-stockfish-rl",
                        help="Play weak Stockfish with the expert system and train on its biggest mistakes")
    rl.add_argument("--init", type=Path, default=Path("/mnt/verb/chess-tiny/runs/move-value-gated-experts-2026-11-26/last.pt"),
                    help="Expert-system checkpoint to start from (its Adam state and data cursor carry over)")
    rl.add_argument("--output", type=Path, required=True)
    rl.add_argument("--data", type=Path, help="Replay dataset (default: the one the checkpoint trained on)")
    rl.add_argument("--stockfish", type=Path, default=Path(".tools/stockfish-14.1/usr/games/stockfish"))
    rl.add_argument("--opponents", nargs="+", default=["1:0.3:1675", "2:0.6:1725", "3:0.1:1708"],
                    help="Stockfish opponents as depth:share:elo; each game draws one by share")
    rl.add_argument("--label-depth", type=int, default=5, help="Stockfish depth that scores every model move")
    rl.add_argument("--win-scale", type=float, default=0.0024, help="p_win = sigmoid(scale * centipawns)")
    rl.add_argument("--games", type=int, default=8, help="Games played in parallel")
    rl.add_argument("--max-games", type=int, default=0, help="Stop after this many games (0: run until stopped)")
    rl.add_argument("--label-workers", type=int, default=8)
    rl.add_argument("--opponent-workers", type=int, default=8, help="Stockfish threads playing the opponent side")
    rl.add_argument("--opening-plies", type=int, default=8, help="Up to this many random plies open each game")
    rl.add_argument("--max-plies", type=int, default=400, help="Plies after the opening before a game is drawn")
    rl.add_argument("--min-regret", type=float, default=0.05, help="Regret that makes a move a mistake")
    rl.add_argument("--mistake-slots", type=int, default=2000, help="Mistakes in the rolling training buffer")
    rl.add_argument("--position-slots", type=int, default=8000, help="Other pairs in the rolling training buffer")
    rl.add_argument("--alternatives", type=int, default=1,
                    help="Moves paired with the best per labelled position: the chosen one plus random rejected "
                         "ones (Stockfish scored them all), so one label gives up to this many pairs")
    rl.add_argument("--replay-ratio", type=float, default=16,
                    help="Game pairs trained per new position (about how often each is trained while buffered)")
    rl.add_argument("--batch-size", type=int, default=512, help="Pairs per step (game + dataset)")
    rl.add_argument("--game-fraction", type=float, default=0.5, help="Share of each batch from game positions")
    rl.add_argument("--mistake-oversample", type=int, default=3, help="Times a mistake is trained per good decision")
    rl.add_argument("--blunder-oversample", type=int, default=5, help="Times a blunder (regret >= 20 pp) is trained")
    rl.add_argument("--inject", action="store_true",
                    help="Train on the dataset at full speed and inject the game pairs the replay ratio earns "
                         "(at most --game-fraction of a batch) instead of pacing all training to the games")
    rl.add_argument("--positions", type=int, default=0,
                    help="With --inject: complete once this many dataset positions are trained, counted as in the "
                         "base run (game pairs excluded); 0: no limit")
    rl.add_argument("--checkpoint-seconds", type=float, default=300, help="How often last.pt is written")
    rl.add_argument("--reset-best", action="store_true",
                    help="Once, after the rating has settled: forget the highest Elo so far (its file is renamed "
                         "before-reset-...) so the next game saves a new highest_new_elo_<elo>.pt")
    rl.add_argument("--unique-positions", action=argparse.BooleanOptionalAction, default=True,
                    help="Label and train each position once: skip positions seen among the recent labelled ones")
    rl.add_argument("--lr", type=float, default=1e-4)
    rl.add_argument("--holdout-every", type=int, default=10, help="Every n-th game is never trained on")
    rl.add_argument("--game-holdout", type=int, default=3000, help="Held-out game positions in the fixed test set")
    rl.add_argument("--eval-seconds", type=float, default=600)
    rl.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    rl.add_argument("--seed", type=int, default=2026)
    rl.add_argument("--best-games", type=int, default=200,
                    help="Games before highest_new_elo_<elo>.pt (the weights at the highest Elo) may be saved, so the rating settles")
    rl.add_argument("--elo-k", type=float, default=16, help="Elo K factor: rating change per game = K * (score - expected)")
    rl.add_argument("--resume", action="store_true")
    rl.add_argument("--seed-labels", type=Path, nargs="+",
                    help="Earlier runs' labels/ folders, oldest first: fill the buffer and held-out games")

    all_cacher = sub.add_parser("cache-clusters", help="Extract every cluster's positions in one pass over the data")
    all_cacher.add_argument("data", type=Path, nargs="?", default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates"))
    all_cacher.add_argument("--variants", type=Path, default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates-king-capture"))
    all_cacher.add_argument("--rules", type=Path, required=True)
    all_cacher.add_argument("--output", type=Path, required=True, help="Directory receiving one cluster-<id> cache each")
    all_cacher.add_argument("--seed", type=int, default=314)

    cacher = sub.add_parser("cache-cluster", help="Extract one cluster's scored positions into a reusable cache")
    cacher.add_argument("data", type=Path, nargs="?", default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates"))
    cacher.add_argument("--variants", type=Path, default=Path("/mnt/verb/chess-tiny/datasets/chess-av-mates-king-capture"))
    cacher.add_argument("--rules", type=Path, required=True)
    cacher.add_argument("--cluster", type=lambda text: int(text) if text.isdigit() else text, required=True)
    cacher.add_argument("--output", type=Path, required=True)
    cacher.add_argument("--index-directory", type=Path, help="Existing row-index cache for this cluster, to skip matching")
    cacher.add_argument("--seed", type=int, default=314)

    splitter = sub.add_parser("split-cluster", help="Split one material cluster into equal, centered, connected halves")
    analysis = Path("/mnt/verb/chess-tiny/analysis/material-inventories-2026-11-24")
    splitter.add_argument("--inventories", type=Path, default=analysis / "clustered-inventories.csv")
    splitter.add_argument("--rules", type=Path, default=analysis / "material-clusters.json")
    splitter.add_argument("--cluster", help="Cluster to split; default: the highest final score MAE in --from-run")
    splitter.add_argument("--from-run", type=Path, default=Path("/mnt/verb/chess-tiny/runs/move-value-material-clusters"))
    splitter.add_argument("--output", type=Path, required=True, help="Directory for the new rules and split report")
    splitter.add_argument("--run", type=Path, help="New run directory linking the unchanged clusters from --from-run")

    beam = sub.add_parser("beam-search", help="Beam search with an expert value model: expand the best 1000 positions per iteration")
    beam.add_argument("--checkpoint", type=Path, default=Path("/mnt/verb/chess-tiny/runs/residual-bins-games-2026-11-27"),
                      help="A checkpoint file, or a run folder (see --choice)")
    beam.add_argument("--choice", default="best", help="In a run folder: best, latest, elo-<n>, start, ...")
    beam.add_argument("--fen", default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    beam.add_argument("--beam", type=int, default=1000, help="Positions expanded per iteration")
    beam.add_argument("--iterations", type=int, default=30, help="Stop after this many iterations if no move is revealed")
    beam.add_argument("--max-depth", type=int, help="Never expand positions this many plies from the root")
    beam.add_argument("--plies", type=int, default=1, help="Play this many moves, each with its own search")
    beam.add_argument("--top", type=int, default=5, help="Root moves to list")
    beam.add_argument("--device", help="Default: cuda if available")
    beam.add_argument("--threads", type=int, default=2)

    cluster = sub.add_parser("cluster-engine", help="Single-move engine over all material-cluster value models")
    cluster.add_argument("--run", type=Path, default=Path("/mnt/verb/chess-tiny/runs/move-value-material-clusters"))
    cluster.add_argument("--rules", type=Path,
                         default=Path("/mnt/verb/chess-tiny/analysis/material-inventories-2026-11-24/material-clusters.json"))
    cluster.add_argument("--fen", default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    cluster.add_argument("--plies", type=int, default=1, help="Self-play this many single-move plies")
    cluster.add_argument("--top", type=int, default=5, help="Candidate moves to list for the first ply")
    cluster.add_argument("--info", action="store_true", help="List the cluster models and exit")
    args = parser.parse_args()
    if args.command == "parse":
        from .data import parse_pgns
        print(json.dumps(parse_pgns(args.pgns, args.output, args.player), indent=2))
    elif args.command == "merge":
        from .merge import merge_pgns
        print(json.dumps(merge_pgns(args.pgns, args.output), indent=2))
    elif args.command == "train":
        from .train import train as run_training
        run_training(args)
    elif args.command == "rl":
        from .experiments.legality_rl import run_legality_rl
        run_legality_rl(args)
    elif args.command == "train-deep":
        from .experiments.deep_train import train_deep
        args.output = args.output or Path("runs") / args.architecture
        train_deep(args)
    elif args.command == "cache-legality":
        from .experiments.legality_cache import prepare_legality_cache
        prepare_legality_cache(args)
    elif args.command == "collect-stockfish":
        from .selfplay import collect_stockfish
        collect_stockfish(args)
    elif args.command == "train-stockfish-side":
        from .selfplay_side import train_stockfish_side
        train_stockfish_side(args)
    elif args.command == "train-stockfish-joint":
        from .experiments.selfplay_joint import train_stockfish_joint
        train_stockfish_joint(args)
    elif args.command == "validate-stockfish-side":
        from .experiments.selfplay_validation import validate_stockfish_side
        validate_stockfish_side(args)
    elif args.command == "train-chessbench":
        from .train_chessbench import train_chessbench
        train_chessbench(args)
    elif args.command == "train-reconstruction":
        from .experiments.train_reconstruction import train_reconstruction
        train_reconstruction(args)
    elif args.command == "train-value-delta":
        from .value_delta import train, train_piece_counts
        if not args.by_piece_count and (args.piece_layer_norm or args.piece_binned or args.piece_index_cache):
            parser.error("Piece-count options require --by-piece-count.")
        (train_piece_counts if args.by_piece_count else train)(args)
    elif args.command == "train-material-value":
        if args.write_cache is not None and args.cache_rules is None:
            parser.error("--write-cache requires --cache-rules.")
        from .experiments.train_material_value import train_material_value, train_remaining_material
        (train_remaining_material if args.remaining else train_material_value)(args)
    elif args.command == "benchmark-king-capture":
        from .king_capture import benchmark
        print(json.dumps(benchmark(args), indent=2))
    elif args.command == "benchmark-king-capture-gpu":
        from .experiments.king_capture_cuda import benchmark
        print(json.dumps(benchmark(args), indent=2))
    elif args.command == "generate-king-capture":
        from .experiments.king_capture_dataset import generate
        print(json.dumps(generate(args), indent=2))
    elif args.command == "extend-king-capture":
        from .experiments.king_capture_extend import extend
        print(json.dumps(extend(args), indent=2))
    elif args.command == "train-permissive-policy":
        from .permissive_policy import train
        train(args)
    elif args.command == "dashboard":
        from .dashboard import serve
        serve(args.run, args.port, args.architecture)
    elif args.command == "play-demo":
        from .experiments.play_demo import serve
        if args.policy in ("material-cluster", "cluster-ensemble") and args.material_rules is None:
            parser.error(f"--policy {args.policy} requires --material-rules.")
        serve(args.checkpoint, args.port, policy=args.policy, material_rules=args.material_rules)
    elif args.command == "train-cluster-system":
        from .train_cluster_system import train_cluster_system
        train_cluster_system(args)
    elif args.command == "train-expert-value":
        from .train_expert_value import train_expert_value
        train_expert_value(args)
    elif args.command == "train-side-moves":
        from .train_side_moves import train_side_moves
        if not args.resume and args.init is None:
            parser.error("--init is required for a fresh run")
        train_side_moves(args)
    elif args.command == "train-stockfish-rl":
        from .stockfish_rl import train_stockfish_rl
        print(train_stockfish_rl(args))
    elif args.command == "cache-clusters":
        from .experiments.train_material_value import extract_all_cluster_caches
        print(json.dumps({str(key): count for key, count in extract_all_cluster_caches(args).items()}, indent=2))
    elif args.command == "cache-cluster":
        from .experiments.train_material_value import extract_cluster_cache
        print(json.dumps(extract_cluster_cache(args), indent=2))
    elif args.command == "split-cluster":
        from .experiments.split_cluster import print_report, split
        print_report(split(args))
    elif args.command == "beam-search":
        from .experiments.beam_engine import run
        run(args)
    elif args.command == "cluster-engine":
        from .cluster_engine import run
        run(args)
    elif args.command == "predict":
        import chess
        from .predict import load_model, rank_legal_moves
        board = chess.Board() if args.fen == "startpos" else chess.Board(args.fen)
        print(json.dumps(rank_legal_moves(load_model(args.checkpoint), board, args.top_k), indent=2))
