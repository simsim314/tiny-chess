# Legality-only post-training

Status: stopped safely at update **30,705** at the user's request. Its final
checkpoint is preserved. The replacement [Deep68 network](deep68.md) is
implemented separately; a full training run has not been started.

Started on 19 November 2026 at the user's request. Supervised training was
stopped safely during epoch 248 with a final checkpoint. The previous RL run used
exact rewards, a target of 1,000,000 total updates, and batches of 128. Its
learning rate started at 0.0001 and was reduced to 0.00001 after update 9,341.
It was extended from the original 10,000-update target by resuming the
checkpoint at update 6,904, including optimizer and random state.
Supervised checkpoints remain in `runs/all_games`; RL writes to
`runs/legality_rl`. There is no automatic stage transition.

## Recommendation and research

My recommendation for this network is to optimize the exact expected legality
reward, with separate source and destination objectives. This is a
problem-specific use of a known, finite action space, not a claim of a new
state-of-the-art algorithm. The implementation also offers on-policy RLOO for
comparison.

Current [TRL RLOO documentation](https://huggingface.co/docs/trl/main/en/rloo_trainer)
describes sampling groups, a leave-one-out reward baseline, and a single-update
REINFORCE objective. That fits a verifiable binary reward without requiring a
learned critic. The implementation here specializes that estimator to the
network's source and destination choices, with one fresh group per update.

[GRPO](https://arxiv.org/abs/2402.03300) is another group-based policy optimizer.
[Dr. GRPO](https://arxiv.org/abs/2503.20783) examines biases in GRPO-style
optimization. Here, each head has only 64 square choices and the complete reward
is directly computable; exact expectations avoid action-sampling variance and
groups containing only successes or only failures. This is why exact reward is
the default instead of adding a more complex sampled optimizer.

[DPO](https://arxiv.org/abs/2305.18290) optimizes preference pairs. Legal/illegal
pairs could be constructed, but they are unnecessary when all action rewards
are known. [DDPO](https://rl-diffusion.github.io/) is denoising diffusion policy
optimization, intended for diffusion models; this network is categorical.

The code uses the existing PyTorch and python-chess dependencies. It does not
install TRL, a reward model, a chess engine, or additional neural networks.

## Position-dependent source and destination rewards

For a position `b`, let:

- `F(b)` be the source squares with at least one legal move.
- `T(b, s)` be the legal destination squares for source `s` in position `b`.

Both sets and their sizes vary with the position. The 4,096 possible from/to
pairs include every combination, including illegal ones. They are not a fixed
list of legal moves. In the starting position, ten source squares have legal
moves, with two destinations each, giving twenty legal moves.

The rules oracle handles blocked pieces, pins, check evasion, castling, en
passant, and promotion. All promotions are queens. A source containing one of
our pieces is still invalid if that piece has no legal move.

Rewards are separate:

| Choice | Reward |
| --- | --- |
| Source belongs to `F(b)` | +1 |
| Source does not belong to `F(b)` | -1 |
| Destination belongs to `T(b, s)`, given a valid source | +1 |
| Destination does not belong to `T(b, s)`, given a valid source | -1 |
| Destination attached to an invalid source | No destination loss |

There is no reward for winning, captures, material, engine evaluation, matching
the played move, or choosing one legal move over another. RL loads position
features only; it does not load the recorded source/destination move labels.
All input positions remain training positions, with no held-out partition.

The default exact losses are:

```text
L_from(b) = 1 - sum[s in F(b)] P(s | b)

L_to(b) = average[s in F(b)] (
    1 - sum[t in T(b, s)] P(t | b, s)
)

L = from_weight * mean[L_from] + to_weight * mean[L_to]
```

Each term minimizes invalid-action probability, equivalently maximizing its
binary reward up to a positive scale and a constant. Increasing legal mass is
the same as decreasing illegal mass because each policy sums to one.

The destination head receives equal training weight for each valid source in
that position. Its loss has no dependency on the source-head probabilities, so
the source head cannot reduce that loss just by avoiding a difficult piece.
Positions are averaged equally even when they have different numbers of valid
sources. The network trunk remains shared, as in the original architecture.

No probabilities are renormalized using the legal mask before computing the
loss. The mask supplies reward labels only. Training an already filtered legal
move picker would hide the errors we want the raw network to learn to avoid.

## RLOO alternative

The optional RLOO method samples from the raw source policy and labels each
sample using `F(b)`. It separately samples destinations for every valid source,
labeling them using that source's `T(b, s)`. Each group uses:

```text
baseline_i = mean(reward_j for j != i)
advantage_i = reward_i - baseline_i
loss = -mean(advantage_i * log_probability_i)
```

Advantages are detached. There is one optimizer update per fresh group, with no
reused off-policy samples, reference-policy penalty, entropy bonus, or reward
standard-deviation normalization. Each reward remains purely about legality.
An all-equal-reward group produces zero policy gradient; the exact method has
no such action-sampling issue. The RLOO surrogate has a different numerical
scale from the exact probability loss, so their scalar loss values are not
directly comparable.

## Launch and resume commands

Initialize from the chosen SFT checkpoint. The initialization uses its weights
and starts a fresh optimizer.

```bash
.venv/bin/python -m chess_tiny rl data/simsim314.npz runs/all_games/last.pt \
  --method exact --steps 10000 --output runs/legality_rl
```

`--from-weight 1 --to-weight 1` is the default. For a source-only initial stage,
use `--to-weight 0` and a separate output directory. No automatic curriculum or
stage transition is configured.

To compare sampled RLOO later, use a different output directory:

```bash
.venv/bin/python -m chess_tiny rl data/simsim314.npz runs/all_games/last.pt \
  --method rloo --samples 8 --steps 10000 --output runs/legality_rloo
```

To resume a future RL run, pass its checkpoint and `--resume`. `--steps` is the
total target number of RL optimizer updates, including updates already saved:

```bash
.venv/bin/python -m chess_tiny rl data/simsim314.npz runs/legality_rl/last.pt \
  --resume --method exact --steps 20000 --output runs/legality_rl
```

On resume, omitting `--lr` preserves the saved learning rate. An explicit
`--lr 0.00001` changes the optimizer's rate while preserving its moments and
update counts.

Model checkpoints save every five minutes and at completion or a graceful stop.
They retain the optimizer, random state, step, and processed-position count.
Initialization checkpoints are preserved; output into the SFT folder is refused.
RL checkpoint files work with the existing `predict` command.

Each RL step samples existing positions uniformly with replacement. Metrics
include separate from/to losses, source legal probability, destination legal
probability averaged over valid sources, joint legal-move probability, raw
source legality, and raw full-move legality. The last two are measured before
the legal move picker. Reports are written to the new RL directory; the active
supervised reports are preserved. The main dashboard on port 8765 now follows
the RL run and plots RL loss and raw illegal-move percentage. Source and
destination illegal rates are also displayed. Conditional destination rate is
left blank when a batch contains no valid raw source choices.

## Verification status

The RL tests have now been executed. `tests/test_legality_rl.py` covers
variable legal sets, special rules, policy normalization, separate gradient
signals, zero destination penalty for invalid sources, bounded oracle caching,
and future training/resume behavior on temporary fixture data.
