# Chess-tiny training handoff

19 November 2026

The model learned legality on the roughly one million positions from `simsim314` games. On fresh Stockfish positions, both source heads chose illegal squares about **3%** of the time. The next run needs a much larger and more varied self-play corpus. The main architecture change still to make is to give the destination network the same 32D descriptor that feeds the legal-move-list decoder.

## 1. Train the 32D descriptor with complete legal move lists

The PGN training set contains **1,003,234 moves by `simsim314`** from **31,211 standard games**. Each example is the position immediately before the player's move. Underpromotions were excluded as training targets and still replayed to retain later eligible positions. Legality masks allow queen promotions.

The position encoder averages learned 32D vectors for piece, square, and side-to-move combinations, plus separate vectors for the side to move, castling rights, en passant file and side, and the two FEN counters. The halfmove vector scales by `halfmove / 50` and the fullmove vector by `fullmove / 100`.

```text
32D position embedding → 10 residual blocks (32 → 8 → 32) → z_board (32D)
z_board → projection to 1024 → 12 residual blocks (1024 → 256 → 1024)
        → 4096 independent legal-move logits
```

The decoder predicts the complete move mask, indexed by `64 * from_square + to_square`. The loss uses class-balanced binary cross-entropy plus `0.25 × precision penalty` and `0.25 × exact-list penalty`. Exact match requires all 4,096 decisions to be correct at the zero-logit threshold. We explored the same idea with a 64D encoder before training and saving the 32D version. The saved 32D decoder achieved **100% exact lists on the PGN training set**. Its generalization to unseen positions was measured later in the Stockfish experiment.

## 2. Train the from-square heads

Start from `z_board`. The source branch has **14 residual blocks before fusion and two after it**. At fusion, add a separate 32D position embedding and the mean learned embedding of every square occupied by the side to move. This includes pieces with no legal move. The main head is a `32 → 64` classifier. The larger parallel helper is `32 → 256 → 1024 → 256 → 64` and reads the same final source features. Each head predicts one of 64 squares in a single softmax.

We initially trained with a recorded source target and a legality penalty, lowered the recorded target's weight, then set it to zero. We trained the helper with the source features frozen first. The next PGN stage trained the helper and the **last 15 of the 16 source residual blocks**, along with the main classifier. Both groups used LR `0.00001`. That is the 15-layer source stage. The PGN checkpoint saved as `runs/legal-list-source32-joint/last.pt` retained the verified 100% exact legal lists on training positions.

For either source head, take the raw argmax. A source is legal if at least one move in the position's legal list starts there. Apply a penalty only when the raw choice is illegal. The penalty is the negative log of the total softmax probability assigned to legal source squares, divided by `log(64)`.

## 3. Train to-square prediction with a supplied source

An earlier destination experiment added a board embedding weighted by the softmax over source squares. The latest destination run switched to a standalone network so the destination could train independently of source prediction errors. It used a supplied `from_square` and summed a dedicated 32D board embedding with a learned 32D embedding of that square. Eight `32 → 8 → 32` residual blocks follow. The parallel destination helper reads block 3 and uses `32 → 256 → 1024 → 256 → 64`. The small `32 → 64` destination head reads block 8.

The destination targets are legal moves **from the supplied square**. The saved run used 50% legality and 50% recorded destination loss where a matching recorded move was available. The helper's loss weight was `0.1`. The run is paused at step **116,070** in `runs/destination-resnet32-provided/last.pt`. The staged next objective gives recorded destination weight `0` and legality weight `1`. The archived checkpoint still reflects the mixed objective.

## 4. Audit and fine-tune on Stockfish self-play

Generate games with Stockfish 16 at depth two per move, after four random opening plies. Deduplicate on full FEN, use queen-only legal labels, and keep generating while training. The collector ran with **20 workers** and saved **5,430,307 unique training positions**. The trainer used a rolling window of the newest one million labeled positions. The separate **100,000-position** validation set was fixed and excluded from the training database.

First, freeze everything except the parallel source helper and fine-tune it at `0.00001` using source legality only. This reduced its held-out illegal-source rate from about **3.19%** to **2.44%**. Next, unfreeze the full network and train the three outputs together. The joint loss was `decoder loss + 10 × main source legality loss + 1 × helper source legality loss`. The final learning rates were **`0.0001` for the main from-square classifier and the parallel from-square helper** and **`0.00001` for the shared encoder, source feature layers, and 4,096-output decoder**. Holdout checks ran every minute and full checkpoints every five minutes.

| Stockfish holdout metric | Before Stockfish training | Last recorded joint validation, pass 1,808 |
| --- | ---: | ---: |
| Main head illegal source rate | 3.158% | 2.107% |
| Parallel helper illegal source rate | 3.186% | 2.107% |
| Exact legal move lists | 13.744% | 19.699% |

The approximately 3% result is the chance that the raw top **source square has no legal move**. The decoder's exact-list metric measures a different outcome. Its holdout score fell to 7.084% after the first minute of joint training and later recovered to 19.699%. The latest checkpoint is **pass 1,818, step 443,128**, with Adam state. The table reports the last timed validation, which was at pass 1,808.

## 5. Add the legal-list descriptor to the destination

Use the `z_board` output of the ten-block encoder, immediately before its projection to 1024. The existing standalone destination network already learns the other two inputs:

```text
destination_input = destination_position(board)     # dedicated 32D board embedding
                  + destination_sources(from_square) # learned 32D source embedding
                  + z_board                         # same 32D descriptor used by the legal-list decoder

destination_input → blocks 1–3 ┬→ parallel destination helper
                               └→ blocks 4–8 → main destination classifier
```

Initialize from the saved checkpoints. Freeze the upstream source and legal-list encoder for the first destination comparison so it measures what the descriptor contributes. Train with supplied legal source squares, including sources from self-play, using the legality-only objective. At inference, pass the selected source square. Report the raw illegal destination rate conditional on a legal source, and check raw full-move legality separately. This descriptor fusion is the next change to implement.

## 6. Scale the data and resume

One million PGN positions were enough to fit the training positions and left a substantial error on novel self-play positions. The gap persisted through repeated passes over the same boards. Generate substantially more distinct positions across openings, middlegames, and endings. Expand the one-million-position rolling window or sample across a broader history so the extra data reaches the trainer. Compare corpus sizes on the same holdout and track distinct positions sampled separately from the cumulative number of training examples.

The verified Verb archive is `/mnt/verb/chess-tiny/vast-resume-2026-11-19_21-38-31/`. It has the final joint checkpoint, the pre-joint source checkpoint, the paused destination run, the PGN-derived data, the Stockfish collector, and validation reports. `RESUME.md` shows how to regenerate the self-play database, reserve a fresh holdout, and resume the trainer on a GPU. A new holdout should stay fixed for its run, with overlap checked against the new training stream.
