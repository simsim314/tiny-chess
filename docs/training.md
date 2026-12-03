# How the network was trained

The network in [`weights/tiny-chess-1305.pt`](../weights/tiny-chess-1305.pt) has **1,627,073 parameters**. It was trained from random weights in three stages between 29 November and 1 December 2026, in about 54 hours of wall time on one GPU. The training code is PyTorch and lives in the separate chess-tiny project. The engine reads the `.pt` file directly in C++, and its tests check that its CPU and CUDA versions match PyTorch to about 1e-5.

## Architecture

**Input: 65 tokens.**
- Each square holds one of 16 tokens:
  - empty;
  - the 12 pieces;
  - an en-passant mark;
  - a white or black rook that still has castling rights.
- One more token gives the side to move.
- The board is mirrored so the side to move is always White.
- Each (square, token) pair has a learned 128-d embedding. The embeddings are summed and normalised (LayerNorm).
- There is no move history and no move counters, so the network cannot see repetitions or the 50-move rule. The search handles those.

**Trunk: a sparse mixture of experts.**
- A gate (128 → 80) picks the **top 3 of 80 experts** for each position.
- Each expert is a 128 → 32 projection followed by 10 residual blocks of 32 × 32.
- Only the three chosen experts run.
- Expert load is balanced with a learned routing bias, in the style of DeepSeek-V3's auxiliary-loss-free method. By the end, 77 of the 80 experts were in use.

**Value head (v).**
- The three experts' outputs, weighted by the gate, feed a softmax over 32 bins with centres spaced evenly from 0 to 1.
- v is the expected value over the bins: the win probability for the side to move.

**Move head (q), one value for every legal move.**
- Each move gets a 32-d code built from the squares it changes, using from, to and capture tables.
- At each of the 30 expert blocks (3 experts × 10 blocks), the move code and the block's hidden state produce 4 "taps". That gives 120 features per move.
- A small MLP (120 → 8 → 1) and a sigmoid turn them into q: the mover's win probability after the move.
- The board is encoded once, and each move then costs about 4.8K multiply-adds. That's why one evaluation can score every legal move.

Moves come from the rules: all legal moves, with promotion to a queen only. There is no legality head.

| Part | Parameters |
|---|---|
| Embedding, gate, experts, value head | 1,319,792 |
| Move head (q) | 307,281 |
| **Total** | **1,627,073** |

## Data

**[Ramora0/chess-av-mates](https://huggingface.co/datasets/Ramora0/chess-av-mates)** on Hugging Face (CC-BY-4.0).
- 527.6M positions, each with a win probability (`p_win`) for **every legal move**.
- The dataset card cites the ChessBench paper ([Ruoss et al., 2024, arXiv 2402.04494](https://arxiv.org/abs/2402.04494)). ChessBench's action values come from Stockfish.
- Shards 0804–0811 were held out for evaluation.

## Stage A: value trunk (210M positions, about 1.5 h)

- Each training example is a pair of child positions: the dataset's best move and one other move chosen at random.
- **Loss:**
  - a two-hot cross-entropy over the 32 value bins, against the target 1 − p_win;
  - plus 1000 × the squared error of the predicted gap between the best and the other move;
  - plus a small expert-balance term.
- **Settings:** batch of 2048, Adam, learning rate on a cosine from 1e-3.
- An earlier attempt failed: its gate collapsed onto a few experts. That's why the routing-bias balancing was added.

## Stage B: move head (400M positions, about 4.8 h)

- First 100M positions: the trunk is frozen and only the move head trains, at learning rate 1e-3.
- Next 300M positions: both parts train, with the learning rate on a cosine from 6.6e-4 to 1e-4.
- **Move-head loss:**
  - binary cross-entropy of q against p_win for every legal move (about 26 per position);
  - plus 1000 × the squared error of each move's gap to the best move.
- Each batch is half value pairs, as in stage A, and half whole positions for the move head.

## Stage C: playing Stockfish, labelled by Stockfish (1.83B positions, about 48 h)

This is online distillation from the net's own games, close to DAgger, rather than reinforcement learning on results.

**Playing.**
- The network plays **without search**:
  - the move head ranks every move by q;
  - the value head scores the children of the top few moves;
  - the move with the best child value is played.
- **Opponents:** Stockfish 14.1 at depth 1, 2 or 3, in 30%, 60% and 10% of games.
- Every game starts after 0–8 random plies, and the network's colour is random.

**Labelling and training.**
- Each of the network's decisions is labelled by Stockfish 14.1, with a 10 ms MultiPV search over the network's top candidate moves. The win probability is sigmoid(0.0024 · cp), with that scale fitted to the dataset's p_win.
- Labelled decisions go into a rolling buffer and are mixed into the ongoing dataset training, making up at most 25% of each batch. The network therefore learns from the positions it actually reaches.
- From 147M positions on, two hinge losses push Stockfish's best move into the move head's top 1/2/4/8, and into the value head's choice among the moves it scores.
- **Learning rate:** 1e-4, then 1e-5 from 762M positions.
- From 859M positions, the number of top moves the value head scores was drawn at random from 1–16 in each game.
- **Volume:** about 549k games and 19.8M Stockfish-labelled decisions up to the shipped checkpoint.

## Which checkpoint and the "1305" in its name

- The trainer saves a checkpoint whenever the network's **performance over the last 500 games** reaches a new high.
- That rating is measured on a private scale: Stockfish at depth 2 is *assumed* to be 1725, and depths 1 and 3 are fitted from a 3,000-game round robin.
- The shipped file is the highest record, **1305**, after game 255,456 (1.83B positions in stage C).
- 1305 is the peak of a noisy series. The 500-game average was about 1190–1207 in that phase.
- It is the no-search player's rating, on a different scale from the engine's ratings in the README. The engine's ratings use Stockfish's calibrated `UCI_Elo` levels.

**Held-out results at this checkpoint:**
- the value head picks the dataset's best move in **42.9%** of positions, with mean regret 0.042;
- the move head alone picks it in **39.9%**, with mean regret 0.060;
- in games, the chosen move matched Stockfish's best in about 42% of decisions.

In total, about 2.44B dataset positions were processed (stages A–C), roughly 4.7 passes over the training shards.
