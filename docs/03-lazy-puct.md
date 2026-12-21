# 3. Lazy PUCT

PUCT is the tree search of AlphaZero and Leela Chess Zero. It grows a tree from the root, one *visit* at a time:

1. **Select**: from the root, repeatedly pick the child with the highest score
   `Q + U`, where `Q` is the child's average value (for the player choosing) and
   `U = cpuct · P · sqrt(N_parent) / (1 + N_child)` favours moves with a high prior `P` and few visits.
2. **Expand and evaluate** the position reached: the network gives its value and the priors of its moves.
3. **Back up**: add the value to every node on the path, negated at each level (what is good for one side is bad
   for the other).

After the search, the move with the most visits is played. Strength comes from the network's priors steering
visits towards good moves and its values judging the positions where visits end.

## The lazy part

Expanding a node is the expensive part: generate the legal moves, compute every move's features (including whether
the position after it is violent), and run the move head over all of them. Most nodes in a PUCT tree are visited
only once or twice, so most of that work is wasted. **Lazy PUCT** splits a node's life in two:

* **first visit: value only.** A new node is evaluated by the network's value; no moves, no priors.
* **visits 2 … E: free.** They back up the same value again without any network call (`expand_visits`, E = 4).
* **visit E + 1 expands it.** Now the move head runs and the node gets its edges, sorted by prior.

A visit to a node that was never valued costs one value evaluation; a node only pays for its priors once the search
has come back to it several times. In this engine roughly 28% of visits need a value evaluation and 10% an
expansion; the rest are free.

## The details that matter (all from lc0)

* **cpuct grows with visits**: `cpuct(N) = 2.3 + 5.88 · ln(1 + N / 38739)`, so a heavily visited node explores more.
* **First-play urgency**: an unvisited move gets `Q = Q_parent − 0.9 · sqrt(Σ P of the visited moves)`; once the good
  moves have been tried, the remaining ones look worse.
* **Policy temperature 0.84** flattens the priors a bit (`softmax(logit / 0.84)`).
* **Terminal nodes** (mate, stalemate, 50-move rule, insufficient material, repetition) get exact values and take any
  number of visits.
* **Repetitions**: a position repeated once along the path (or with the game history before the root) counts as a
  draw. A 64-bit "bloom filter" of the positions since the last capture or pawn move makes the check cheap: most
  nodes can rule out a repetition with one AND.

These parameters were tuned for this engine's earlier CPU version; [chapter 6](06-uci-testing-and-strength.md) lists
what has and hasn't been tuned since.

## Why PUCT on a GPU at all

Alpha-beta engines (Stockfish) search millions of positions per second on CPUs with a tiny incremental network.
PUCT engines (Leela) search thousands of positions per second with a huge network on a GPU. This engine sits in
between: a Stockfish-sized network, evaluated millions of times per second, by a PUCT search that runs **entirely
on the GPU**. The next chapter shows how a search, which is a sequential algorithm, can run on thousands of GPU
threads.
