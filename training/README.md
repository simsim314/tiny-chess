# Training the engine's networks

This folder reproduces everything in `../net/` that is not Stockfish's own: the 8 **violent layer stacks** (stage 1)
and the **move head** (stage 2), then exports them, together with Stockfish 19's quantized weights, as raw arrays for
the CUDA engine. `../docs/07-training.md` explains the ideas; this file is the how-to.

| file | role |
|---|---|
| `train_vstacks.py` | stage 1: violent layer stacks on frozen SF19 (binpack data) |
| `move_lines.py` | ChessBench parquet -> 1382-byte move records (stage-2 data workers, held-out file) |
| `train_movehead.py` | stage 2: move head (policy) on frozen SF19 + stage-1 stacks |
| `export_net.py` | checkpoints + SF19 `.nnue` -> `../net/` |
| `split_binpack.py` | 90/10 chunk split of a binpack (stage-1 held-out sets) |
| `nnue/` | minimal vendored [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) (GPL-3) with our loader patch, see `nnue/PATCHES.md` |

All commands below run from this folder. Defaults point into `training/data/` and `training/runs/` (both
gitignored); every path is also a command-line flag (`--sf-net`, `--data`, `--val`, `--stacks`, `--head`, `--out`),
and the environment variables `TRAINING_DATA` (the data folder) and `SF_NET` (the `.nnue`) move the defaults.

## 1. Setup

Python 3.10+, an NVIDIA GPU (the published runs used a GTX 1060 6 GB), CMake and a C++20 compiler.

```bash
# PyTorch with CUDA first (https://pytorch.org), then
pip install -r requirements.txt

# build the C++ binpack loader (lands in nnue/data_loader/cpp/build/, where data_loader/_native.py looks for it)
cmake -S nnue/data_loader/cpp -B nnue/data_loader/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build nnue/data_loader/cpp/build --target training_data_loader -j
python3 -c "import sys; sys.path.insert(0, 'nnue'); import data_loader; print('loader ok')"
```

(`nnue/compile_data_loader.sh` is upstream's profile-guided build; it needs a sample binpack and is optional.)

## 2. Data

Nothing is downloaded by the scripts. Expected layout:

```
data/
  nn-1a298aa575a0.nnue        Stockfish 19's net
  binpacks/*.binpack          stage 1 (Stockfish training data), ~75 GB
  binpacks/split/*.binpack    made by split_binpack.py
  chessbench/0000.parquet ... stage 2 (ChessBench action values), 816 shards, ~70 GB
  val-moves-0809.bin          made by move_lines.py
```

**Stockfish 19 net.** `nn-1a298aa575a0.nnue` (98.5 MB) is the default net of Stockfish 19; Stockfish's
`make net` fetches it, or take it from `https://tests.stockfishchess.org/api/nn/nn-1a298aa575a0.nnue`.

**Binpacks** (Stockfish's training data, scores relabelled with Leela's BT4 net) are on Hugging Face,
`https://huggingface.co/datasets/<repo>/resolve/main/<file>`. Save each under the short name on the left:

| short name | Hugging Face repo / file |
|---|---|
| `test80-2023-11-nov` | `vondele/linrock_relabel_2` / `test80-2023-11-nov-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack` |
| `test60-2021-12-dec` | `vondele/linrock_relabel_1` / `test60-2021-12-dec-12tb7p.min-v2.relabel-BT4-tf13tune.binpack` |
| `test79-2022-05-may` | `vondele/linrock_relabel_1` / `test79-2022-05-may-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack` |
| `test80-2022-08-aug` | `vondele/linrock_relabel_1` / `test80-2022-08-aug-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack` |
| `test80-2023-08-aug` | `vondele/linrock_relabel_2` / `test80-2023-08-aug-2tb7p.v6.min.relabel-BT4-tf13tune.binpack` |
| `wrongIsRight-nodes5000` | `vondele/master-binpacks_relabel` / `wrongIsRight_nodes5000pv2.relabel-BT4-tf13tune.binpack` |
| `leela96-split0` | `vondele/from_kaggle_1_relabel` / `leela96-filt-v2.min.split_0.relabel-BT4-tf13tune.binpack` |
| `fishpack32` | `official-stockfish/master-binpacks` / `fishpack32.binpack` (Stockfish self-play games) |

(The exact source file of our `fishpack32` copy was not recorded; the name above is the one Stockfish's training
recipe uses.) Three of them are split 90/10 by chunk; the 10% parts are the held-out sets, "main"
(test80-2023-08-aug + wrongIsRight) and "sf-games" (fishpack32, the one that tracks playing strength best):

```bash
for n in test80-2023-08-aug wrongIsRight-nodes5000 fishpack32; do
  python3 split_binpack.py data/binpacks/$n.binpack data/binpacks/split/$n 10
done
```

**ChessBench.** The action-value data of DeepMind's ChessBench
([searchless_chess](https://github.com/google-deepmind/searchless_chess)): positions with every legal move and
Stockfish's win probability after it. We use the parquet re-export `Ramora0/chess-av-mates` on Hugging Face
(columns `fen`, `moves`, `p_win`, `mate`), shards `0000.parquet` ... in `data/chessbench/`. Shards 0804-0811 are
never streamed for training; the held-out file is the first 4000 positions of shard 0809:

```bash
python3 move_lines.py --fixed 4000 data/chessbench/0809.parquet > data/val-moves-0809.bin    # 5,528,000 bytes
```

## 3. Stage 1: violent layer stacks

```bash
python3 train_vstacks.py --out runs/v1
```

30,000 steps x 16,384 violent positions, Adam lr 1e-4 with 300 warmup steps and log-linear decay to 1e-5, 4 loader
threads. On the GTX 1060: ~0.17 s/step, about 1 h 45 min in total. Output: `runs/v1/last.pt` (checkpoint, saved
with every validation), `log.jsonl` (one line per step, held-out results every 500 steps), `meta.json`.

What to expect (held-out violent positions, 131,072 per set, SF's loss; lower is better):

| step | main: ours / SF19 | sf-games: ours / SF19 |
|---|---|---|
| 0 | 0.016754 / 0.016754 (equal by construction) | 0.015964 / 0.015964 |
| 1,000 | 0.010902 (−34.9%) | 0.009537 (−40.3%) |
| 30,000 | 0.009901 (**−40.9%**) | 0.008572 (**−46.3%**) |

For the first ~13 steps the loss is exactly SF19's (and close to it for a few dozen more): the learning rate is
still tiny in warmup and the fake quantization rounds the small weight changes away. That is expected.

## 4. Stage 2: move head

```bash
python3 train_movehead.py --out runs/m2 --stacks runs/v1/last.pt
```

Before training, the script fits `cb_scale` (ChessBench probability -> SF19 score scale; 500 for m2) and prints two
baselines on the held-out positions. Then 30,000 steps x 1,024 positions (all their moves; ~34 per position),
Adam lr 1e-3 decaying to 3e-5. Data comes from 6 `move_lines.py` worker processes (~270 positions/s each) into a
200,000-position shuffle buffer, 256 fresh positions per step; the first fill of the buffer takes a few minutes.
On the GTX 1060: ~0.17 s/step, about 1 h 30 min.

Results on the 4000 held-out positions (top1 = the head's best move is ChessBench's best; lost = ChessBench win
probability given up by the head's choice, averaged):

| | top1 | lost |
|---|---|---|
| random move | 5.1% | 0.211 |
| SF19 + v1 stacks evaluating every child (one full eval per move) | 33.2% | 0.085 |
| m2 at step 0 | 5.2% | 0.214 |
| m2 at step 1,000 | 26.6% | 0.082 |
| **m2 at step 30,000** | **32.9%** (quiet 22.9%, violent 43.8%) | **0.062** (quiet 0.063, violent 0.062) |

Final m2 losses: held-out rel 0.0326, abs 0.0162 (training batches at the end: rel ~0.03, abs ~0.015). The head
matches the "evaluate every child" baseline on top-1 and gives up less win probability, at ~1.2k multiply-adds per
move instead of a full network evaluation.

## 5. Export

```bash
python3 export_net.py --stacks runs/v1/last.pt --head runs/m2/last.pt --out ../net
```

Runs on the CPU in ~25 s. It asserts that nnue-pytorch's quantization of SF19's stacks reproduces the stacks stored
in the `.nnue` bit for bit, then writes the arrays described in `../docs/07-training.md` and `meta.json` (sources,
array layout of `move_head.bin`, `cb_scale`). Exporting the v1/m2 checkpoints reproduces the engine's
`../net/` byte for byte (`meta.json` differs only in the source paths it records).

## 6. Quick checks

```bash
python3 train_vstacks.py  --out runs/smoke-v1 --smoke 20                       # batch 2048, validates at 10 and 20
python3 train_movehead.py --out runs/smoke-m2 --smoke 20 --batch 256 --fresh 64 # buffer 4096, 2 workers
```

Both accept `--device cpu` (slow, but needs no GPU; nnue-pytorch falls back to a plain PyTorch feature
transformer). `--resume` continues a run from its `last.pt`.

## Checking the engine against the trainer

`dump_ref.py` writes the trainer's own forward pass (value, stack activations, every move's features and `d`) on the
first N held-out positions. The engine's C++ reference must reproduce it (`make test` runs this on the shipped
`tests/ref500.jsonl`):

```
python3 dump_ref.py 500 --stacks runs/v1/last.pt --head runs/m2/last.pt > ../tests/ref500.jsonl
cd .. && make build/test_ref && ./build/test_ref net < tests/ref500.jsonl
```
