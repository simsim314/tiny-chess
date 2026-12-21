"""Stage 1: violent layer stacks on top of Stockfish 19's frozen NNUE.

What this trains
----------------
Stockfish 19's net (nn-1a298aa575a0.nnue) is a big sparse feature transformer (the "accumulator", 1024 wide, plus a
PSQT shortcut) followed by 8 small dense "layer stacks" (1024 -> 32 -> 32 -> 1, picked by piece count). We keep all of
that frozen and add 8 MORE layer stacks that are used only in "violent" positions. They start as exact copies of
SF19's stacks (so at step 0 the model is exactly SF19) and are fine-tuned on violent positions only. Quiet positions
keep SF19's own stacks untouched.

Why
---
Alpha-beta Stockfish never evaluates a violent position statically: quiescence search resolves captures first, so
SF19's training data filters them out (no capture as best move, not in check). Our engine is a PUCT search that
evaluates every leaf, including positions in the middle of an exchange. Those are exactly the positions SF19's
stacks never learned. Training a second set of stacks for them is cheap (280k parameters), keeps SF19's eval
bit-exact on quiet positions, and shares the expensive accumulator.

Violent rule (PlentyChess's, evaluated in the patched data loader, violent_mode=1): side to move in check, or a
"good" capture available (victim >= attacker by 1/3/3/5/9, or the target undefended), or a promotion available.
The engine picks the stack set with the same rule. Violent positions are taken unfiltered (SF's capture/check filter
is off for them); the rest of SF's skip recipe (wld, early-ply, piece-count) stays.

Quantization-aware: SF19's stack modules fake-quantize weights and activations exactly as in its own training, and
weights are clipped to the int8 ranges after every step, so export_net.py can quantize them like nnue-pytorch's
serializer does. Loss: SF's training loss (a power of the expected-score error, asymmetric) against the stored score.

  python3 train_vstacks.py --out runs/v1               # the published run: 30k steps, batch 16384, ~1h45 on a 1060
  python3 train_vstacks.py --out runs/smoke --smoke 20  # a few steps with a small batch
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "nnue"))   # vendored nnue-pytorch (model/, data_loader/)
import data_loader  # noqa: E402
from data_loader import stream as dl_stream  # noqa: E402
import model as M  # noqa: E402
from model.nnue import remap_tablebase_score  # noqa: E402

# Default locations (all overridable on the command line; TRAINING_DATA moves the whole data folder).
DATA = os.environ.get("TRAINING_DATA", os.path.join(HERE, "data"))
SF_NET = os.environ.get("SF_NET", os.path.join(DATA, "nn-1a298aa575a0.nnue"))
BINPACKS = os.path.join(DATA, "binpacks")

IN_OFFSET, IN_SCALING = 285.2706341467852, 295.6539508488627    # network output -> expected score
OUT_OFFSET, OUT_SCALING = 366.0, 228.0                         # data search score -> expected score
POW_EXP, QP_ASYMMETRY = 2.4340402395048404, 0.22866886710086187

# Binpack names relative to --data (the run v1 lists). split/ holds 90/10 chunk splits made by split_binpack.py.
TRAIN = [f"{n}.binpack" for n in ("test80-2023-11-nov", "test60-2021-12-dec", "test79-2022-05-may",
                                  "test80-2022-08-aug", "split/test80-2023-08-aug-train",
                                  "split/wrongIsRight-nodes5000-train", "leela96-split0",
                                  "split/fishpack32-train")]
VAL = ["split/test80-2023-08-aug-val.binpack", "split/wrongIsRight-nodes5000-val.binpack"]   # held-out "main"
VAL_FISH = ["split/fishpack32-val.binpack"]   # held-out Stockfish games: the indicator that matters most


def expected_score(v, offset=IN_OFFSET, scaling=IN_SCALING):
    """SF's win-draw-loss model: score units -> expected score in [0, 1]."""
    return 0.5 * (1.0 + torch.sigmoid((v - offset) / scaling) - torch.sigmoid((-v - offset) / scaling))


def sf_loss_each(p, target):
    """SF19's training loss per position: |error|^2.43, 23% heavier when the net is too optimistic."""
    return (target - p).abs().pow(POW_EXP) * ((p > target) * QP_ASYMMETRY + 1)


def target_of(score):
    score = remap_tablebase_score(score.view(-1), base=4000.0, scale=4000.0, decay=0.85)
    return expected_score(score, OUT_OFFSET, OUT_SCALING)


def skip_config(violent_mode):
    """SF's recipe skip settings; violent_mode=1 keeps only violent positions and turns the capture/check filter off."""
    return data_loader.DataloaderSkipConfig(
        filtered=violent_mode == 0, violent_mode=violent_mode,
        random_fen_skipping=3, early_fen_skipping=18, soft_early_fen_skipping=32,
        pc_y0=-0.20, pc_y1=0.45, pc_y2=1.0, pc_y3=0.95, pc_y4=0.75,
        ply_x1=0.0, ply_y1=0.025, ply_x2=22.0, ply_y2=0.05, ply_x3=25.5, ply_y3=0.20, ply_x4=29.5, ply_y4=0.80)


class Batches:
    """Sparse feature batches from binpacks through nnue-pytorch's C++ loader (files sampled in proportion to size)."""
    def __init__(self, feature_set, files, batch, threads, violent_mode, cyclic=True):
        self.stream = dl_stream.create_sparse_batch_stream(feature_set, threads, files, batch, cyclic,
                                                           skip_config(violent_mode))

    def next(self, device):
        b = dl_stream.fetch_next_sparse_batch(self.stream)
        out = tuple(t.clone() for t in b.contents.get_tensors(device))
        dl_stream.destroy_sparse_batch(b)
        return out


def load_sf19(path, dev):
    config = M.NNUELightningConfig()
    with open(path, "rb") as f:
        return M.NNUEReader(f, config.features, config.model_config).model.to(dev)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "v1"))
    ap.add_argument("--sf-net", default=SF_NET, help="Stockfish 19 net nn-1a298aa575a0.nnue")
    ap.add_argument("--data", default=BINPACKS, help="folder the binpack names below are relative to")
    ap.add_argument("--train", nargs="+", default=TRAIN, help="training binpacks")
    ap.add_argument("--val", nargs="+", default=VAL, help="held-out binpacks ('main')")
    ap.add_argument("--val-fish", nargs="+", default=VAL_FISH, help="held-out binpacks ('sf-games')")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--final-ratio", type=float, default=0.1, help="log-linear decay to lr * ratio at the end")
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-batches", type=int, default=8, help="held-out batches per set (x batch positions)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="run this many steps with a small batch")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    torch.manual_seed(0)
    if a.smoke:
        a.batch, a.val_batches, a.val_every = 2048, 1, max(1, a.smoke // 2)
    train_files, val_files, fish_files = ([os.path.join(a.data, f) for f in fs] for fs in (a.train, a.val, a.val_fish))

    sf = load_sf19(a.sf_net, dev).eval()            # frozen: feature table, PSQT, SF19's quiet stacks
    for p in sf.parameters():
        p.requires_grad_(False)
    vio = load_sf19(a.sf_net, dev)                  # its layer_stacks are the violent stacks (weights clipped via vio)
    for n, p in vio.named_parameters():
        p.requires_grad_(n.startswith("layer_stacks.") and "factorized" not in n)   # per-bucket only
    vio.input = None                                # only the stacks are used from this copy
    nnue2score = sf.quantization.nnue2score
    feature_set = sf.input_feature_name.encode()

    params = [p for p in vio.layer_stacks.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    # linear warmup, then log-linear decay from lr to lr * final_ratio
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / a.warmup) * a.final_ratio ** min(
        1.0, max(0, t - a.warmup) / max(1, a.steps - a.warmup)))

    def values(us, them, wi, bi, pc):
        """(our value, SF19's value, stack bucket) in score units. The accumulator l0 and PSQT come from frozen SF19;
        only the violent stacks see gradients."""
        with torch.no_grad():
            psqt_i, ls_i = sf.calculate_buckets(pc)
            l0, wpsqt, bpsqt = sf.forward_ft(us, them, wi, bi, psqt_i, True, True)
            psqt = (wpsqt - bpsqt) * (us - 0.5)
            v0 = (sf.layer_stacks(l0, ls_i, True, True) + psqt).view(-1) * nnue2score
        v = (vio.layer_stacks(l0, ls_i, True, True) + psqt).view(-1) * nnue2score
        return v, v0, ls_i.view(-1)

    def load_val(files):
        s = Batches(feature_set, files, a.batch, 2, 1, cyclic=False)
        return [s.next("cpu") for _ in range(a.val_batches)]
    val = {"main": load_val(val_files), "sf-games": load_val(fish_files)}

    def validate():
        """Held-out violent positions: our loss vs SF19's on the same positions, total and per stack bucket."""
        res = {}
        with torch.no_grad():
            for name, bs in val.items():
                tot = torch.zeros(4, 8, dtype=torch.float64, device=dev)     # loss ours, loss SF19, count, |dv|
                for b in bs:
                    us, them, wi, bi, outcome, score, pc = (t.to(dev) for t in b)
                    v, v0, ls = values(us, them, wi, bi, pc)
                    t = target_of(score)
                    rows = torch.stack([sf_loss_each(expected_score(v), t), sf_loss_each(expected_score(v0), t),
                                        torch.ones_like(v), (v - v0).abs()]).double()
                    tot.index_add_(1, ls.long(), rows)
                n = tot[2].sum()
                res[name] = {"loss": float(tot[0].sum() / n), "sf19_loss": float(tot[1].sum() / n),
                             "mean_abs_change": float(tot[3].sum() / n), "n": int(n),
                             "by_bucket": [[float(tot[0, k] / max(1, tot[2, k])), float(tot[1, k] / max(1, tot[2, k])),
                                            int(tot[2, k])] for k in range(8)]}
                res[name]["vs_sf19_pct"] = 100 * (res[name]["loss"] / res[name]["sf19_loss"] - 1)
        return res

    step0, ckpt = 0, os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        vio.layer_stacks.load_state_dict(st["stacks"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step0 = st["step"]
        lp = os.path.join(a.out, "log.jsonl")
        kept = [l for l in open(lp) if json.loads(l)["step"] <= step0]
        open(lp, "w").writelines(kept)
        print(f"resumed at step {step0}", flush=True)
    meta = dict(model="SF19 (nn-1a298aa575a0) + 8 violent layer stacks; feature table, PSQT and quiet stacks frozen",
                violent_rule="in check | good capture available | promotion available (PlentyChess rule)",
                steps=a.steps, batch=a.batch, lr=a.lr, final_ratio=a.final_ratio, warmup=a.warmup, train=train_files,
                val=val_files, val_fish=fish_files, val_positions=a.val_batches * a.batch,
                stack_params=sum(p.numel() for p in params), quant="SF19 fake-quant of stack weights and activations")
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    train = Batches(feature_set, train_files, a.batch, a.threads, 1)
    if step0 == 0:
        print("step 0: the violent stacks are SF19's copies, so the held-out loss must equal SF19's exactly", flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    if step0 == 0:
        e = {"step": 0, "val": validate()}
        log.write(json.dumps(e) + "\n"); log.flush(); print(json.dumps(e), flush=True)
    last = step0 + a.smoke if a.smoke else a.steps
    for step in range(step0 + 1, last + 1):
        t0 = time.time()
        us, them, wi, bi, outcome, score, pc = train.next(dev)
        v, v0, ls = values(us, them, wi, bi, pc)
        t = target_of(score)
        each = sf_loss_each(expected_score(v), t)
        loss = each.mean()
        if not torch.isfinite(loss):
            log.write(json.dumps({"step": step, "skipped": "non-finite loss"}) + "\n"); continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        vio.clip_weights(include_input=False)     # keep weights inside the int8 ranges the export uses
        with torch.no_grad():
            l0 = float(sf_loss_each(expected_score(v0), t).mean())
        e = {"step": step, "loss": float(loss.detach()), "sf19_loss": l0, "lr": sched.get_last_lr()[0],
             "sec": round(time.time() - t0, 3)}
        if step % a.val_every == 0 or step == last:
            e["val"] = validate()
            torch.save({"stacks": vio.layer_stacks.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, ckpt)
            print(json.dumps(e), flush=True)
        log.write(json.dumps(e) + "\n"); log.flush()


if __name__ == "__main__":
    main()
