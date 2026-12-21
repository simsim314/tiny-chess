"""Stage 2: a move head (policy) on top of frozen SF19 + the stage-1 violent stacks.

What this trains
----------------
A PUCT search needs a prior over the legal moves of every node it expands. Evaluating every child with the value
net would cost one accumulator update + stack per move; instead this head scores all moves of a position from
features that are nearly free in the engine:
  * the parent's own evaluation (v_parent, already computed when the parent was a leaf),
  * a 192-wide parent descriptor, computed once per expansion: the 128 activations of the layer stack the parent
    used (outputs of its first two layers, = SF19's l3 input) + a 1024 -> 64 projection of SF19's accumulator l0,
  * per move, the sum of five 192-wide embeddings: piece+from, piece+to, captured+to, promotion, and whether the
    child position is violent (same rule as stage 1). Squares are side-to-move relative.

    descriptor (192) ──┐
                       + ── clamp(0,1) ── per head h: 192 -> 6, clamp(0,1) ── 6 -> 1 ── x600 = d (score units)
    move embedding ────┘                    h = stack bucket (0..7) + 8 * parent violent

The move's score for the mover is E(v_parent + d) with E the SF expected-score curve, i.e. the head predicts the
CHANGE of evaluation the move causes. That costs ~1.2k multiply-adds per move plus 65.5k per expansion.

Loss (as the PlentyChess side net): relative over all moves, |(s_best - s_m) - (t_best - t_m)|^p, where best is
ChessBench's best move and t = E(cb_scale * logit(p_ChessBench)), plus abs_weight * |s_m - t_m|^p. The relative
term teaches the ranking (what PUCT needs); the small absolute term anchors the level. cb_scale is fitted once on
the held-out set so that ChessBench's win probabilities and SF19's score scale agree. The projection and the
192 -> 6 weights are fake-quantized to int8/64 (what export_net.py writes). Data: ChessBench positions streamed by
move_lines.py workers.

  python3 train_movehead.py --out runs/m2 --stacks runs/v1/last.pt     # the published run, ~1h30 on a 1060
  python3 train_movehead.py --out runs/smoke-m --smoke 20               # a few steps with a small buffer
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import torch

from train_vstacks import (DATA, HERE, POW_EXP, SF_NET, expected_score, load_sf19, sf_loss_each)
import data_loader  # noqa: E402  (path set up by train_vstacks)
from move_lines import REC

OB = 8          # head index = stack bucket + OB * violent


class Stream:
    """`workers` move_lines.py --stream processes feed a shuffle buffer; each batch takes random slots and refills
    `fresh` of them with new positions (the rest are reused later)."""
    def __init__(self, folder, workers, buffer, seed):
        self.q = queue.Queue(maxsize=64)
        for k in range(workers):
            pr = subprocess.Popen(["nice", "-n", "10", sys.executable, os.path.join(HERE, "move_lines.py"), "--stream",
                                   str(seed * 1000 + k), folder], stdout=subprocess.PIPE, bufsize=0)
            threading.Thread(target=self._read, args=(pr.stdout,), daemon=True).start()
        self.rng = np.random.default_rng(seed)
        self.left = None                                   # leftover records (never put back: the queue may be full)
        self.buf = self._take(buffer)

    def _read(self, f, n=256):
        size = n * REC.itemsize
        while True:
            data = b""
            while len(data) < size:
                more = f.read(size - len(data))
                if not more:
                    return
                data += more
            self.q.put(np.frombuffer(data, dtype=REC))

    def _take(self, n):
        parts, got = ([self.left], len(self.left)) if self.left is not None else ([], 0)
        self.left = None
        while got < n:
            part = self.q.get(timeout=600)
            parts.append(part)
            got += len(part)
        out = np.concatenate(parts)
        if got > n:
            self.left = out[n:].copy()
        return out[:n].copy()

    def next(self, n, fresh):
        slots = self.rng.choice(len(self.buf), size=n, replace=False)
        batch = self.buf[slots].copy()
        if fresh:
            self.buf[slots[:fresh]] = self._take(fresh)
        return batch


class Context:
    """Frozen SF19 + violent stacks: FENs -> (v in score units, l3 input of the stack used, head index, l0 = SF19's
    1024 transformed accumulator, the l1 input)."""
    def __init__(self, sf_net, stacks_ckpt, dev):
        self.dev = dev
        self.sf = load_sf19(sf_net, dev).eval()
        self.vio = load_sf19(sf_net, dev).eval()
        self.vio.input = None
        if stacks_ckpt:
            self.vio.layer_stacks.load_state_dict(torch.load(stacks_ckpt, map_location=dev, weights_only=False)["stacks"])
        for m in (self.sf, self.vio):
            for p in m.parameters():
                p.requires_grad_(False)
        self.fs = self.sf.input_feature_name
        self.n2s = self.sf.quantization.nnue2score

    @staticmethod
    def stack(ls, x, idx):
        """LayerStacks.forward (fake-quantized as in training) that also returns the l3 input."""
        q = ls.quantization
        l1c = ls.l1(x, idx, True)
        skip = l1c[:, -2].view(-1, 1) - l1c[:, -1].view(-1, 1)
        l1s = q.fake_quantize_ls_act(torch.pow(l1c, 2.0)) * q.sqr_crelu_correction_factor
        l1x = q.clip_ls_act(torch.cat([l1s, q.fake_quantize_ls_act(l1c)], dim=1))
        l2c = ls.l2(l1x, idx, True)
        l2s = q.fake_quantize_ls_act(torch.pow(l2c, 2.0)) * q.sqr_crelu_correction_factor
        l2x = q.clip_ls_act(torch.cat([l2s, q.fake_quantize_ls_act(l2c)], dim=1))
        c = torch.cat([l1x, l2x], dim=1)
        out = q.fake_quantize_output(ls.output(c, idx, True) + q.fake_quantize_skip_act(skip))
        return out, c

    @torch.no_grad()
    def __call__(self, fens, violent):
        n = len(fens)
        zeros = [0] * n
        b = data_loader.get_sparse_batch_from_fens(self.fs, fens, zeros, zeros, zeros)
        us, them, wi, bi, outcome, score, pc = (t.clone() for t in b.contents.get_tensors(self.dev))
        data_loader.destroy_sparse_batch(b)
        psqt_i, ls_i = self.sf.calculate_buckets(pc)
        l0, wp, bp = self.sf.forward_ft(us, them, wi, bi, psqt_i, True, True)
        psqt = (wp - bp) * (us - 0.5)
        o0, c0 = self.stack(self.sf.layer_stacks, l0, ls_i)
        o1, c1 = self.stack(self.vio.layer_stacks, l0, ls_i)
        vm = torch.as_tensor(violent, device=self.dev).bool().view(-1, 1)
        v = (torch.where(vm, o1, o0) + psqt).view(-1) * self.n2s
        c = torch.where(vm, c1, c0)
        head = ls_i.view(-1).long() + OB * vm.view(-1).long()
        return v, c, head, l0


def fq(w):
    """Fake int8 quantization with scale 64 (straight-through gradient)."""
    q = (w * 64).round().clamp(-128, 127) / 64
    return w + (q - w).detach()


class MoveHead(torch.nn.Module):
    """The parent descriptor is the stack activations c (128) plus a 1024 -> 64 projection of SF19's own accumulator
    l0 (once per expansion, shared by all heads) = 192. Each move adds its 192-wide embedding (piece+from, piece+to,
    captured+to, promotion, child-violent) to that descriptor: z1 = clamp(desc + emb, 0, 1), then per head
    192 -> 6 clamp -> 1. Projection and 192 -> 6 int8/64 fake-quantized."""
    def __init__(self, cdim, adim=64, k2=6, heads=16, l0dim=1024):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        d = cdim + adim
        self.d, self.adim, self.k2, self.l0dim = d, adim, k2, l0dim
        self.wa = torch.nn.Parameter(torch.randn(l0dim, adim, generator=g) / l0dim ** 0.5)
        self.ba = torch.nn.Parameter(torch.full((adim,), 0.25))
        self.e_from = torch.nn.Parameter(torch.randn(6 * 64, d, generator=g) * 0.02)
        self.e_to = torch.nn.Parameter(torch.randn(6 * 64, d, generator=g) * 0.02)
        self.e_cap = torch.nn.Parameter(torch.randn(6 * 64, d, generator=g) * 0.02)     # cap 0 = none (row unused)
        self.e_promo = torch.nn.Parameter(torch.randn(5, d, generator=g) * 0.02)
        self.e_cvio = torch.nn.Parameter(torch.randn(2, d, generator=g) * 0.02)
        self.w1 = torch.nn.Parameter(torch.randn(heads, d, k2, generator=g) / d ** 0.5)
        self.b1 = torch.nn.Parameter(torch.full((heads, k2), 0.25))
        self.w2 = torch.nn.Parameter(torch.zeros(heads, k2))
        self.b2 = torch.nn.Parameter(torch.zeros(heads))

    def macs(self):
        return {"per_expansion": self.l0dim * self.adim, "per_move": self.d * self.k2 + self.k2,
                "per_move_adds": 5 * self.d}

    def forward(self, c, head, pos, mv, l0):
        """c (B, 128), head (B,), pos (M,) position of each move, mv: dict of (M,) long tensors, l0 (B, 1024)
        -> d (M,) in score units"""
        a = (l0 @ fq(self.wa) + self.ba).clamp(0, 1)                                      # once per position
        desc = torch.cat([c, a], dim=1)
        piece, frm, to, cap, promo, cvio = mv["piece"], mv["frm"], mv["to"], mv["cap"], mv["promo"], mv["cvio"]
        emb = (self.e_from[piece * 64 + frm] + self.e_to[piece * 64 + to] + self.e_cap[cap * 64 + to] * (cap > 0)[:, None]
               + self.e_promo[promo] + self.e_cvio[cvio])
        z1 = (desc[pos] + emb).clamp(0, 1)
        h = head[pos]
        z2 = (torch.einsum("md,mdj->mj", z1, fq(self.w1)[h]) + self.b1[h]).clamp(0, 1)
        return ((z2 * self.w2[h]).sum(1) + self.b2[h]) * 600.0


def flatten(recs, dev):
    """Records -> flat move list: pos (index of each move's position), move feature tensors, p, moves per position."""
    n = recs["n"].astype(np.int64)
    pos = np.repeat(np.arange(len(recs)), n)
    keep = np.arange(recs["moves"].shape[1])[None, :] < n[:, None]
    mv = recs["moves"][keep]
    t = {k: torch.from_numpy(mv[k].astype(np.int64)).to(dev) for k in ("piece", "frm", "to", "cap", "promo", "cvio")}
    p = torch.from_numpy(mv["p"].astype(np.float32)).to(dev)
    return torch.from_numpy(pos).to(dev), t, p, torch.from_numpy(n).to(dev)


def targets(p, cb_scale):
    """ChessBench win probability -> pseudo score cb_scale * logit(p) -> SF expected score."""
    p = p.clamp(1e-4, 1 - 1e-4)
    return expected_score(cb_scale * torch.log(p / (1 - p)))


def seg_argmax(x, pos, b):
    """index (into the flat move list) of the max of x within each position"""
    best = torch.full((b,), -1e30, device=x.device).scatter_reduce(0, pos, x, "amax")
    hit = x >= best[pos]
    idx = torch.full((b,), len(x), device=x.device, dtype=torch.long)
    return idx.scatter_reduce(0, pos, torch.where(hit, torch.arange(len(x), device=x.device), len(x)), "amin")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "m2"))
    ap.add_argument("--sf-net", default=SF_NET, help="Stockfish 19 net nn-1a298aa575a0.nnue")
    ap.add_argument("--stacks", default=os.path.join(HERE, "runs", "v1", "last.pt"),
                    help="violent stacks checkpoint (stage 1)")
    ap.add_argument("--data", default=os.path.join(DATA, "chessbench"), help="folder of ChessBench parquet shards")
    ap.add_argument("--val", default=os.path.join(DATA, "val-moves-0809.bin"), help="held-out records (move_lines.py)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=1024, help="positions per step (all their moves)")
    ap.add_argument("--fresh", type=int, default=256, help="new positions entering the buffer per step")
    ap.add_argument("--buffer", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--adim", type=int, default=64, help="width of the accumulator projection")
    ap.add_argument("--k2", type=int, default=6, help="hidden width of each head")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--final-ratio", type=float, default=0.03)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--abs-weight", type=float, default=0.1)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="run this many steps with a small buffer")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    torch.manual_seed(0)
    if a.smoke:
        a.buffer, a.workers, a.val_every = 4096, 2, max(1, a.smoke // 2)

    ctx = Context(a.sf_net, a.stacks, dev)
    val = np.fromfile(a.val, dtype=REC)

    def context_of(recs):
        return ctx([f.decode() for f in recs["fen"]], recs["vio"].astype(bool))

    # held-out: parent contexts, ChessBench scale fit, and baselines (random move, SF19 eval of every child)
    vparts = [context_of(val[i:i + 1024]) for i in range(0, len(val), 1024)]
    vv, vc, vh, vl0 = (torch.cat([x[j] for x in vparts]) for j in range(4))
    vpos, vmv, vp, vn = flatten(val, dev)
    best_p = torch.zeros(len(val), device=dev).scatter_reduce(0, vpos, vp, "amax")
    scales = torch.arange(300.0, 1201.0, 10.0)
    fit = [float(sf_loss_each(expected_score(vv), targets(best_p, s)).mean()) for s in scales]
    cb_scale = float(scales[int(np.argmin(fit))])
    print(f"ChessBench p -> SF19 value scale: {cb_scale:g} (loss {min(fit):.5f})", flush=True)

    # baseline: evaluate every child with the value net and pick the best (what the head should approach, cheaply)
    import chess
    child_fens, child_vio = [], []
    for r in val:
        b = chess.Board(r["fen"].decode())
        moves = {}
        for m in b.legal_moves:
            b.push(m)
            moves[(m.from_square, m.to_square, m.promotion)] = b.fen()
            b.pop()
        flip = 56 if b.turn == chess.BLACK else 0
        for x in r["moves"][:r["n"]]:
            promo = int(x["promo"]) + 1 if x["promo"] else None
            child_fens.append(moves[(int(x["frm"]) ^ flip, int(x["to"]) ^ flip, promo)])
            child_vio.append(bool(x["cvio"]))
    cv = torch.cat([ctx(child_fens[i:i + 4096], np.array(child_vio[i:i + 4096]))[0] for i in range(0, len(child_fens), 4096)])
    child_score = 1 - expected_score(cv)
    pick = seg_argmax(child_score, vpos, len(val))
    base_child = {"top1": float((vp[pick] >= best_p - 1e-9).float().mean()), "lost": float((best_p - vp[pick]).mean())}
    cnt = torch.zeros(len(val), device=dev).scatter_add(0, vpos, torch.ones_like(vp))
    rand_lost = float(((best_p[vpos] - vp) / cnt[vpos]).sum() / len(val))
    rand_top1 = float(((vp >= best_p[vpos] - 1e-9).float() / cnt[vpos]).sum() / len(val))
    print(f"baselines: SF19 eval of every child {base_child}, random top1 {rand_top1:.4f} lost {rand_lost:.4f}", flush=True)
    del cv, child_fens

    head = MoveHead(vc.shape[1], a.adim, a.k2).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / a.warmup) * a.final_ratio ** min(
        1.0, max(0, t - a.warmup) / max(1, a.steps - a.warmup)))

    def losses(v, c, h, l0, pos, mv, p, b):
        d = head(c, h, pos, mv, l0)
        s = expected_score(v[pos] + d)
        t = targets(p, cb_scale)
        bi = seg_argmax(p, pos, b)                       # ChessBench best move of each position
        rel = ((s[bi][pos] - s) - (t[bi][pos] - t)).abs().pow(POW_EXP)
        ab = (s - t).abs().pow(POW_EXP)
        return rel.mean(), ab.mean(), s, d

    def validate():
        """top1: the head's best move is ChessBench's best; lost: ChessBench win probability given up by its pick."""
        with torch.no_grad():
            rel, ab, s, d = losses(vv, vc, vh, vl0, vpos, vmv, vp, len(val))
            pk = seg_argmax(d, vpos, len(val))
            top1 = (vp[pk] >= best_p - 1e-9).float()
            lost = best_p - vp[pk]
            vio = torch.from_numpy(val["vio"].astype(bool)).to(dev)
            return {"rel": float(rel), "abs": float(ab), "top1": float(top1.mean()), "lost": float(lost.mean()),
                    "top1_quiet": float(top1[~vio].mean()), "top1_violent": float(top1[vio].mean()),
                    "lost_quiet": float(lost[~vio].mean()), "lost_violent": float(lost[vio].mean())}

    step0, ckpt = 0, os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        head.load_state_dict(st["head"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step0 = st["step"]
        lp = os.path.join(a.out, "log.jsonl")
        open(lp, "w").writelines([l for l in open(lp) if json.loads(l)["step"] <= step0])
    meta = dict(model="SF19 + violent stacks (frozen) + move head", arch="acc", stacks=a.stacks,
                adim=a.adim, k2=a.k2, macs=head.macs(),
                cdim=int(vc.shape[1]), steps=a.steps, batch=a.batch, fresh=a.fresh, buffer=a.buffer, lr=a.lr,
                final_ratio=a.final_ratio, abs_weight=a.abs_weight, cb_scale=cb_scale, val=a.val,
                val_positions=len(val), val_moves=int(vn.sum()), baseline_child_eval=base_child,
                baseline_random={"top1": rand_top1, "lost": rand_lost})
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(meta, flush=True)
    stream = Stream(a.data, a.workers, a.buffer, 1 + step0)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    if step0 == 0:
        e = {"step": 0, "val": validate()}
        log.write(json.dumps(e) + "\n"); log.flush(); print(json.dumps(e), flush=True)
    last = step0 + a.smoke if a.smoke else a.steps
    for step in range(step0 + 1, last + 1):
        t0 = time.time()
        recs = stream.next(a.batch, a.fresh)
        v, c, h, l0 = context_of(recs)
        pos, mv, p, n = flatten(recs, dev)
        rel, ab, _, _ = losses(v, c, h, l0, pos, mv, p, len(recs))
        loss = rel + a.abs_weight * ab
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        e = {"step": step, "rel": float(rel.detach()), "abs": float(ab.detach()), "lr": sched.get_last_lr()[0],
             "sec": round(time.time() - t0, 3)}
        if step % a.val_every == 0 or step == last:
            e["val"] = validate()
            torch.save({"head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "cb_scale": cb_scale}, ckpt)
            print(json.dumps(e), flush=True)
        log.write(json.dumps(e) + "\n"); log.flush()


if __name__ == "__main__":
    main()
