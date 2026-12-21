"""The trainer's own forward pass on the first N held-out move-head positions, one JSON line each, for the engine's
test tests/test_ref.cpp (the C++ reference must reproduce it):
fen, violent, head, v (internal units, fake-quantized forward), c (the 128 stack activations, x128), and every
move's (frm, to, promo, piece, cap, cvio, d).

  python3 dump_ref.py 500 > ../tests/ref500.jsonl
  python3 dump_ref.py 500 --stacks runs/v1/last.pt --head runs/m2/last.pt --val data/val-moves-0809.bin > ...
"""
import argparse
import json
import os

import numpy as np
import torch

from move_lines import REC
from train_movehead import Context, MoveHead, flatten
from train_vstacks import DATA, HERE, SF_NET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int, help="positions")
    ap.add_argument("--sf-net", default=SF_NET)
    ap.add_argument("--stacks", default=os.path.join(HERE, "runs", "v1", "last.pt"))
    ap.add_argument("--head", default=os.path.join(HERE, "runs", "m2", "last.pt"))
    ap.add_argument("--val", default=os.path.join(DATA, "val-moves-0809.bin"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    recs = np.fromfile(a.val, dtype=REC)[:a.n]
    ctx = Context(a.sf_net, a.stacks, dev)
    st = torch.load(a.head, map_location=dev, weights_only=False)
    head = MoveHead(128).to(dev)
    head.load_state_dict(st["head"])
    with torch.no_grad():
        v, c, h, l0 = ctx([f.decode() for f in recs["fen"]], recs["vio"].astype(bool))
        pos, mv, p, cnt = flatten(recs, dev)
        d = head(c, h, pos, mv, l0)
    d = d.cpu().numpy()
    first = np.concatenate([[0], np.cumsum(recs["n"].astype(np.int64))])
    for i, r in enumerate(recs):
        moves = r["moves"][:r["n"]]
        out = {"fen": r["fen"].decode(), "violent": int(r["vio"]), "head": int(h[i]), "v": float(v[i]),
               "c": [int(round(x * 128)) for x in c[i].tolist()],
               "moves": [[int(x["frm"]), int(x["to"]), int(x["promo"]), int(x["piece"]), int(x["cap"]),
                          int(x["cvio"]), float(d[first[i] + k])] for k, x in enumerate(moves)]}
        print(json.dumps(out))


if __name__ == "__main__":
    main()
