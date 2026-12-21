"""Export: SF19 + violent stacks (stage 1) + move head (stage 2) as raw little-endian arrays for the CUDA engine.

The engine does integer NNUE inference exactly like Stockfish, so the export must reproduce Stockfish's quantized
numbers, not re-derive them:
  * SF19's own quantized weights (feature transformer, PSQT, the 8 quiet stacks) are read straight from the .nnue
    file. As a self-check, the .nnue stacks are compared with nnue-pytorch's quantization of the loaded float model;
    they must be identical, which proves quantize_stacks() below is the serializer's exact recipe.
  * The violent stacks are quantized with that same recipe (they were trained with its fake quantization).
  * The move head is small and partly float: wa and w1 are int8 with scale 64 (as fake-quantized in training), the
    embeddings and biases stay float32.

Output folder (default: <repo>/net):
  ft_bias.i16      [1024]
  ft_i8.i8         [64368][1024]   threats (59808 rows) then pawn pairs (4560), the trainer's feature order
  ft_psq.i16       [22528][1024]   HalfKAv2_hm in export rows (b*704 + min(piece,10)*64 + sq)
  psqt.i32         [86896][8]      same row order: threats, pawn pairs, HalfKAv2_hm
  stacks_quiet.bin, stacks_violent.bin: per bucket fc0 bias i32[32] w i8[32][1024], fc1 bias i32[32] w i8[32][64],
                                        fc2 bias i32[1] w i8[1][128]
  move_head.bin    float32 / int8 arrays, back to back, see meta.json "move_head" (name, shape, dtype, byte offset)
  meta.json        sources, row layout, move-head layout, cb_scale and the value -> expected-score constants

  python3 export_net.py --stacks runs/v1/last.pt --head runs/m2/last.pt --out ../net
"""
import argparse
import json
import os
import struct

import numpy as np
import torch

import train_vstacks as T
from model.utils.serialize import decode_leb_128_array

REPO = os.path.dirname(T.HERE)


class Raw:
    """Sequential reader for the .nnue file (arrays may be LEB128-compressed)."""
    def __init__(self, path):
        self.b = open(path, "rb").read()
        self.o = 0

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def arr(self, dtype, n):
        magic = b"COMPRESSED_LEB128"
        if self.b[self.o:self.o + len(magic)] == magic:
            self.o += len(magic)
            ln = self.u32()
            out = decode_leb_128_array(self.b[self.o:self.o + ln], n).astype(dtype)
            self.o += ln
            return out
        dt = np.dtype(dtype)
        out = np.frombuffer(self.b, dt, n, self.o).copy()
        self.o += n * dt.itemsize
        return out


def read_nnue(path, features):
    """SF19 .nnue -> feature transformer (bias, per-feature-set weights and PSQT) and the 8 quantized stacks."""
    r = Raw(path)
    r.u32(); r.u32()                    # version, network hash
    n = r.u32()
    r.o += n                            # description
    r.u32()                             # feature transformer hash
    ft = {"bias": r.arr(np.int16, 1024), "w": [], "psqt": []}
    for name, n, dt in features:
        ft["w"].append(r.arr(np.int8 if dt == torch.int8 else np.int16, n * 1024).reshape(n, 1024))
        ft["psqt"].append(r.arr(np.int32, n * 8).reshape(n, 8))
    stacks = []
    for b in range(8):
        r.u32()                         # stack hash
        s = {}
        for key, (o, i) in (("fc0", (32, 1024)), ("fc1", (32, 64)), ("fc2", (1, 128))):
            s[key + "_b"] = r.arr(np.int32, o)
            s[key + "_w"] = r.arr(np.int8, o * i).reshape(o, i)
        stacks.append(s)
    assert r.o == len(r.b), (r.o, len(r.b))
    return ft, stacks


def quantize_stacks(model):
    """nnue-pytorch's serializer quantization of the 8 layer stacks (factorized weights coalesced first)."""
    q = model.quantization
    ls = model.layer_stacks
    out = []
    for l1, l2, o in ls.get_coalesced_layer_stacks():
        s = {}
        for key, layer, lk, pad in (("fc0", l1, ls.l1.layer_key, 1024), ("fc1", l2, ls.l2.layer_key, 64),
                                    ("fc2", o, ls.output.layer_key, 128)):
            b, w = q.quantize_fc_layer(layer.bias.data.cpu(), layer.weight.data.cpu(), lk)
            s[key + "_b"] = b.numpy().astype(np.int32)
            s[key + "_w"] = w.numpy().astype(np.int8)
        out.append(s)
    return out


def write_stacks(path, stacks):
    with open(path, "wb") as f:
        for s in stacks:
            for key in ("fc0", "fc1", "fc2"):
                f.write(s[key + "_b"].astype("<i4").tobytes())
                f.write(s[key + "_w"].astype(np.int8).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sf-net", default=T.SF_NET, help="Stockfish 19 net nn-1a298aa575a0.nnue")
    ap.add_argument("--stacks", default=os.path.join(T.HERE, "runs", "v1", "last.pt"), help="stage-1 checkpoint")
    ap.add_argument("--head", default=os.path.join(T.HERE, "runs", "m2", "last.pt"), help="stage-2 checkpoint")
    ap.add_argument("--out", default=os.path.join(REPO, "net"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sf = T.load_sf19(a.sf_net, "cpu")
    feats = [(f.FEATURE_NAME, f.NUM_REAL_FEATURES, f.EXPORT_WEIGHT_DTYPE) for f in sf.input.features]
    assert [x[0] for x in feats] == ["Full_Threats", "PP_3Wide", "HalfKAv2_hm^"], feats
    ft, quiet = read_nnue(a.sf_net, feats)

    # the .nnue stacks must equal nnue-pytorch's re-quantization of the loaded model (checks quantize_stacks)
    requant = quantize_stacks(sf)
    for s0, s1 in zip(quiet, requant):
        for k in s0:
            assert np.array_equal(s0[k], s1[k]), k

    vio = T.load_sf19(a.sf_net, "cpu")
    vio.layer_stacks.load_state_dict(torch.load(a.stacks, map_location="cpu", weights_only=False)["stacks"])
    violent = quantize_stacks(vio)

    ft["bias"].astype("<i2").tofile(f"{a.out}/ft_bias.i16")
    np.concatenate([ft["w"][0], ft["w"][1]]).astype(np.int8).tofile(f"{a.out}/ft_i8.i8")
    ft["w"][2].astype("<i2").tofile(f"{a.out}/ft_psq.i16")
    np.concatenate(ft["psqt"]).astype("<i4").tofile(f"{a.out}/psqt.i32")
    write_stacks(f"{a.out}/stacks_quiet.bin", quiet)
    write_stacks(f"{a.out}/stacks_violent.bin", violent)

    st = torch.load(a.head, map_location="cpu", weights_only=False)
    h = {k: v.float() for k, v in st["head"].items()}
    fq = lambda w: (w * 64).round().clamp(-128, 127).to(torch.int8)
    parts = [("wa", fq(h["wa"])),                 # [1024][64] int8 (/64)
             ("ba", h["ba"]),                     # [64]
             ("e_from", h["e_from"]), ("e_to", h["e_to"]), ("e_cap", h["e_cap"]),   # [384][192]
             ("e_promo", h["e_promo"]), ("e_cvio", h["e_cvio"]),                     # [5][192], [2][192]
             ("w1", fq(h["w1"])),                 # [16][192][6] int8 (/64)
             ("b1", h["b1"]), ("w2", h["w2"]), ("b2", h["b2"])]   # [16][6], [16][6], [16]
    layout, off = [], 0
    with open(f"{a.out}/move_head.bin", "wb") as f:
        for name, t in parts:
            arr = t.numpy()
            arr = arr.astype(np.int8) if arr.dtype == np.int8 else arr.astype("<f4")
            f.write(arr.tobytes())
            layout.append({"name": name, "shape": list(arr.shape), "dtype": str(arr.dtype), "offset": off})
            off += arr.nbytes
    meta = {"net": a.sf_net, "stacks": a.stacks, "head": a.head, "cb_scale": st.get("cb_scale"),
            "rows": {"threats": 59808, "pawn_pairs": 4560, "halfka": 22528},
            "loader_index": "threats [0, 59808), pawn pairs [59808, 64368), HalfKAv2_hm [64368, 88944) with 768 "
                            "planes per bucket; export row = b*704 + min(plane // 64, 10)*64 + sq",
            "move_head": layout, "in_offset": T.IN_OFFSET, "in_scaling": T.IN_SCALING}
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "move_head"}, indent=1))
    for x in layout:
        print(x)


if __name__ == "__main__":
    main()
