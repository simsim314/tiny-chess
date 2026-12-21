"""Split a binpack by whole chunks: every k-th chunk to the held-out file, the rest to the training file.

A .binpack is a sequence of chunks ("BINP", u32 size, compressed positions); a chunk stores runs of consecutive
positions of games, so splitting by chunk keeps those runs on one side (no near-duplicate leaks into held-out).
Stage 1's held-out sets use k = 10 (chunk i is held out when i % 10 == 5) on test80-2023-08-aug,
wrongIsRight-nodes5000 and fishpack32:

  python3 split_binpack.py data/binpacks/fishpack32.binpack data/binpacks/split/fishpack32 10
"""
import struct
import sys

src, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
counts = [0, 0]
with open(src, "rb") as f, open(out + "-train.binpack", "wb") as tr, open(out + "-val.binpack", "wb") as va:
    i = 0
    while True:
        h = f.read(8)
        if not h:
            break
        assert h[:4] == b"BINP", (i, h)
        n = struct.unpack("<I", h[4:])[0]
        body = f.read(n)
        assert len(body) == n
        dst = va if i % k == k // 2 else tr
        dst.write(h + body)
        counts[dst is va] += 1
        i += 1
print(f"{src}: {counts[0]} chunks to train, {counts[1]} to held-out")
