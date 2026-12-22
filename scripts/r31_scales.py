"""Round 31: is every scale of a 4-bit checkpoint bf16(bias / q) with a whole q from -8 to -15? Then 3 bits replace the
16 bits of the scale without any change of the weights. CPU work; of a very large table the first 4 million groups.

    python r31_scales.py <model folder>"""

import glob
import json
import struct
import sys
from pathlib import Path

import numpy as np


def bf16(a, dtype="<u2"):
    return (a.astype(np.uint32) << 16).view(np.float32)


def round_bf16(f):
    u = f.astype(np.float32).view(np.uint32)
    r = u + 0x7FFF + ((u >> 16) & 1)  # nearest, ties to even
    return (r >> 16).astype(np.uint16)


where, kinds = {}, {}
for f in sorted(glob.glob(str(Path(sys.argv[1]) / "model-*.safetensors"))):
    with open(f, "rb") as raw:
        n = struct.unpack("<Q", raw.read(8))[0]
        head = json.loads(raw.read(n))
    data = np.memmap(f, np.uint8, "r", offset=8 + n)
    where |= {k: (data, v) for k, v in head.items() if k.endswith((".scales", ".biases"))}


def read(k):
    data, v = where[k]
    return np.array(data[slice(*v["data_offsets"])]).view("<u2")


total, good, zero, qs = 0, 0, 0, np.zeros(32, np.int64)
for k, (_, v) in where.items():
    if k.endswith(".scales") and v["dtype"] == "BF16":
        s, b = read(k), read(k.replace(".scales", ".biases"))
        if len(s) > 4_000_000:
            s, b = s[:4_000_000], b[:4_000_000]
        fs, fb = bf16(s), bf16(b)
        with np.errstate(all="ignore"):
            q = np.rint(fb / fs)
            ok = np.zeros(len(s), bool)
            for d in (0, -1, 1):
                ok |= round_bf16(fb / (q + d)) == s
        z = b == 0
        total, good, zero = total + len(s), good + int((ok & ~z).sum()), zero + int(z.sum())
        qs += np.bincount(np.clip(-q[ok & ~z], 0, 31).astype(int), minlength=32)
        kind = k.split(".")[-2]
        a = kinds.setdefault(kind, [0, 0])
        a[0] += len(s)
        a[1] += int(ok.sum())
print(f"{total} groups, scale = bf16(bias / q) in {good} ({good / total:.4%}), bias 0 in {zero}")
print("q used:", {-i: int(c) for i, c in enumerate(qs) if c})
print({k: f"{v[1] / v[0]:.4%}" for k, v in kinds.items()})
