"""Round 31: bytes that one token must read, from the headers of the checkpoint files, and the time this takes at the
measured 228 GB/s. Experts count 8 of 256; the embedding one row; the state of each linear attention is read and written.

    python r31_floor.py <model folder> ...
"""

import glob
import json
import struct
import sys
from pathlib import Path

BANDWIDTH = 228e9
for path in sys.argv[1:]:
    parts, linear = {}, set()
    for f in sorted(glob.glob(str(Path(path) / "model-*.safetensors"))):
        with open(f, "rb") as b:
            head = json.loads(b.read(struct.unpack("<Q", b.read(8))[0]))
        for k, v in head.items():
            if k == "__metadata__" or any(s in k for s in ("vision", "visual", "mtp.")):
                continue
            n = v["data_offsets"][1] - v["data_offsets"][0]
            if ".ple." in k and any(s in k for s in ("embed", "table")):
                kind, n = "n-gram", 0  # a few rows
            elif ".ple." in k:
                kind = "n-gram"
            elif "switch_mlp" in k or ".experts." in k:
                kind, n = "experts", n * 8 // 256
            elif ".mlp." in k:
                kind = "router, shared expert"
            elif "hyper_connection" in k:
                kind = "hyper-connections"
            elif "linear_attn" in k:
                kind = "linear attention"
                linear.add(k.split(".layers.")[1].split(".")[0])
            elif "self_attn" in k:
                kind = "full attention"
            elif "embed_tokens" in k:
                continue
            else:
                kind = "lm_head" if "lm_head" in k else "norms"
            parts[kind] = parts.get(kind, 0) + n
    parts["state of the linear attention"] = len(linear) * 2 * 32 * 128 * 128 * 4
    total = sum(parts.values())
    print(Path(path).name, f"{total / 1e9:.2f} GB per token, {total / BANDWIDTH * 1e3:.2f} ms")
    for k, n in sorted(parts.items(), key=lambda p: -p[1]):
        print(f"   {k:32s}{n / 1e6:8.1f} MB {n / BANDWIDTH * 1e3:6.2f} ms")
