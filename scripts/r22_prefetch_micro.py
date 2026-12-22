"""Round 22: can a GPU read of a weight matrix warm the system cache for the GEMV that uses it?

Chains of 48 dependent steps on o_proj (4096 -> 2048, 4-bit, 4.7 MB) of 16 real layers, us per step:
  cold      GEMV on layer i mod 16 (75 MB in rotation, not cached)
  warm      GEMV always on layer 0
  touch     a kernel that loads one word per 128-byte line of layer i's weights, alone
  touch+use touch, then the GEMV on the same layer
  gap M     touch(i), then M MB of other weights are read, then the GEMV: how long the lines survive

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import load_model

sys.argv, argv = [sys.argv[0], "unused"], sys.argv
SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())
TOUCH = mx.fast.metal_kernel(
    name="r22_touch",
    input_names=["w", "dep"],
    output_names=["out"],
    source="""
        uint i = thread_position_in_grid.x;
        uint s = 0;
        for (uint k = i * 32; k < W; k += 32 * 4096) s += w[k];
        if (s == 0x9e3779b9) out[0] = s;
    """,
)


def touch(w, dep):
    return TOUCH(inputs=[w, dep], template=[("W", w.size)], grid=(4096, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]


def link(x, y):
    """x, but the GPU has to finish y first. mx.depends alone puts no barrier between the kernels of two calls."""
    return x + 0 * y.reshape(-1)[:1].astype(x.dtype)


def main():
    model, _ = load_model(SNAP, lazy=True)
    qs = [layer.self_attn.o_proj for layer in model.model.layers[:16]]
    mx.eval([q.parameters() for q in qs])
    del model
    x = mx.random.normal((1, 1, 4096)).astype(mx.bfloat16)
    mx.eval(x)

    def gap(m):
        def step(y, i):
            t = touch(qs[i % 16].weight, y)
            for k in range(m):
                t = touch(qs[(i + 5 + k) % 16].weight, t)
            return qs[i % 16](link(x, t))

        return step

    arms = {
        "cold": lambda y, i: qs[i % 16](y),
        "warm": lambda y, i: qs[0](y),
        "touch": lambda y, i: touch(qs[i % 16].weight, y),
    } | {f"gap {m * 4.2:.0f} MB": gap(m) for m in (0, 1, 2, 3, 4)}
    us = {n: [] for n in arms}
    for r in range(13):
        for n in list(arms)[:: 1 if r % 2 else -1]:
            y = x
            for i in range(48):
                y = link(x, arms[n](y, i))
            t = time.perf_counter()
            mx.eval(y)
            if r:
                us[n].append((time.perf_counter() - t) / 48e-6)
    out = {n: round(statistics.median(t), 1) for n, t in us.items()}
    for m in range(5):
        out[f"GEMV after gap {m * 4.2:.0f} MB"] = round(out[f"gap {m * 4.2:.0f} MB"] - (m + 1) * out["touch"], 1)
    for n, t in out.items():
        print(f"{n:26s} {t}")
    json.dump(out, open(argv[1], "w"), indent=1)


main()
