"""Round 20: does the batched gain of mlx-lm#2044 survive larger Metal command-buffer limits (mlx#4521)?

48 layers = the first 4 real layers of Qwen3-30B-A3B-4bit repeated 12 times (~2 GB), so the host work and the
number of command buffers match the full model. B independent rows of real text, one token per row and step,
ms per step after the prompt. Run once per checkout (arm) and per MLX_MAX_MB_PER_BUFFER.

    cd <arm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import os
import statistics
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

STEPS, ROUNDS, PROMPT = 48, 4, 16
model, tok = load("mlx-community/Qwen3-30B-A3B-4bit", lazy=True)
model.model.layers = model.model.layers[:4] * 12
mx.eval(model.parameters())
ids = tok.encode(open("README.md").read() + open("mlx_lm/generate.py").read())
out = {"env": {k: v for k, v in os.environ.items() if k.startswith("MLX_")}, "ms": {}}
for B in (1, 8, 32):
    span = len(ids) // B
    rows = mx.array([ids[b * span : b * span + PROMPT] for b in range(B)])
    ts = []
    for r in range(ROUNDS + 1):
        cache = make_prompt_cache(model)
        y = model(rows, cache)[:, -1].argmax(-1)
        mx.eval(y)
        t = time.perf_counter()
        # tokens come from the text, so both arms do the same work; the dependency on y keeps the steps serial
        for i in range(STEPS):
            nxt = mx.array([ids[b * span + PROMPT + i] for b in range(B)]) + (y == 200000)
            y_new = model(nxt[:, None], cache)[:, -1].argmax(-1)
            mx.async_eval(y_new)
            mx.eval(y)
            y = y_new
        mx.eval(y)
        if r:
            ts.append((time.perf_counter() - t) / STEPS * 1e3)
    out["ms"][B] = [round(v, 3) for v in ts]
print({B: round(statistics.median(v), 2) for B, v in out["ms"].items()}, f"peak {mx.get_peak_memory() / 1e9:.1f} GB")
json.dump(out, open(sys.argv[1], "w"), indent=1)
