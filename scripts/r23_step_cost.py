"""Round 23: ms per step that checks T known tokens of ONE chat (T - 1 of them guessed), on the 2.4 GB stand-in.

The stand-in is the first 4 real layers of Qwen3-30B-A3B-4bit repeated 12 times. Text: a source file of mlx-lm, 1024
tokens of context first. Every step ends with argmax over all T positions and mx.eval, as a real check would.
  plain    generate_step, one token per step, the next step is prepared while the GPU works (what users have today)
  stock    gather_qmm for every T          pr2044   the batch kernels of mlx-lm#2044
"unique" is the mean number of different experts per layer and step; real layers of the full model have about
12.5 / 18.5 / 28 for T = 2 / 4 / 8.

    cd <checkout of mlx-lm#2044> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import statistics
import sys
import time

import mlx.core as mx
import mlx_lm.kernels.switch_glu_batch as sb
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.layers.moe import SwitchGLU
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

LAYERS, REPEAT, CTX, TS = 4, 12, 1024, (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
real_load, real_call = sb.supported_load, SwitchGLU.__call__


def main():
    mx.set_cache_limit(256 << 20)
    model, tok = load("mlx-community/Qwen3-30B-A3B-4bit", lazy=True)
    model.model.layers = model.model.layers[:LAYERS] * REPEAT
    mx.eval(model.parameters())
    ids = tok.encode(open("mlx_lm/generate.py").read())[: CTX + 256]
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array(ids[:CTX])[None], cache=cache))

    def steps(arm, T, n):
        sb.supported_load = real_load if arm == "pr2044" else lambda *a: False
        t0 = time.perf_counter()
        for i in range(n):
            j = CTX + (i * T) % (256 - T)
            mx.eval(mx.argmax(model(mx.array(ids[j : j + T])[None], cache=cache), -1))
        ms = (time.perf_counter() - t0) / n * 1e3
        trim_prompt_cache(cache, n * T)
        return ms

    def plain():
        k = 0
        for _ in generate_step(mx.array(ids[CTX : CTX + 8]), model, max_tokens=49, prompt_cache=cache):
            t0 = time.perf_counter() if k == 0 else t0
            k += 1
        ms = (time.perf_counter() - t0) / (k - 1) * 1e3
        trim_prompt_cache(cache, cache[0].offset - CTX)
        return ms

    unique, seen = {}, []

    def spy(self, x, inds, *a, **k):
        seen.append(inds)
        return real_call(self, x, inds, *a, **k)

    SwitchGLU.__call__ = spy
    for T in TS:
        seen.clear()
        steps("stock", T, 2)
        unique[T] = round(float(np.mean([len(np.unique(np.array(i))) for i in seen])), 1)
    SwitchGLU.__call__ = real_call
    ms = {(a, T): [] for T in TS for a in ("stock", "pr2044")} | {("plain", 1): []}
    with wired_limit(model, [generation_stream]):
        for r in range(6):
            for a, T in list(ms)[:: 1 if r % 2 else -1]:
                v = plain() if a == "plain" else steps(a, T, 8)
                if r:
                    ms[a, T].append(v)
    med = {k: statistics.median(v) for k, v in ms.items()}
    out = {"mlx": mx.__version__, "plain": round(med["plain", 1], 2), "unique": unique}
    out |= {a: {T: round(med[a, T], 2) for T in TS} for a in ("stock", "pr2044")}
    print(f"plain decoding {out['plain']} ms per token, peak {mx.get_peak_memory() / 1e9:.2f} GB")
    for T in TS:
        print(f"T={T:2d}  unique {unique[T]:5.1f}  stock {med['stock', T]:6.2f}  pr2044 {med['pr2044', T]:6.2f} ms  ({med['stock', T] / med['pr2044', T]:.2f}x)")
    json.dump(out, open(sys.argv[1], "w"), indent=1)


main()
