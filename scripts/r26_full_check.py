"""Round 26: 96 generated tokens on the Qwen4 stand-in, with an n-gram layer in layer 2 as in the real model.

Compares raw bits of every token, every log-probability and every cache array of stock and the fused step, then times
both with MLX's default buffer cache. The n-gram tables are random and small (10,000 rows, really ~12 GB in total), so
their lookups are cheaper than in the real model. Same arguments as r25_qwen4.py; the last one is the output file.
"""

import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import config, layers, model as qwen4

sys.path.insert(0, str(Path(__file__).parent))
import r26_moe
from r25_qwen4 import LAYERS, Q, build
from r26_model import Step, stock_model, supported

ROUNDS, CTX = int(os.environ.get("ROUNDS", 5)), int(os.environ.get("CTX", 64))


def bits(a):
    return a.view({1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.itemsize])


def stand_in(part):
    """r25's 4 real layers x 10, plus a small random n-gram layer in layer 2."""
    m = build(part)
    cfg = json.loads((Path(part).parent / "config.json").read_text())["text_config"]
    assert cfg["ple_layer_ids"] == [2]
    ple = layers.PLELayer(config.TextArgs.from_dict(cfg | {"ngram_vocab_size_base": 10000}), ple_layer_index=0)
    ple.set_dtype(mx.bfloat16)
    nn.quantize(ple, **Q)
    mx.eval(ple.parameters())
    second = copy.copy(m.layers[1])
    second.ple = ple
    m.model.layers = m.layers[:1] + [second] + m.layers[2:]
    return m


def main():
    m = stand_in(sys.argv[3])
    gates = [(l.mlp.gate.weight, l.mlp.gate.weight.astype(mx.float32)) for l in m.layers[:LAYERS]]
    mx.eval(gates)
    print("the kernels support this model:", supported(m.model))
    ids = mx.random.randint(0, 248000, (CTX,), key=mx.random.key(1))
    arms = {"stock": (None, 0), "all": (Step(r26_moe.block, True), 0), "all +gate32": (Step(r26_moe.block, True), 1)}

    def go(arm, n=96, keep=False):
        step, g32 = arms[arm]
        qwen4.Qwen4ExpModel.__call__ = (lambda self, *a, **k: step(self, *a, **k)) if step else stock_model
        for l, g in zip(m.layers[:LAYERS], gates):
            l.mlp.gate.weight = g[g32]
        cache, out = make_prompt_cache(m), []
        for i, (t, lp) in enumerate(generate_step(ids, m, max_tokens=n, prompt_cache=cache)):
            if i == 0:
                t0 = time.perf_counter()
            if keep:
                out.append((t, lp))
        ms = (time.perf_counter() - t0) / (n - 1) * 1e3
        return (out, [v for _, v in tree_flatten([c.state for c in cache]) if isinstance(v, mx.array)]) if keep else ms

    result = {"mlx": mx.__version__, "context": CTX, "steps": 96}
    with wired_limit(m, [generation_stream]):
        a = go("stock", keep=True)
        for arm in list(arms)[1:]:
            b = go(arm, keep=True)
            result[f"same bits, {arm}"] = r = {
                "tokens": [t for t, _ in a[0]] == [t for t, _ in b[0]],
                "log-probabilities": all(mx.array_equal(bits(p), bits(q)).item() for (_, p), (_, q) in zip(a[0], b[0])),
                "caches": len(a[1]) == len(b[1]) and all(mx.array_equal(bits(p), bits(q)).item() for p, q in zip(a[1], b[1])),
            }
            print(f"raw bits equal to stock, {arm}: {r}; {len(a[1])} cache arrays, {len(set(t for t, _ in a[0]))} different tokens")
            one = []
            for s in (None, arms[arm][0]):  # a prompt of one token
                qwen4.Qwen4ExpModel.__call__ = (lambda self, *a, **k: s(self, *a, **k)) if s else stock_model
                one.append(m(ids[None, :1], cache=make_prompt_cache(m)))
            result[f"one-token prompt, {arm}"] = mx.array_equal(bits(one[0]), bits(one[1])).item()
            print("  prompt of one token, same bits:", result[f"one-token prompt, {arm}"])
        del a, b
        ms = {k: [] for k in arms}
        for r in range(ROUNDS + 1):
            for k in list(arms)[:: 1 if r % 2 else -1]:
                t = go(k)
                if r:
                    ms[k].append(t)
    for k, v in ms.items():
        print(f"{k:12s}{statistics.median(v):7.2f} ms ({min(v):.2f} to {max(v):.2f})  same-round {statistics.median(s / x for s, x in zip(ms['stock'], v)):.3f}x")
    json.dump(result | {"ms": ms}, open(sys.argv[4], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
