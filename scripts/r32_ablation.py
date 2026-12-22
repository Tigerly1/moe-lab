"""Round 32: which kernels gain from coded scales? One part coded at a time, ms per token on the stand-in or full model.
Arguments of r31_time.py."""

import copy
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3_5 import model as qwen35

sys.path.insert(0, str(Path(__file__).parent))
import r31_qwen36 as k
import r32_coded as c
from r27_full_qwen4 import guard
from r31_time import load

m, _ = load(Path(sys.argv[1]))
c.add_codes(m)
stock_linear, coded = nn.QuantizedLinear.__call__, {n: getattr(c, n) for n in ("moe", "delta", "qmv", "IN")}
plain_in = lambda inputs, **a: k.gd._in_kernel(inputs=inputs[:15], **a)
ARMS = {"none": set(), "lm_head": {"lm_head"}, "out_proj, attention": {"qmv"}, "linear in": {"IN"}, "experts": {"moe"},
        "lm_head + qmv": {"lm_head", "qmv"}, "all": {"lm_head", "qmv", "IN", "moe"}}
steps = {a: c.Step() for a in ARMS}
start = make_prompt_cache(m)
mx.eval(m(mx.random.randint(0, 248000, (1, 46), key=mx.random.key(1)), cache=start))


def go(arm, n=64):
    on = ARMS[arm]
    c.moe = coded["moe"] if "moe" in on else k.moe
    c.IN = coded["IN"] if "IN" in on else plain_in
    c.qmv = coded["qmv"] if "qmv" in on else lambda l, x: stock_linear(l, x)
    nn.QuantizedLinear.__call__ = lambda l, x: coded["qmv"](l, x) if l is m.lm_head and "lm_head" in on else stock_linear(l, x)
    qwen35.Qwen3_5TextModel.__call__ = lambda self, *a, **kw: steps[arm](self, *a, **kw)
    cache = copy.deepcopy(start)
    for i, _ in enumerate(generate_step(mx.array([5]), m, max_tokens=n, prompt_cache=cache)):
        if i == 0:
            t = time.perf_counter()
    guard()
    return (time.perf_counter() - t) / (n - 1) * 1e3


ms = {a: [] for a in ARMS}
with wired_limit(m, [generation_stream]):
    for r in range(6):
        for a in list(ARMS)[:: 1 if r % 2 else -1]:
            v = go(a, 64 if r else 8)
            if r:
                ms[a].append(v)
for a, v in ms.items():
    print(f"{a:22s}{statistics.median(v):7.3f} ms   {statistics.median(x - y for x, y in zip(v, ms['none'])) * 1e3:+7.0f} us against none")
json.dump(ms, open(sys.argv[2], "w"), indent=1)
