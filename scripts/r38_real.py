"""Round 38: the change against main on a real checkpoint, through mlx_lm's own generate_step.

python r38_real.py <model> <out.json>, in the mlx-lm checkout with the change. main = the same code with the new branch off.
Text, not random tokens: the prompt is a real file. PROMPT, N, ROUNDS from the environment."""
import hashlib
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())
import mlx.core as mx
import mlx_lm.models.qwen3_5.layers as L
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache

PROMPT, N, ROUNDS = (int(os.environ.get(k, d)) for k, d in (("PROMPT", 64), ("N", 256), ("ROUNDS", 3)))
step, count, windows = L.gated_delta_net_step, [0, 0], {"main": [], "change": []}


def counted(*a, **k):
    out = step(*a, **k)
    count[out is None] += 1
    return out


model, tok = load(sys.argv[1])
text = open(os.path.join(os.path.dirname(__file__), "../README.md")).read() * 8
ids = mx.array(tok.encode(text)[:PROMPT])
assert ids.size == PROMPT


def go(new, n, keep=False):
    L.gated_delta_net_step = (counted if keep else step) if new else lambda *a, **k: None
    cache, h, at, toks = make_prompt_cache(model), hashlib.sha256(), [], []
    for t, lp in generate_step(ids, model, max_tokens=n, prompt_cache=cache):
        at.append(time.perf_counter())
        toks.append(t)
        if keep:
            h.update(bytes(memoryview(lp.astype(mx.float32))))
    if keep:
        for c in cache:
            for a in c.state if not isinstance(c.state, tuple) else [x for x in c.state if x is not None]:
                for x in a if isinstance(a, list) else [a]:
                    if isinstance(x, mx.array):
                        h.update(bytes(memoryview(x.astype(mx.float32))))
        return toks, h.hexdigest()
    if n >= 256:
        windows["change" if new else "main"].append([(at[i + 63] - at[i]) / 63 * 1e3 for i in range(0, n - 63, 64)])
    return (at[-1] - at[0]) / (len(at) - 1) * 1e3


with wired_limit(model, [generation_stream]):
    ref, new = go(False, 128, True), go(True, 128, True)
    ms = {"main": [], "change": []}
    go(False, 16), go(True, 16)
    for r in range(ROUNDS):
        for a in ("main", "change") if r % 2 else ("change", "main"):
            ms[a].append(go(a == "change", N))
m, c = (statistics.median(v) for v in ms.values())
gain = [a / b for a, b in zip(ms["main"], ms["change"])]
print(f"{os.path.basename(sys.argv[1]):24s} prompt {PROMPT:5d}, {N} tokens: {m:.3f} -> {c:.3f} ms  {statistics.median(gain):.3f}x ({min(gain):.3f} to {max(gain):.3f})  "
      f"same bits: {ref == new}, new tokens {len(set(ref[0]))} distinct, kernel ran {count[0]}x, fell back {count[1]}x, peak {mx.get_peak_memory() / 1e9:.1f} GB")
json.dump({"prompt": PROMPT, "n": N, "same_bits": ref == new, "ran": count[0], "fell_back": count[1], "ms": ms, "windows": windows}, open(sys.argv[2], "w"), indent=1)
