"""Round 39: does MLX copy the whole KV cache of a layer while it makes one token?

python r39_copy.py <context> <out.json>, in an mlx-lm checkout. A Qwen3 of the 1.7B shape (28 attention layers, 8 KV heads), random 4-bit weights;
the cache is filled with random values, so there is no prefill. The peak above the memory in use shows copies: one copied layer adds its keys
or values. MLX_MAX_OPS_PER_BUFFER comes from the environment, so each setting is its own process."""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models import qwen3
from mlx_lm.models.cache import make_prompt_cache

CTX, N, ROUNDS, LAYERS = int(sys.argv[1]), int(os.environ.get("N", 96)), int(os.environ.get("ROUNDS", 3)), int(os.environ.get("LAYERS", 28))
model = qwen3.Model(qwen3.ModelArgs.from_dict(dict(model_type="qwen3", hidden_size=2048, num_hidden_layers=LAYERS, intermediate_size=6144, num_attention_heads=16,
    num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, vocab_size=32000, max_position_embeddings=40960, rope_theta=1e6, tie_word_embeddings=True)))
model.set_dtype(mx.bfloat16)
nn.quantize(model, 64, 4)
mx.eval(model.parameters())


def cache():
    out = make_prompt_cache(model)
    for i, c in enumerate(out):
        c.keys, c.values = (mx.random.normal((1, 8, CTX + 256, 128), key=mx.random.key(2 * i + j)).astype(mx.bfloat16) for j in range(2))
        c.offset = CTX
        mx.eval(c.keys, c.values)
    return out


ms, extra = [], []
with wired_limit(model, [generation_stream]):
    for r in range(ROUNDS + 1):
        c, at = cache(), []
        for i, (t, _) in enumerate(generate_step(mx.array([1]), model, max_tokens=N, prompt_cache=c)):
            if i == 16:
                mx.reset_peak_memory()
                active = mx.get_active_memory()
            if i >= 16:
                at.append(time.perf_counter())
        if r:
            ms.append((at[-1] - at[0]) / (len(at) - 1) * 1e3)
            extra.append((mx.get_peak_memory() - active) / 1e6)
        del c
one = 8 * 128 * 2 * (CTX + 256) / 1e6
print(f"context {CTX:6d}  ops {os.environ.get('MLX_MAX_OPS_PER_BUFFER', 'default'):>7s}  {statistics.median(ms):7.3f} ms ({min(ms):.3f} to {max(ms):.3f})  "
      f"peak above active {statistics.median(extra):6.1f} MB = {statistics.median(extra) / one:4.1f} x the keys of one layer ({one:.1f} MB)", flush=True)
json.dump({"context": CTX, "ops": os.environ.get("MLX_MAX_OPS_PER_BUFFER"), "ms": ms, "extra_mb": extra, "keys_of_one_layer_mb": one}, open(sys.argv[2], "w"), indent=1)
