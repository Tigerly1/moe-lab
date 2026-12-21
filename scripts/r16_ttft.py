"""Round 16: time to first token of ONE chat on a real model, run once per mlx-lm checkout (arm).

A new message of N tokens goes through mlx-lm's generate_step: N - 1 tokens in one prefill call (so the MoE
layer sees T = N - 1 tokens at once), then one decode step. Two cases:
  fresh   the message is the whole prompt (empty cache)
  cached  a 512-token context is already in the prompt cache (a follow-up turn)
For each N: the first call in the process ("cold", includes any kernel compilation for that T), then the
median of REPS further calls ("warm"). Tokens are real text (the checkout's README.md), not random ids.

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json [model]
"""

import json
import os
import statistics
import sys
import time

import mlx.core as mx
import mlx_lm
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.layers import moe
from mlx_lm.models.cache import make_prompt_cache

MODEL = sys.argv[2] if len(sys.argv) > 2 else "mlx-community/Qwen3-30B-A3B-4bit"
NS, CONTEXT, REPS = (9, 17, 33, 65, 129, 257), 512, 5
kernel_calls = 0

if hasattr(moe, "switch_glu_by_expert"):  # count the calls that the #2044 kernels take
    _inner = moe.switch_glu_by_expert

    def _counted(glu, x, indices):
        global kernel_calls
        y = _inner(glu, x, indices)
        kernel_calls += y is not None
        return y

    moe.switch_glu_by_expert = _counted


def first_token(model, ids, cache):
    """Seconds until generate_step yields its first token."""
    mx.synchronize()
    t = time.perf_counter()
    token, _ = next(generate_step(mx.array(ids), model, max_tokens=1, prompt_cache=cache))
    int(token)
    return time.perf_counter() - t


def main():
    global kernel_calls
    model, tokenizer = load(MODEL)
    ids = tokenizer.encode(open("README.md").read())
    assert len(ids) >= CONTEXT + max(NS), len(ids)
    context, rest = ids[:CONTEXT], ids[CONTEXT:]
    layers = len(model.layers)

    first_token(model, rest[:5], make_prompt_cache(model))  # one-time warm-up of everything that is not per-T

    out = {"mlx": mx.__version__, "model": MODEL, "checkout": os.path.basename(os.path.dirname(os.path.dirname(mlx_lm.__file__))), "fresh": {}, "cached": {}}
    for n in NS:
        msg = rest[:n]
        kernel_calls = 0
        cold = first_token(model, msg, make_prompt_cache(model))
        share = kernel_calls / layers  # 1.0 = the prefill call of every layer took the #2044 kernels
        warm = [first_token(model, msg, make_prompt_cache(model)) for _ in range(REPS)]
        out["fresh"][n] = {"cold_ms": round(cold * 1e3, 1), "warm_ms": round(statistics.median(warm) * 1e3, 1), "warm_min_ms": round(min(warm) * 1e3, 1), "kernel_layers": round(share, 2)}
        print(f"fresh  N={n:3d}  cold {cold * 1e3:7.1f} ms  warm {statistics.median(warm) * 1e3:7.1f} ms  kernel layers {share:.2f}")
    for n in NS:
        msg = rest[:n]
        times = []
        for _ in range(REPS):
            cache = make_prompt_cache(model)
            first_token(model, context, cache)  # the earlier turn, not timed
            times.append(first_token(model, msg, cache))
        out["cached"][n] = {"warm_ms": round(statistics.median(times) * 1e3, 1), "warm_min_ms": round(min(times) * 1e3, 1)}
        print(f"cached N={n:3d}  warm {statistics.median(times) * 1e3:7.1f} ms")
    out["peak_gb"] = round(mx.get_peak_memory() / 2**30, 2)
    print("mlx", out["mlx"], out["checkout"], "peak GB", out["peak_gb"])
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
