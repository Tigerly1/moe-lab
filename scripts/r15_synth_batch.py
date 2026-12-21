"""Round 15: batched decode of a synthetic Qwen3-shape model, run once per mlx-lm checkout (arm).

Real Qwen3-30B-A3B layer dimensions (D=2048, F=768, 128 experts, top-8), L layers, random weights,
affine 4-bit / group 64, bf16. No download. Each row of the batch gets its own random tokens, so the
rows route to different experts (random weights route close to uniformly; a trained router is more
concentrated, so this is the unfavourable case for grouping by expert).

    cd <mlx-lm checkout> && PYTHONPATH=. python <this file> out.json      (needs the models/layers layout)

Prints ms per decode step and µs per layer for B = 8 and 32 (or R15_BATCHES=8,32,64; load = B / 16), and how many SwitchGLU calls took the
kernels of mlx-lm#2044 (0 on a checkout without them).
"""

import json
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.layers import moe
from mlx_lm.models import qwen3_moe
from mlx_lm.models.cache import make_prompt_cache

L, E, K, VOCAB, PROMPT, STEPS, ROUNDS = 4, 128, 8, 1024, 16, 40, 5
kernel_calls = 0

if hasattr(moe, "switch_glu_by_expert"):  # count the calls that the #2044 kernels take
    _inner = moe.switch_glu_by_expert

    def _counted(glu, x, indices):
        global kernel_calls
        y = _inner(glu, x, indices)
        kernel_calls += y is not None
        return y

    moe.switch_glu_by_expert = _counted


def build():
    args = qwen3_moe.ModelArgs(
        model_type="qwen3_moe", hidden_size=2048, num_hidden_layers=L, intermediate_size=6144,
        num_attention_heads=32, num_experts=E, num_experts_per_tok=K, decoder_sparse_step=1,
        mlp_only_layers=[], moe_intermediate_size=768, rms_norm_eps=1e-6, vocab_size=VOCAB,
        num_key_value_heads=4, head_dim=128, rope_theta=1e6, tie_word_embeddings=False,
        max_position_embeddings=4096, norm_topk_prob=True,
    )
    model = qwen3_moe.Model(args)
    for layer in model.layers:  # one layer at a time, so the fp32 init weights are freed at once
        nn.quantize(layer, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        mx.eval(layer.parameters())
        mx.clear_cache()
    nn.quantize(model, group_size=64, bits=4)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    model.eval()
    return model


def run(model, B, steps, seed):
    mx.random.seed(seed)
    cache = make_prompt_cache(model)
    mx.eval(model(mx.random.randint(0, VOCAB, (B, PROMPT)), cache=cache), [c.state for c in cache])
    toks = mx.random.randint(0, VOCAB, (steps, B, 1))
    mx.eval(toks)
    t = time.perf_counter()
    for i in range(steps):
        out = model(toks[i], cache=cache)
        mx.eval(out, [c.state for c in cache])
    return (time.perf_counter() - t) / steps * 1e3


def main():
    global kernel_calls
    model = build()
    out = {
        "mlx": mx.__version__,
        "arch": mx.device_info().get("architecture"),
        "checkout": os.path.basename(os.path.dirname(os.path.dirname(mlx_lm.__file__))),
        "layers": L,
        "batch": {},
    }
    for B in [int(b) for b in os.environ.get("R15_BATCHES", "8,32").split(",")]:  # load = B / 16
        run(model, B, 4, 0)  # compile kernels
        kernel_calls = 0
        best = min(run(model, B, STEPS, 1 + r) for r in range(ROUNDS))
        # per run: L prompt calls and L per decode step
        frac = kernel_calls / (ROUNDS * L * (STEPS + 1))
        out["batch"][B] = {"ms_per_step": round(best, 3), "us_per_layer": round(best / L * 1e3, 1), "kernel_call_share": round(frac, 3)}
        print(f"B={B:2d}  {best:7.3f} ms/step  {best / L * 1e3:7.1f} us/layer  kernel calls {frac:.2f}")
    out["peak_gb"] = round(mx.get_peak_memory() / 2**30, 2)
    print("mlx", out["mlx"], out["checkout"], "peak GB", out["peak_gb"])
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
