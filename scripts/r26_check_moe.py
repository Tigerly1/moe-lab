"""Round 26: is the four-dispatch MoE block bit-identical to mlx-lm? Real weights of Qwen4 layers 8 to 17.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model part>
"""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen4_exp import layers

sys.path.insert(0, str(Path(__file__).parent))
import r26_moe as fused

args = NS(num_experts_per_tok=8, hidden_size=2048, num_experts=256, moe_intermediate_size=512, shared_expert_intermediate_size=512)
weights, bad, n = mx.load(sys.argv[1]), {}, 0
for i in range(8, 18):
    moe = layers.SparseMoeBlock(args)
    nn.quantize(moe, group_size=64, bits=4, class_predicate=lambda p, l: hasattr(l, "to_quantized") and p != "gate")
    p = f"model.layers.{i}.mlp."
    moe.load_weights([(k[len(p) :], v) for k, v in weights.items() if k.startswith(p)])
    moe.eval()
    for seed, scale in enumerate((0.05, 0.3, 1.0, 1.0, 1.0, 5.0)):
        x = (scale * mx.random.normal((1, 1, 2048), key=mx.random.key(100 * i + seed))).astype(mx.bfloat16)
        logits = moe.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, 7, axis=-1)[..., :8]
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        fi, fw = fused.route(logits, 8)
        y = moe(x)
        for name, a, b in (("experts", idx, fi), ("weights", w, fw), ("output, same routing", y, fused.experts(moe, x, idx.flatten(), w.flatten())), ("whole block", y, fused.block(moe, x))):
            assert a.dtype == b.dtype and not mx.isnan(b).any().item(), (name, a.dtype, b.dtype)
            bad.setdefault(name, []).append((a.flatten() != b.flatten()).sum().item())
        n += 1
print(f"{n} cases; values that differ in any bit, in total:", {k: sum(v) for k, v in bad.items()})
