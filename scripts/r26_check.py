"""Round 26: are the fused hyper-connection kernels bit-identical to mlx-lm? Real weights of Qwen4 layers 8 to 17.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model part>
"""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen4_exp import layers

sys.path.insert(0, str(Path(__file__).parent))
import r26_hyper as fused

args = NS(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6)
weights, bad, n = mx.load(sys.argv[1]), {}, 0
for i in range(8, 18):
    for part in ("attn_hyper_connection", "mlp_hyper_connection"):
        res = layers.GatedResidual(args)
        nn.quantize(res, group_size=64, bits=4)
        p = f"model.layers.{i}.{part}."
        res.load_weights([(k[len(p) :], v) for k, v in weights.items() if k.startswith(p)])
        for seed, scale in enumerate((1e-3, 0.1, 1.0, 1.0, 30.0)):
            key = mx.random.split(mx.random.key(100 * i + seed), 3)
            h = (scale * mx.random.normal((1, 1, 8192), key=key[0]) * (1 + mx.arange(8192) % 7)).astype(mx.bfloat16)
            x = (scale * mx.random.normal((1, 1, 2048), key=key[1])).astype(mx.bfloat16)
            inj = (2 * mx.random.uniform(shape=(1, 1, 4), key=key[2])).astype(mx.bfloat16)
            # stock, step by step as in GatedResidual.__call__
            h1 = layers._inject(h, x, inj)
            normed = res.hc_norm(h1)
            d = res.input_mix_weight_down(normed)
            w = nn.silu(d[..., :256] / 4)
            inject = 2 * mx.sigmoid(d[..., 256:] / 4)
            mixed, inject2 = res(h1)
            assert mx.array_equal(inject, inject2)
            fh, fn = fused.add_norm(res, h, x, inj)
            fw, fi = fused.down(res, normed)
            fy = fused.up_mix(res, w, normed)
            ah, ay, ai = fused.residual(res, h, x, inj)
            for name, a, b in (("add", h1, fh), ("norm", normed, fn), ("down w", w, fw), ("inject", inject, fi), ("up_mix", mixed, fy), ("all: h", h1, ah), ("all: mixed", mixed, ay), ("all: inject", inject, ai)):
                assert not mx.isnan(b).any().item() and a.dtype == b.dtype
                bad.setdefault(name, []).append((a.flatten() != b.flatten()).sum().item())
            n += 1
print(f"{n} cases; values that differ in any bit, in total:", {k: sum(v) for k, v in bad.items()})
