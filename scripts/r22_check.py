"""Round 22: the sparse kernels against the formula computed with stock MLX ops, on real experts of 3 layers.

    cd <checkout of mlx-lm#2053> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file>
"""

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import load_model

sys.path.insert(0, str(Path(__file__).parent))
from r21_sparse_kernels import sparse_combine, transpose_down

SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())
model, _ = load_model(SNAP, lazy=True)
mx.random.seed(0)
for layer in (0, 20, 47):
    glu = model.model.layers[layer].mlp.switch_mlp
    t = transpose_down(glu.down_proj)
    for f, g in ((1, 1), (0.6, 0.4), (0.2, 0.1)):
        x = mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)
        inds = mx.random.permutation(128)[:8].astype(mx.uint32)[None, None]
        s = mx.softmax(mx.random.normal((1, 1, 8)), -1)
        xe = x[..., None, None, :]
        gate = nn.silu(glu.gate_proj(xe, inds)[0, 0, :, 0].astype(mx.float32)) * s[0, 0, :, None]
        h = gate * glu.up_proj(xe, inds)[0, 0, :, 0].astype(mx.float32)
        a = mx.abs(gate)
        thr = mx.sort(a.flatten())[int((1 - f) * a.size)] if f < 1 else mx.array(0.0)
        b = mx.where(a >= thr, mx.abs(h), 0)
        thr2 = mx.sort(b.flatten())[int((1 - g) * b.size)] if g < 1 else mx.array(0.0)
        h = mx.where((a >= thr) & (mx.abs(h) > thr2), h, 0)
        w = mx.stack([mx.dequantize(p[0], p[1], p[2], group_size=64, bits=4).astype(mx.float32) for i in inds.flatten().tolist() for p in [[glu.down_proj[n][i] for n in ("weight", "scales", "biases")]]])
        ref = (w @ h[..., None])[..., 0].sum(0)
        y = sparse_combine(glu, t, thr[None], x, inds, s, thr2[None]).flatten().astype(mx.float32)
        print(f"layer {layer:2d} up {f} down {g}: |error| / |y| = {(mx.linalg.norm(y - ref) / mx.linalg.norm(ref)).item():.1e}")
    model.model.layers[layer] = None
    mx.clear_cache()
