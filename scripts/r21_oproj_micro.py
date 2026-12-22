"""Round 21: o_proj (4096 -> 2048, 4-bit) through the transposed kernel, us per call, by split and kept share.

Chain of 48 dependent calls over 16 real layers (75 MB, so the weights are not in the system cache).

    cd <checkout of mlx-lm#2053> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import load_model

sys.path.insert(0, str(Path(__file__).parent))
from r21_sparse_kernels import down_t, transpose_linear

SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())


def main():
    model, _ = load_model(SNAP, lazy=True)
    qs = [layer.self_attn.o_proj for layer in model.model.layers[:16]]
    mx.eval([q.parameters() for q in qs])
    del model
    mx.random.seed(0)
    x = mx.random.normal((1, 1, 4096)).astype(mx.bfloat16)
    a = mx.sort(mx.abs(x.astype(mx.float32)).flatten())
    thr = {f: a[int((1 - f) * 4096)][None] if f < 1 else mx.zeros(1) for f in (1.0, 0.5, 0.2)}
    ref = qs[0](x).flatten().astype(mx.float32)
    arms = {"stock": lambda y, i: qs[i](y)}
    for K, sg in ((4, 8), (4, 16), (8, 8), (16, 4), (32, 2)):
        ts, inds = [transpose_linear(q, K) for q in qs], mx.arange(K, dtype=mx.uint32)
        y = down_t(x.reshape(K, -1), inds, ts[0], 2048, sg)
        print(f"K={K} sg={sg}: error at thr 0 {(mx.abs(y - ref).max() / mx.abs(ref).max()).item():.1e}")
        for f in thr:
            arms[f"K={K} sg={sg} f={f}"] = lambda y, i, ts=ts, inds=inds, K=K, sg=sg, f=f: down_t(y.reshape(K, -1), inds, ts[i], 2048, sg, thr[f])
    us = {n: [] for n in arms}
    for r in range(13):
        for n in list(arms)[:: 1 if r % 2 else -1]:
            y = x
            for i in range(48):
                y = mx.depends(x, arms[n](y, i % 16))
            t = time.perf_counter()
            mx.eval(y)
            if r:
                us[n].append((time.perf_counter() - t) / 48e-6)
    out = {n: round(statistics.median(t), 1) for n, t in us.items()}
    for n, t in out.items():
        print(f"{n:20s} {t}")
    json.dump(out, open(sys.argv[1], "w"), indent=1)


main()
