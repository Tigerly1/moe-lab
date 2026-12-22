"""Round 23: how cheaply can an M4 GPU multiply 4-bit weights by 1, 2 or 4 vectors? (compute limit, not bandwidth)

One matrix of Qwen3 (q_proj, 4096 rows x 2048, 4.7 MB). "warm": the same layer every step (weights in the system
cache, so compute decides); "cold": 16 layers in rotation (75 MB). Chains of 48 dependent steps, us per step.
Every variant decodes a weight once and uses it for all T vectors:
  v0  as mlx-lm#2053: x read as bf16 and prescaled for every row, float(q & mask), float math
  v1  x prescaled once in a buffer, with its sum per 64-weight group; the rest as v0
  v2  v1, but a 32-bit word is split into two uchar4 by one AND each, float math
  v3  v2 in half math (16 products per half accumulator)
  v4  v2 with the low nibbles in half and the high nibbles in float (M3 and later can issue both at once)

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import load_model

sys.argv, argv = [sys.argv[0], "unused"], sys.argv
SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())
D, N = 2048, 4096

KERNEL = mx.fast.metal_kernel(
    name="r23_gemv",
    input_names=["x", "xp", "xh", "xg", "dep", "w", "s", "b"],
    output_names=["y"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup;
    const device uint* wr = w + row * (D / 8);
    float acc[T] = {0.0f};
    constexpr ushort4 mask = ushort4(0x000f, 0x00f0, 0x0f00, 0xf000);
    constexpr float4 pre = float4(1.0f, 1.0f / 16, 1.0f / 256, 1.0f / 4096);
    for (int k0 = lane * 16; k0 < D; k0 += 512) {
        float sc = float(s[row * (D / 64) + k0 / 64]);
        uint2 q = uint2(wr[k0 / 8], wr[k0 / 8 + 1]);
        if (V <= 1) {
            ushort4 h = as_type<ushort4>(q);
            float4 c0 = float4(h.x & mask), c1 = float4(h.y & mask), c2 = float4(h.z & mask), c3 = float4(h.w & mask);
            for (int t = 0; t < T; t++) {
                float4 x0, x1, x2, x3;
                if (V == 0) {
                    const device bfloat* p = x + t * D + k0;
                    x0 = float4(p[0], p[1], p[2], p[3]); x1 = float4(p[4], p[5], p[6], p[7]);
                    x2 = float4(p[8], p[9], p[10], p[11]); x3 = float4(p[12], p[13], p[14], p[15]);
                    float4 sum = x0 + x1 + x2 + x3;
                    acc[t] += float(b[row * (D / 64) + k0 / 64]) * (sum.x + sum.y + sum.z + sum.w);
                    x0 *= pre; x1 *= pre; x2 *= pre; x3 *= pre;
                } else {
                    const device float4* p = (const device float4*)(xp + t * D + k0);
                    x0 = p[0]; x1 = p[1]; x2 = p[2]; x3 = p[3];
                }
                acc[t] += sc * (dot(x0, c0) + dot(x1, c1) + dot(x2, c2) + dot(x3, c3));
            }
        } else {
            uint2 lo = q & 0x0f0f0f0f, hi = q & 0xf0f0f0f0;
            uchar4 l0 = as_type<uchar4>(lo.x), l1 = as_type<uchar4>(lo.y), h0 = as_type<uchar4>(hi.x), h1 = as_type<uchar4>(hi.y);
            for (int t = 0; t < T; t++) {
                const device float4* pf = (const device float4*)(xp + t * D + k0);
                const device half4* ph = (const device half4*)(xh + t * D + k0);
                if (V == 2) {
                    acc[t] += sc * (dot(pf[0], float4(l0)) + dot(pf[1], float4(h0)) + dot(pf[2], float4(l1)) + dot(pf[3], float4(h1)));
                } else if (V == 3) {
                    acc[t] += sc * float(dot(ph[0], half4(l0)) + dot(ph[1], half4(h0)) + dot(ph[2], half4(l1)) + dot(ph[3], half4(h1)));
                } else {
                    acc[t] += sc * (float(dot(ph[0], half4(l0)) + dot(ph[2], half4(l1))) + dot(pf[1], float4(h0)) + dot(pf[3], float4(h1)));
                }
            }
        }
    }
    if (V > 0) {
        float bb = float(b[row * (D / 64) + lane]);
        for (int t = 0; t < T; t++) acc[t] += bb * xg[t * 32 + lane];
    }
    for (int t = 0; t < T; t++) {
        float a = simd_sum(acc[t]);
        if (lane == 0) y[t * N + row] = bfloat(a);
    }
""",
)


def link(x, y):
    """x, but the GPU has to finish y first. mx.depends alone puts no barrier between the kernels of two calls."""
    return x + 0 * y.reshape(-1)[: x.size].reshape(x.shape).astype(x.dtype)


def main():
    model, _ = load_model(SNAP, lazy=True)
    qs = [layer.self_attn.q_proj for layer in model.model.layers[:16]]
    mx.eval([q.parameters() for q in qs])
    del model
    mx.random.seed(0)
    arms, check = {}, []
    for T in (1, 2, 4):
        x = mx.random.normal((T, D)).astype(mx.bfloat16)
        f = x.astype(mx.float32)
        plain = f * mx.array([1, 1 / 16, 1 / 256, 1 / 4096] * (D // 4))
        e = f.reshape(T, -1, 8)
        split = mx.concatenate([e[..., ::2], e[..., 1::2] / 16], -1).reshape(T, D)
        xg = f.reshape(T, 32, 64).sum(-1)
        mx.eval(x, plain, split, xg)
        ref = mx.concatenate([qs[0](x[t : t + 1]) for t in range(T)]).astype(mx.float32)
        for v in range(5):
            xp = split if v >= 2 else plain

            def gemv(y, q, v=v, T=T, x=x, xp=xp, xh=xp.astype(mx.float16), xg=xg):
                return KERNEL(
                    inputs=[link(x, y), xp, xh, xg, y, q.weight, q.scales, q.biases], template=[("T", T), ("V", v), ("D", D), ("N", N), ("SPT", 2)],
                    grid=(N * 32, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(T, N)], output_dtypes=[mx.bfloat16],
                )[0]

            check.append((f"T={T} v{v}", (mx.linalg.norm(gemv(x, qs[0]).astype(mx.float32) - ref) / mx.linalg.norm(ref)).item()))
            arms[f"T={T} v{v} warm"] = lambda y, i, g=gemv: g(y, qs[0])
            arms[f"T={T} v{v} cold"] = lambda y, i, g=gemv: g(y, qs[i % 16])
        arms[f"T={T} mlx warm"] = lambda y, i, x=x: qs[0](link(x, y))
        arms[f"T={T} mlx cold"] = lambda y, i, x=x: qs[i % 16](link(x, y))
    print("error vs mlx:", {n: f"{e:.1e}" for n, e in check})
    us = {n: [] for n in arms}
    for r in range(11):
        for n in list(arms)[:: 1 if r % 2 else -1]:
            y = mx.zeros((4, D), mx.bfloat16)
            for i in range(48):
                y = arms[n](y, i)
            t = time.perf_counter()
            mx.eval(y)
            if r:
                us[n].append((time.perf_counter() - t) / 48e-6)
    out = {n: round(statistics.median(t), 1) for n, t in us.items()}
    print(f"{'us per step':14s} {'warm':>7s} {'cold':>7s}")
    for T in (1, 2, 4):
        for a in ("mlx", "v0", "v1", "v2", "v3", "v4"):
            print(f"T={T} {a:10s} {out[f'T={T} {a} warm']:7.1f} {out[f'T={T} {a} cold']:7.1f}")
    json.dump({"us": out, "error": dict(check)}, open(argv[1], "w"), indent=1)


main()
