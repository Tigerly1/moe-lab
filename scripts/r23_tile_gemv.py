"""Round 23: which GEMV layout is fastest when M tokens of one chat share an expert (M = 1 to 4)?

y[t, row] = W[e][row] . x[t] for 8 cold experts per step out of 96, random affine 4-bit weights, bf16 vectors.
  up-like    2048 -> 1536 rows (gate and up together)      down-like  768 -> 2048 rows
  R          rows per simdgroup that use one load of x (mlx-lm#2044 uses 2 for gate+up, 2 for down)
  V          values of a row per lane and iteration
  S          1: a weight is decoded once for all M tokens; 0: each token decodes it again (the weights are in L1)
us per step, chain of 24 dependent steps.

    cd <mlx-lm checkout> && PYTHONPATH=. python <this file> out.json
"""

import json
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

E, U, CHAIN = 96, 8, 24
GEMV = mx.fast.metal_kernel(
    name="r23_tile_gemv",
    input_names=["x", "ex", "w", "s", "b"],
    output_names=["y"],
    header="""
    template <int V> inline float load_x(const device bfloat* p, thread float4* xs) {
        constexpr float4 pre = float4(1.0f, 1.0f / 16, 1.0f / 256, 1.0f / 4096);
        float4 sum = 0.0f;
        for (int i = 0; i < V / 4; i++) {
            float4 v = float4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]);
            sum += v;
            xs[i] = v * pre;
        }
        return sum.x + sum.y + sum.z + sum.w;
    }
    inline float4 dec(ushort q) { return float4(ushort4(q) & ushort4(0x000f, 0x00f0, 0x0f00, 0xf000)); }
    """,
    source="""
    uint lane = thread_index_in_simdgroup;
    uint row0 = (threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup) * R;
    uint tile = threadgroup_position_in_grid.y;
    if (row0 >= N) return;
    size_t base = size_t(ex[tile]) * N + row0;
    float acc[R][M];
    for (int r = 0; r < R; r++) for (int t = 0; t < M; t++) acc[r][t] = 0.0f;
    for (int k0 = lane * V; k0 < K; k0 += 32 * V) {
        if (S == 1) {
            float4 xs[M][V / 4];
            float sum[M];
            for (int t = 0; t < M; t++) sum[t] = load_x<V>(x + t * K + k0, xs[t]);
            for (int r = 0; r < R; r++) {
                const device ushort* q = (const device ushort*)w + (base + r) * (K / 4) + k0 / 4;
                size_t g = (base + r) * (K / 64) + k0 / 64;
                float sc = float(s[g]), bi = float(b[g]);
                float d[M];
                for (int t = 0; t < M; t++) d[t] = 0.0f;
                for (int i = 0; i < V / 4; i++) {
                    float4 c = dec(q[i]);
                    for (int t = 0; t < M; t++) d[t] += dot(xs[t][i], c);
                }
                for (int t = 0; t < M; t++) acc[r][t] += sc * d[t] + bi * sum[t];
            }
        } else {
            for (int t = 0; t < M; t++) {
                float4 xs[V / 4];
                float sum = load_x<V>(x + t * K + k0, xs);
                for (int r = 0; r < R; r++) {
                    const device ushort* q = (const device ushort*)w + (base + r) * (K / 4) + k0 / 4;
                    size_t g = (base + r) * (K / 64) + k0 / 64;
                    float d = 0.0f;
                    for (int i = 0; i < V / 4; i++) d += dot(xs[i], dec(q[i]));
                    acc[r][t] += float(s[g]) * d + float(b[g]) * sum;
                }
            }
        }
    }
    for (int r = 0; r < R; r++) for (int t = 0; t < M; t++) {
        float a = simd_sum(acc[r][t]);
        if (lane == 0) y[(tile * M + t) * N + row0 + r] = bfloat(a);
    }
""",
)


def link(x, y):
    """x, but the GPU has to finish y first. mx.depends alone puts no barrier between the kernels of two calls."""
    return x + 0 * y.reshape(-1)[: x.size].reshape(x.shape).astype(x.dtype)


def main():
    mx.set_cache_limit(256 << 20)
    rng, res = np.random.default_rng(0), {}
    for shape, K, N in (("up", 2048, 1536), ("down", 768, 2048)):
        parts = [mx.quantize(mx.random.normal((8, N, K)).astype(mx.bfloat16), group_size=64, bits=4) for _ in range(E // 8)]
        w, s, b = [mx.concatenate(p) for p in zip(*parts)]
        mx.eval(w, s, b)
        exs = [mx.array(rng.choice(E, U, replace=False).astype(np.uint32)) for _ in range(CHAIN)]
        arms = {}
        for M in (1, 2, 3, 4):
            x = mx.random.normal((M, K)).astype(mx.bfloat16)
            mx.eval(x, exs)
            for R, V, S in [(r, v, s_) for r in (1, 2, 4) for v in ((8, 16) if K == 768 else (16,)) for s_ in (0, 1) if M > 1 or s_]:

                def f(y, e, M=M, R=R, V=V, S=S, x=x):
                    return GEMV(
                        inputs=[link(x, y), e, w, s, b], template=[("K", K), ("N", N), ("M", M), ("R", R), ("V", V), ("S", S), ("SPT", 2)],
                        grid=(-(-N // (2 * R)) * 64, U, 1), threadgroup=(64, 1, 1), output_shapes=[(U * M, N)], output_dtypes=[mx.bfloat16],
                    )[0]

                W = mx.dequantize(w[exs[0]], s[exs[0]], b[exs[0]], group_size=64, bits=4).astype(mx.float32)
                ref = x.astype(mx.float32) @ W.swapaxes(-1, -2)
                y = f(x, exs[0]).reshape(U, M, N).astype(mx.float32)
                err = (mx.linalg.norm((y - ref).flatten()) / mx.linalg.norm(ref.flatten())).item()
                if err > 4e-3:
                    print(shape, M, R, V, S, f"error {err:.1e}")
                arms[M, R, V, S] = f
        us = {a: [] for a in arms}
        for r in range(9):
            for a in list(arms)[:: 1 if r % 2 else -1]:
                y = x
                for e in exs:
                    y = arms[a](y, e)
                t = time.perf_counter()
                mx.eval(y)
                if r:
                    us[a].append((time.perf_counter() - t) / CHAIN * 1e6)
        floor = U * K * N * 0.5625 / 228e3
        print(f"{shape}: {K} -> {N}, floor {floor:.0f} us")
        for M in (1, 2, 3, 4):
            rows = sorted((statistics.median(us[a]), a) for a in arms if a[0] == M)
            print(f"  M={M}  " + "  ".join(f"R{a[1]}V{a[2]}S{a[3]} {t:.0f}" for t, a in rows))
            res[f"{shape} M={M}"] = {f"R{a[1]} V{a[2]} S{a[3]}": round(t, 1) for t, a in rows}
        res[f"{shape} floor"] = round(floor, 1)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


main()
