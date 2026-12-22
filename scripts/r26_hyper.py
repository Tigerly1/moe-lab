"""Round 26: the hyper-connections of Qwen4 for one token in three Metal kernels, bit-identical to mlx-lm.

mlx-lm runs, before every attention and every MoE block: add the last block's output to the 4 streams, RMS norm per
stream, scale, a 4-bit matmul 8192 -> 260, silu, a 4-bit matmul 256 -> 8192, sigmoid, multiply, mean over the streams;
about 10 dispatches that wait for each other. Here:
  add_norm   h += x * inject; RMS norm of each stream; scale
  down       the 260 rows; silu on 256 of them (w), 2 * sigmoid on 4 (the next inject)
  up_mix     for one output d the 4 rows of w (one per stream), sigmoid, multiply, mean
Each step keeps the order of additions and the rounding to bf16 of the MLX 0.33.0 kernels it replaces (rms_single_row,
affine_qmv_fast, affine_qmv, Sigmoid, sum), so the output bits are the same.
"""

import mlx.core as mx

HEADER = """
template <int V, typename T>
inline float load4(const device T* x, thread float* xs) {
    float sum = 0;
    for (int i = 0; i < V; i += 4) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
        xs[i] = x[i];
        xs[i + 1] = x[i + 1] / 16.0f;
        xs[i + 2] = x[i + 2] / 256.0f;
        xs[i + 3] = x[i + 3] / 4096.0f;
    }
    return sum;
}
template <int V>
inline float dot4(const device uint16_t* ws, thread const float* xs, float scale, float bias, float sum) {
    float accum = 0;
    for (int i = 0; i < V / 4; i++) {
        accum += (xs[4 * i] * (ws[i] & 0x000f) + xs[4 * i + 1] * (ws[i] & 0x00f0) +
                  xs[4 * i + 2] * (ws[i] & 0x0f00) + xs[4 * i + 3] * (ws[i] & 0xf000));
    }
    return scale * accum + sum * bias;
}
template <typename T>
inline T sigm(T x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"""

ADD_NORM = mx.fast.metal_kernel(
    name="r26_add_norm",
    input_names=["h", "x", "inj", "w", "eps"],
    output_names=["h2", "normed"],
    source="""
    // a threadgroup = one stream; a thread = 4 values
    threadgroup float inv[1];
    threadgroup float sums[32];
    uint s = threadgroup_position_in_grid.x;
    uint i0 = thread_position_in_threadgroup.x * 4;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const device T* hs = h + s * D + i0;
    float v[4];
    float acc = 0;
    for (int i = 0; i < 4; i++) {
        T p = x[i0 + i] * inj[s];
        T n = hs[i] + p;
        h2[s * D + i0 + i] = n;
        v[i] = n;
        acc += v[i] * v[i];
    }
    acc = simd_sum(acc);
    if (sg == 0) sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        acc = simd_sum(sums[lane]);
        if (lane == 0) inv[0] = metal::precise::rsqrt(acc / uint(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 4; i++) {
        T n = static_cast<T>(v[i] * inv[0]);
        normed[s * D + i0 + i] = n * w[s * D + i0 + i];
    }
""",
)

DOWN = mx.fast.metal_kernel(
    name="r26_down",
    input_names=["x", "dw", "ds", "db"],
    output_names=["w", "inj"],
    header=HEADER,
    source="""
    int row0 = (threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup) * R;
    if (row0 >= LR + HC) return;
    uint lane = thread_index_in_simdgroup;
    float res[R] = {0.0f};
    float xs[16];
    for (int k = lane * 16; k < K; k += 512) {
        float sum = load4<16>(x + k, xs);
        for (int r = 0; r < R; r++) {
            int row = row0 + r;
            if (row >= LR + HC) break;
            int g = row * (K / 64) + k / 64;
            res[r] += dot4<16>((const device uint16_t*)dw + row * (K / 4) + k / 4, xs, ds[g], db[g], sum);
        }
    }
    for (int r = 0; r < R; r++) {
        int row = row0 + r;
        float a = simd_sum(res[r]);
        if (lane == 0 && row < LR + HC) {
            T d = static_cast<T>(a) / static_cast<T>(HC);
            T y = sigm(d);
            if (row < LR) w[row] = d * y;
            else inj[row - LR] = static_cast<T>(2) * y;
        }
    }
""",
)

UP_MIX = mx.fast.metal_kernel(
    name="r26_up_mix",
    input_names=["w", "uw", "us", "ub", "normed"],
    output_names=["y"],
    header=HEADER,
    source="""
    int d = threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup;
    if (d >= D) return;
    uint lane = thread_index_in_simdgroup;
    float xs[8];
    float sum = load4<8>(w + lane * 8, xs);
    T total = 0;
    for (int s = 0; s < HC; s++) {
        int row = s * D + d;
        int g = row * (LR / 64) + lane / 8;
        float a = simd_sum(dot4<8>((const device uint16_t*)uw + row * (LR / 4) + lane * 2, xs, us[g], ub[g], sum));
        T m = sigm(static_cast<T>(a));
        T p = m * normed[row];
        total = total + p;
    }
    if (lane == 0) y[d] = total * static_cast<T>(1.0f / HC);
""",
)


def add_norm(res, h, x, inject):
    d, hc, t = res.d, res.hc, h.dtype
    return ADD_NORM(
        inputs=[h, x, inject, res.hc_norm.weight, res.hc_norm.eps], template=[("T", t), ("D", d)],
        grid=(hc * d // 4, 1, 1), threadgroup=(d // 4, 1, 1), output_shapes=[h.shape, h.shape], output_dtypes=[t, t],
    )


def down(res, normed, r=1, spt=2):
    q, n, t = res.input_mix_weight_down, res.lowrank + res.hc, normed.dtype
    return DOWN(
        inputs=[normed, q.weight, q.scales, q.biases],
        template=[("T", t), ("K", res.hc * res.d), ("LR", res.lowrank), ("HC", res.hc), ("R", r), ("SPT", spt)],
        grid=(-(-n // (r * spt)) * 32 * spt, 1, 1), threadgroup=(32 * spt, 1, 1),
        output_shapes=[(res.lowrank,), (res.hc,)], output_dtypes=[t, t],
    )


def up_mix(res, w, normed, spt=2):
    q, t = res.input_mix_weight_up, w.dtype
    return UP_MIX(
        inputs=[w, q.weight, q.scales, q.biases, normed],
        template=[("T", t), ("D", res.d), ("LR", res.lowrank), ("HC", res.hc), ("SPT", spt)],
        grid=(res.d * 32, 1, 1), threadgroup=(32 * spt, 1, 1),
        output_shapes=[(*normed.shape[:-1], res.d)], output_dtypes=[t],
    )[0]


def residual(res, h, x, inject):
    """(h + x * inject, the block's input, the next inject)"""
    h, normed = add_norm(res, h, x, inject)
    w, inject = down(res, normed)
    return h, up_mix(res, w, normed), inject
