"""Round 26: a whole mixture-of-experts block for one token in four dispatches, bit-identical to mlx-lm.

  gate       stock matmul (float32 router logits)
  ROUTE      the top K experts in the order of argpartition (descending) and the softmax of their logits
  GATE_UP    gate and up rows of the K experts and of the shared expert, SwiGLU; plus the row of the shared expert's gate
  DOWN       down rows; per expert the output is rounded to bf16 as in gather_qmm, then weighted and added in order
The fused kernels of mlx-lm#2053 skip the roundings between these steps, so their bits differ from stock; here every
rounding and every order of additions of MLX 0.33.0 stays.
"""

import mlx.core as mx
from r26_hyper import HEADER

ROUTE = mx.fast.metal_kernel(
    name="r26_route",
    input_names=["logits"],
    output_names=["inds", "weights"],
    source="""
    uint lane = thread_index_in_simdgroup;
    constexpr int R = (E + 31) / 32;
    float v[R];
    for (int i = 0; i < R; i++) v[i] = int(lane + 32 * i) < E ? float(logits[lane + 32 * i]) : -INFINITY;
    float top[K];
    for (int k = 0; k < K; k++) {
        float best = -INFINITY;
        int at = E;
        for (int i = 0; i < R; i++) if (v[i] > best) { best = v[i]; at = lane + 32 * i; }
        float m = simd_max(best);
        int win = simd_min(best == m ? at : E);
        for (int i = 0; i < R; i++) if (int(lane + 32 * i) == win) v[i] = -INFINITY;
        top[k] = m;
        if (lane == 0) inds[k] = win;
    }
    // softmax_single_row: a thread takes 4 values, simd_sum over the threads
    float e[4], z = 0;
    for (int i = 0; i < 4; i++) {
        int k = lane * 4 + i;
        e[i] = k < K ? SOFTMAX_EXP(top[k] - top[0]) : 0.0f;
        z += e[i];
    }
    z = 1 / simd_sum(z);
    for (int i = 0; i < 4; i++) if (int(lane * 4 + i) < K) weights[lane * 4 + i] = e[i] * z;
""".replace("SOFTMAX_EXP", "metal::fast::exp"),
)

# A threadgroup takes SPT rows of one slot; slot K is the shared expert, the group after it the shared gate row.
GATE_UP = mx.fast.metal_kernel(
    name="r26_gate_up",
    input_names=["x", "inds", "gw", "gs", "gb", "uw", "us", "ub", "hgw", "hgs", "hgb", "huw", "hus", "hub", "kw", "ks", "kb"],
    output_names=["h", "sg"],
    header=HEADER,
    source="""
    constexpr int TPE = (N + SPT - 1) / SPT, NG = D / 64, NW = D / 4;
    uint lane = thread_index_in_simdgroup;
    int slot = threadgroup_position_in_grid.x / TPE;
    int row = (threadgroup_position_in_grid.x % TPE) * SPT + simdgroup_index_in_threadgroup;
    float xs[16];
    if (slot > K) {
        if (row > 0) return;
        float acc = 0;
        for (int k = lane * 16; k < D; k += 512) {
            float sum = load4<16>(x + k, xs);
            acc += dot4<16>((const device uint16_t*)kw + k / 4, xs, ks[k / 64], kb[k / 64], sum);
        }
        acc = simd_sum(acc);
        if (lane == 0) sg[0] = sigm(static_cast<T>(acc));
        return;
    }
    if (row >= N) return;
    bool shared = slot == K;
    size_t r = shared ? row : size_t(inds[slot]) * N + row;
    auto gq = (const device uint16_t*)(shared ? hgw : gw) + r * NW;
    auto uq = (const device uint16_t*)(shared ? huw : uw) + r * NW;
    const device T* gsc = (shared ? hgs : gs) + r * NG;
    const device T* gbi = (shared ? hgb : gb) + r * NG;
    const device T* usc = (shared ? hus : us) + r * NG;
    const device T* ubi = (shared ? hub : ub) + r * NG;
    float ga = 0, ua = 0;
    for (int k = lane * 16; k < D; k += 512) {
        float sum = load4<16>(x + k, xs);
        int g = k / 64;
        ga += dot4<16>(gq + k / 4, xs, gsc[g], gbi[g], sum);
        ua += dot4<16>(uq + k / 4, xs, usc[g], ubi[g], sum);
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lane == 0) {
        T g = static_cast<T>(ga), u = static_cast<T>(ua);
        T a = g * sigm(g);
        h[slot * N + row] = a * u;
    }
""",
)

DOWN = mx.fast.metal_kernel(
    name="r26_down_sum",
    input_names=["h", "inds", "weights", "sg", "dw", "ds", "db", "hdw", "hds", "hdb"],
    output_names=["y"],
    header=HEADER,
    source="""
    constexpr int NG = N / 64, NW = N / 4;
    uint lane = thread_index_in_simdgroup;
    int row = threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup;
    if (row >= D) return;
    float xs[16], p[K + 1];
    for (int slot = 0; slot <= K; slot++) {
        bool shared = slot == K;
        size_t r = shared ? row : size_t(inds[slot]) * D + row;
        auto q = (const device uint16_t*)(shared ? hdw : dw) + r * NW;
        const device T* sc = (shared ? hds : ds) + r * NG;
        const device T* bi = (shared ? hdb : db) + r * NG;
        float acc = 0;
        for (int k = lane * 16; k < N; k += 512) {
            float sum = load4<16>(h + slot * N + k, xs);
            acc += dot4<16>(q + k / 4, xs, sc[k / 64], bi[k / 64], sum);
        }
        p[slot] = static_cast<T>(simd_sum(acc));
    }
    if (lane == 0) {
        #pragma METAL fp contract(off)
        float total = 0;
        for (int slot = 0; slot < K; slot++) {
            float q = weights[slot] * p[slot];
            total = total + q;
        }
        T s = sg[0] * static_cast<T>(p[K]);
        y[row] = static_cast<T>(total) + s;
    }
""",
)


def route(logits, k):
    return ROUTE(
        inputs=[logits], template=[("E", logits.shape[-1]), ("K", k)], grid=(32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(k,), (k,)], output_dtypes=[mx.uint32, mx.float32],
    )


def block(moe, x, spt=(2, 4)):
    """SparseMoeBlock.__call__ of qwen4_exp for one token."""
    inds, w = route(moe.gate(x.astype(mx.float32)), moe.top_k)
    return experts(moe, x, inds, w, spt)


def experts(moe, x, inds, w, spt=(2, 4)):
    glu, sh, kg = moe.switch_mlp, moe.shared_expert, moe.shared_expert_gate
    K, N, D, t = inds.size, glu.gate_proj.weight.shape[1], x.shape[-1], x.dtype
    q = lambda l: [l.weight, l.scales, l.biases]
    tpe = -(-N // spt[0])
    h, sg = GATE_UP(
        inputs=[x, inds, *q(glu.gate_proj), *q(glu.up_proj), *q(sh.gate_proj), *q(sh.up_proj), *q(kg)],
        template=[("T", t), ("D", D), ("N", N), ("K", K), ("SPT", spt[0])],
        grid=(((K + 1) * tpe + 1) * 32 * spt[0], 1, 1), threadgroup=(32 * spt[0], 1, 1),
        output_shapes=[((K + 1) * N,), (1,)], output_dtypes=[t, t],
    )
    return DOWN(
        inputs=[h, inds, w, sg, *q(glu.down_proj), *q(sh.down_proj)],
        template=[("T", t), ("D", D), ("N", N), ("K", K), ("SPT", spt[1])],
        grid=(-(-D // spt[1]) * 32 * spt[1], 1, 1), threadgroup=(32 * spt[1], 1, 1),
        output_shapes=[x.shape], output_dtypes=[t],
    )[0]
