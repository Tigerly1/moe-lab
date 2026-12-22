"""Round 30: one step of Qwen4 with R tokens in which every token has the bits of its own one-token step.

The dense weights are read once for all R tokens. The experts, the router and the reads of the KV cache are per token;
these kernels do not depend on each other, so the GPU can overlap them. The linear attention walks through the tokens
inside its kernel. With this, guessed tokens can be checked without changing the text (stock code cannot: r28).

    rows = Rows(); logits = rows(model, ids[1, R], cache)      # advances the cache by R tokens
"""

import mlx.core as mx
import r26_delta as gd
import r26_hyper as hy
import r26_moe
import r29_attention as at
import r29_ngram as ng
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.kernels.common import scalar
from mlx_lm.models.qwen4_exp import layers

_DOT4T = """
template <int V>
inline float dot4t(const thread uint16_t* ws, thread const float* xs, float scale, float bias, float sum) {
    float accum = 0;
    for (int i = 0; i < V / 4; i++) {
        accum += (xs[4 * i] * (ws[i] & 0x000f) + xs[4 * i + 1] * (ws[i] & 0x00f0) +
                  xs[4 * i + 2] * (ws[i] & 0x0f00) + xs[4 * i + 3] * (ws[i] & 0xf000));
    }
    return scale * accum + sum * bias;
}
"""


def _kernel(name, inputs, outputs, source, header):
    return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source, header=header)


# affine_qmv_fast of MLX for R inputs: 4 output rows per simdgroup, 16 values per lane, one read of the weights.
QMV = _kernel("rows_qmv", ["x", "w", "s", "b"], ["y"], """
    constexpr int NW = K / 4, NG = K / 64;
    int row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    uint lane = thread_index_in_simdgroup;
    float acc[R][4] = {{0}};
    float xs[R][16];
    float sum[R];
    for (int k = lane * 16; k < K; k += 512) {
        for (int r = 0; r < R; r++) {
            sum[r] = load4<16>(x + r * K + k, xs[r]);
        }
        for (int i = 0; i < 4; i++) {
            const device uint16_t* wp = (const device uint16_t*)w + size_t(row0 + i) * NW + k / 4;
            uint16_t ws[4] = {wp[0], wp[1], wp[2], wp[3]};
            float sc = s[size_t(row0 + i) * NG + k / 64];
            float bi = b[size_t(row0 + i) * NG + k / 64];
            for (int r = 0; r < R; r++) {
                acc[r][i] += dot4t<16>(ws, xs[r], sc, bi, sum[r]);
            }
        }
    }
    for (int r = 0; r < R; r++) {
        for (int i = 0; i < 4; i++) {
            float v = simd_sum(acc[r][i]);
            if (lane == 0) {
                y[size_t(r) * M + row0 + i] = static_cast<T>(v);
            }
        }
    }
""", hy.HEADER + _DOT4T)

DOWN = _kernel("rows_down", ["x", "dw", "ds", "db"], ["w", "inj"], """
    int row = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    if (row >= LR + HC) return;
    uint lane = thread_index_in_simdgroup;
    float res[R] = {0.0f};
    float xs[16];
    for (int k = lane * 16; k < K; k += 512) {
        int g = row * (K / 64) + k / 64;
        const device uint16_t* wp = (const device uint16_t*)dw + row * (K / 4) + k / 4;
        uint16_t ws[4] = {wp[0], wp[1], wp[2], wp[3]};
        float sc = ds[g], bi = db[g];
        for (int r = 0; r < R; r++) {
            float sum = load4<16>(x + r * K + k, xs);
            res[r] += dot4t<16>(ws, xs, sc, bi, sum);
        }
    }
    for (int r = 0; r < R; r++) {
        float a = simd_sum(res[r]);
        if (lane == 0) {
            T d = static_cast<T>(a) / static_cast<T>(HC);
            T y = sigm(d);
            if (row < LR) w[r * LR + row] = d * y;
            else inj[r * HC + row - LR] = static_cast<T>(2) * y;
        }
    }
""", hy.HEADER + _DOT4T)

UP_MIX = _kernel("rows_up_mix", ["w", "uw", "us", "ub", "normed"], ["y"], """
    int d = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    if (d >= D) return;
    uint lane = thread_index_in_simdgroup;
    float xs[R][8];
    float sum[R];
    T total[R];
    for (int r = 0; r < R; r++) {
        sum[r] = load4<8>(w + r * LR + lane * 8, xs[r]);
        total[r] = 0;
    }
    for (int s = 0; s < HC; s++) {
        int row = s * D + d;
        int g = row * (LR / 64) + lane / 8;
        const device uint16_t* wp = (const device uint16_t*)uw + row * (LR / 4) + lane * 2;
        uint16_t ws[2] = {wp[0], wp[1]};
        for (int r = 0; r < R; r++) {
            float a = simd_sum(dot4t<8>(ws, xs[r], us[g], ub[g], sum[r]));
            T m = sigm(static_cast<T>(a));
            T p = m * normed[r * HC * D + row];
            total[r] = total[r] + p;
        }
    }
    if (lane == 0) {
        for (int r = 0; r < R; r++) y[r * D + d] = total[r] * static_cast<T>(1.0f / HC);
    }
""", hy.HEADER + _DOT4T)

# r26's kernels, with R tokens: the convolution takes its older taps from the state or from the tokens before.
_IN = gd._IN_SOURCE
for old, new in [
    ("float xt[16];\n    float r[ROWS] = {0};", "float xt[16];\n    float r[R][ROWS] = {{0}};"),
    ("        float sum = gdn_load16<T>(xp, xt);\n        for (int i = 0; i < ROWS; i++) {", "        for (int t = 0; t < R; t++) {\n        float sum = gdn_load16<T>(xp + t * D, xt);\n        for (int i = 0; i < ROWS; i++) {"),
    ("r[i] += gdn_qdot16(wp + i * (D / 2), xt, s, b, sum);\n        }", "r[t][i] += gdn_qdot16(wp + i * (D / 2), xt, s, b, sum);\n        }\n        }"),
    ("float v = simd_sum(r[i]);\n        if (lane != uint(i)) {\n            continue;\n        }\n        int o = row0 + i;\n        T m = static_cast<T>(v);\n        if (o >= C) {\n            p[o] = m;\n            continue;\n        }",
     "float v[R];\n        for (int t = 0; t < R; t++) v[t] = simd_sum(r[t][i]);\n        if (lane != uint(i)) {\n            continue;\n        }\n        int o = row0 + i;\n        if (o >= C) {\n            for (int t = 0; t < R; t++) p[t * ALL + o] = static_cast<T>(v[t]);\n            continue;\n        }\n        T tap[3 + R];\n        for (int j = 0; j < 3; j++) tap[j] = conv_state[j * C + o];\n        for (int t = 0; t < R; t++) tap[3 + t] = static_cast<T>(v[t]);\n        for (int t = 0; t < R; t++) {"),
    ("T taps[4] = {conv_state[o], conv_state[C + o], conv_state[2 * C + o], m};", "const thread T* taps = tap + t;"),
    ("p[o] = c * gdn_sigmoid<T>(c);\n        conv_out[o] = taps[1];\n        conv_out[C + o] = taps[2];\n        conv_out[2 * C + o] = m;", "p[t * ALL + o] = c * gdn_sigmoid<T>(c);\n        }\n        for (int j = 0; j < 3 + R; j++) conv_out[j * C + o] = tap[j];"),
]:
    assert _IN.count(old) == 1, old
    _IN = _IN.replace(old, new)

_STEP = gd._STEP_SOURCE
_a, _b = _STEP.index("    const device T* q = p + hk * 128;"), _STEP.index("    threadgroup T yt[128];")
_heads = _STEP[_a:_b]
_STEP = _STEP[:_a] + _STEP[_b:]
_state = """    size_t so = (size_t(hv) * 128 + dv) * 128 + lr * 32;
    float state[32];
    for (int i = 0; i < 32; i++) {
        state[i] = state_in[so + i];
    }
"""
assert _STEP.count(_state) == 1
_STEP = _STEP.replace(_state, "").replace("    threadgroup T yt[128];\n", "    threadgroup T yt[128];\n" + _state + "    for (int t = 0; t < R; t++) {\n" + _heads.replace("= p +", "= p + t * ALL +").replace("= p[", "= p[t * ALL + "))
_store = """    for (int i = 0; i < 32; i++) {
        state_out[so + i] = state[i];
    }
"""
assert _STEP.count(_store) == 1 and _STEP.count("y[hv * 128 + i]") == 1
_STEP = _STEP.replace(_store, "").replace("y[hv * 128 + i]", "y[t * HV * 128 + hv * 128 + i]")
_STEP += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n" + _store

IN = _kernel("rows_gdn_in", ["x", "conv_state", "conv_w", "qw", "qs", "qb", "zw", "zs", "zb", "bw", "bs", "bb", "aw", "as_", "ab"],
             ["p", "conv_out"], _IN, gd._HEADER)
STEP = _kernel("rows_gdn_step", ["p", "state_in", "A_log", "dt_bias", "norm_w", "eps_qk", "eps_y", "inv_q", "inv_k"],
               ["y", "state_out"], _STEP, gd._HEADER)


def qmv(layer, x):
    """A quantized Linear for x [R, K] with the bits of R one-row calls. K must be a multiple of 512."""
    (r, k), m, t = x.shape, layer.weight.shape[0], x.dtype
    return QMV(inputs=[x, layer.weight, layer.scales, layer.biases], template=[("T", t), ("K", k), ("M", m), ("R", r)],
               grid=(m // 8 * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(r, m)], output_dtypes=[t])[0]


def residual(res, h, x, inj):
    """r26_hyper.residual for h [R, hc * d], x [R, d], inj [R, hc]."""
    n, d, hc, lr, t = h.shape[0], res.d, res.hc, res.lowrank, h.dtype
    pairs = [hy.add_norm(res, h[r], x[r], inj[r]) for r in range(n)]
    normed = mx.stack([p[1] for p in pairs])
    q, u = res.input_mix_weight_down, res.input_mix_weight_up
    w, inj = DOWN(inputs=[normed, q.weight, q.scales, q.biases], template=[("T", t), ("K", hc * d), ("LR", lr), ("HC", hc), ("R", n)],
                  grid=(-(-(lr + hc) // 2) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(n, lr), (n, hc)], output_dtypes=[t, t])
    y = UP_MIX(inputs=[w, u.weight, u.scales, u.biases, normed], template=[("T", t), ("D", d), ("LR", lr), ("HC", hc), ("R", n)],
               grid=(d * 32, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(n, d)], output_dtypes=[t])[0]
    return mx.stack([p[0] for p in pairs]), y, inj


def delta(net, x, conv, state):
    """GatedDeltaNet for x [R, d]: the output, the last 3 + R rows of the convolution, the state after R tokens."""
    r, t, hk, hv = x.shape[0], x.dtype, net.n_k, net.n_v
    kd, vd = hk * 128, hv * 128
    c, rows = 2 * kd + vd, 2 * kd + 2 * vd + 2 * hv
    ws = [a for p in (net.in_proj_qkv, net.in_proj_z, net.in_proj_b, net.in_proj_a) for a in (p.weight, p.scales, p.biases)]
    p, conv = IN(inputs=[x, conv, net.conv1d.weight, *ws], template=[("T", t), ("D", x.shape[1]), ("C", c), ("V", vd), ("HV", hv), ("R", r), ("ALL", rows)],
                 grid=(rows // 8 * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(r, rows), (1, 3 + r, c)], output_dtypes=[t, t])
    y, state = walk(net, p, state)
    return qmv(net.out_proj, y), conv, state, p


def walk(net, p, state):
    """The recurrence over the tokens of p; run again on fewer rows it gives the state after a rejected guess."""
    r, t, hv, inv = p.shape[0], p.dtype, net.n_v, 128**-0.5
    return STEP(inputs=[p, state, net.A_log, net.dt_bias, net.norm.weight, scalar(1e-6 * inv**2), scalar(net.norm.eps), scalar(inv**2, t), scalar(inv, t)],
                template=[("T", t), ("HK", net.n_k), ("HV", hv), ("R", r), ("ALL", p.shape[1])], grid=(512, hv, 1), threadgroup=(512, 1, 1),
                output_shapes=[(r, hv * 128), (1, hv, 128, 128)], output_dtypes=[t, mx.float32])


def moe(block, x):
    return mx.concatenate([r26_moe.block(block, x[r][None, None])[0] for r in range(x.shape[0])])
