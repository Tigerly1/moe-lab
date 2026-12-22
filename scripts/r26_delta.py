"""Round 26: the linear attention of Qwen4 (GatedDeltaNet) for one token in two kernels before its out_proj.

  gdn_in     the four projections of x, the 4-tap convolution, silu, the new convolution state
  gdn_step   RMS norm of q and k, beta and g, the recurrent state update, the gated output norm; one group per value head
Stock needs about 22 dispatches in 12 dependent levels. Every rounding to bf16 and every order of additions of
MLX 0.33.0 and mlx-lm (gated_delta_step_packed_btree) stays, so the output and both states have the same bits.
Design by a research agent of this project; checked by r26_check_delta.py.
"""

from functools import lru_cache

import mlx.core as mx
from mlx_lm.kernels.common import scalar

_HEADER = """
template <typename T>
inline float gdn_load16(const device T* x, thread float* xt) {
    float sum = 0;
    for (int i = 0; i < 16; i += 4) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
        xt[i] = x[i];
        xt[i + 1] = x[i + 1] / 16.0f;
        xt[i + 2] = x[i + 2] / 256.0f;
        xt[i + 3] = x[i + 3] / 4096.0f;
    }
    return sum;
}

inline float gdn_qdot16(
    const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
    float accum = 0;
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < 4; i++) {
        accum +=
            (xt[4 * i] * (ws[i] & 0x000f) +
             xt[4 * i + 1] * (ws[i] & 0x00f0) +
             xt[4 * i + 2] * (ws[i] & 0x0f00) +
             xt[4 * i + 3] * (ws[i] & 0xf000));
    }
    return scale * accum + sum * bias;
}

template <typename T>
inline T gdn_sigmoid(T x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}

template <typename T>
inline T gdn_logaddexp(T x, T y) {
    if (metal::isnan(x) || metal::isnan(y)) {
        return metal::numeric_limits<T>::quiet_NaN();
    }
    constexpr T inf = metal::numeric_limits<T>::infinity();
    T maxval = metal::max(x, y);
    T minval = metal::min(x, y);
    return (minval == -inf || maxval == inf)
        ? maxval
        : (maxval + log1p(metal::exp(minval - maxval)));
}
"""

# Rows of the output p: qkv [0, C) after conv and silu, then z [V], b [HV], a [HV] as projected.
_IN_SOURCE = """
    constexpr int ROWS = 4;
    int row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * ROWS;
    uint lane = thread_index_in_simdgroup;

    const device uint32_t* w = qw;
    const device T* sc = qs;
    const device T* bi = qb;
    int r0 = row0;
    if (row0 >= C + V + HV) {
        w = aw; sc = as_; bi = ab; r0 = row0 - (C + V + HV);
    } else if (row0 >= C + V) {
        w = bw; sc = bs; bi = bb; r0 = row0 - (C + V);
    } else if (row0 >= C) {
        w = zw; sc = zs; bi = zb; r0 = row0 - C;
    }

    // qmv_fast_impl of mlx: 16 values per lane, 512 per step.
    const device uint8_t* wp = (const device uint8_t*)w + r0 * (D / 2) + lane * 8;
    sc += r0 * (D / 64) + lane / 4;
    bi += r0 * (D / 64) + lane / 4;
    const device T* xp = x + lane * 16;
    float xt[16];
    float r[ROWS] = {0};
    for (int k = 0; k < D; k += 512) {
        float sum = gdn_load16<T>(xp, xt);
        for (int i = 0; i < ROWS; i++) {
            float s = sc[i * (D / 64)];
            float b = bi[i * (D / 64)];
            r[i] += gdn_qdot16(wp + i * (D / 2), xt, s, b, sum);
        }
        wp += 256;
        sc += 8;
        bi += 8;
        xp += 512;
    }

    for (int i = 0; i < ROWS; i++) {
        float v = simd_sum(r[i]);
        if (lane != uint(i)) {
            continue;
        }
        int o = row0 + i;
        T m = static_cast<T>(v);
        if (o >= C) {
            p[o] = m;
            continue;
        }
        T taps[4] = {conv_state[o], conv_state[C + o], conv_state[2 * C + o], m};
        float acc = 0.0;
        for (int j = 0; j < 4; j++) {
            auto wj = conv_w[o * 4 + j];
            acc += static_cast<float>(taps[j]) * wj;
        }
        T c = static_cast<T>(acc);
        p[o] = c * gdn_sigmoid<T>(c);
        conv_out[o] = taps[1];
        conv_out[C + o] = taps[2];
        conv_out[2 * C + o] = m;
    }
"""

# One threadgroup per value head: 16 simdgroups of 8 value rows, 4 lanes per row, as the packed
# kernel of gated_delta.py. DK = DV = 128.
_STEP_SOURCE = """
    constexpr int KD = HK * 128;
    constexpr int VD = HV * 128;
    uint hv = threadgroup_position_in_grid.y;
    uint hk = hv / (HV / HK);
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint lr = lane & 3;
    uint dv = sg * 8 + lane / 4;
    const device T* q = p + hk * 128;
    const device T* k = p + KD + hk * 128;
    const device T* v = p + 2 * KD + hv * 128;
    const device T* z = p + 2 * KD + VD + hv * 128;
    T b = p[2 * KD + 2 * VD + hv];
    T a = p[2 * KD + 2 * VD + HV + hv];
    threadgroup T yt[128];

    // rms_single_row of mlx for q and k: 32 lanes of 4 values, then simd_sum.
    float qa = 0;
    float ka = 0;
    for (int i = 0; i < 4; i++) {
        float qi = q[lane * 4 + i];
        float ki = k[lane * 4 + i];
        qa += qi * qi;
        ka += ki * ki;
    }
    qa = simd_sum(qa);
    ka = simd_sum(ka);
    float qr = metal::precise::rsqrt(qa / 128u + eps_qk);
    float kr = metal::precise::rsqrt(ka / 128u + eps_qk);

    // beta = sigmoid(b) in T; g = exp(-exp(A_log) * softplus(a + dt_bias)), softplus in T.
    float beta = static_cast<float>(gdn_sigmoid<T>(b));
    T ab = a + dt_bias[hv];
    float sp = static_cast<float>(gdn_logaddexp<T>(ab, T(0)));
    float nA = -metal::precise::exp(static_cast<float>(A_log[hv]));
    float gt = metal::precise::exp(nA * sp);

    const device T* q_ = q + lr * 32;
    const device T* k_ = k + lr * 32;
    size_t so = (size_t(hv) * 128 + dv) * 128 + lr * 32;
    float state[32];
    for (int i = 0; i < 32; i++) {
        state[i] = state_in[so + i];
    }

    float part[8];
    for (int pb = 0; pb < 8; pb++) {
        float acc = 0.0f;
        for (int i = 0; i < 4; i++) {
            int e = pb * 4 + i;
            T kn = inv_k * static_cast<T>(static_cast<float>(k_[e]) * kr);
            state[e] = state[e] * gt;
            acc += state[e] * static_cast<float>(kn);
        }
        part[pb] = acc;
    }
    float kv_mem =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1);
    kv_mem += simd_shuffle_xor(kv_mem, 2);

    float delta = (static_cast<float>(v[dv]) - kv_mem) * beta;

    for (int pb = 0; pb < 8; pb++) {
        float acc = 0.0f;
        for (int i = 0; i < 4; i++) {
            int e = pb * 4 + i;
            T kn = inv_k * static_cast<T>(static_cast<float>(k_[e]) * kr);
            T qn = inv_q * static_cast<T>(static_cast<float>(q_[e]) * qr);
            state[e] = state[e] + static_cast<float>(kn) * delta;
            acc += state[e] * static_cast<float>(qn);
        }
        part[pb] = acc;
    }
    float out =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    out += simd_shuffle_xor(out, 1);
    out += simd_shuffle_xor(out, 2);
    if (lr == 0) {
        yt[dv] = static_cast<T>(out);
    }
    for (int i = 0; i < 32; i++) {
        state_out[so + i] = state[i];
    }

    // The gated norm. Every simdgroup sums the head again, which saves a second barrier.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ya = 0;
    for (int i = 0; i < 4; i++) {
        float yi = yt[lane * 4 + i];
        ya += yi * yi;
    }
    ya = simd_sum(ya);
    float yr = metal::precise::rsqrt(ya / 128u + eps_y);
    if (lane < 8) {
        uint i = sg * 8 + lane;
        T n = norm_w[i] * static_cast<T>(static_cast<float>(yt[i]) * yr);
        float gate = gdn_sigmoid<float>(static_cast<float>(z[i]));
        y[hv * 128 + i] = static_cast<T>(static_cast<float>(n) * gate);
    }
"""

_in_kernel = mx.fast.metal_kernel(
    name="gdn_in",
    input_names=["x", "conv_state", "conv_w", "qw", "qs", "qb", "zw", "zs", "zb",
                 "bw", "bs", "bb", "aw", "as_", "ab"],
    output_names=["p", "conv_out"],
    header=_HEADER,
    source=_IN_SOURCE,
)
_step_kernel = mx.fast.metal_kernel(
    name="gdn_step",
    input_names=["p", "state_in", "A_log", "dt_bias", "norm_w",
                 "eps_qk", "eps_y", "inv_q", "inv_k"],
    output_names=["y", "state_out"],
    header=_HEADER,
    source=_STEP_SOURCE,
)


@lru_cache
def _fn(hk: int, hv: int, eps: float):
    inv = 128**-0.5
    kd, vd = hk * 128, hv * 128
    c, rows = 2 * kd + vd, 2 * kd + 2 * vd + 2 * hv

    def step(x, conv_state, state, conv_w, A_log, dt_bias, norm_w, *weights):
        T = x.dtype
        p, conv_out = _in_kernel(
            inputs=[x, conv_state, conv_w, *weights],
            template=[("T", T), ("D", x.shape[-1]), ("C", c), ("V", vd), ("HV", hv)],
            grid=(rows // 8 * 64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(rows,), (1, 3, c)],
            output_dtypes=[T, T],
        )
        # 1e-6 and its scaling: normalize_qk in layers/recurrent.py.
        y, state = _step_kernel(
            inputs=[p, state, A_log, dt_bias, norm_w, scalar(1e-6 * inv**2), scalar(eps),
                    scalar(inv**2, T), scalar(inv, T)],
            template=[("T", T), ("HK", hk), ("HV", hv)],
            grid=(512, hv, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(1, 1, vd), (1, hv, 128, 128)],
            output_dtypes=[T, mx.float32],
        )
        return y, conv_out, state

    return mx.compile(step)


def gated_delta_token(net, x, cache):
    """GatedDeltaNet up to its out_proj, for one token. The caller checks the format: supported() in r26_model.py."""
    ws = []
    for p in (net.in_proj_qkv, net.in_proj_z, net.in_proj_b, net.in_proj_a):
        ws += [p.weight, p.scales, p.biases]
    y, cache[0], cache[1] = _fn(net.n_k, net.n_v, net.norm.eps)(
        x, cache[0], cache[1], net.conv1d.weight, net.A_log, net.dt_bias, net.norm.weight, *ws
    )
    return y
