"""Round 37: one token of the gated delta net in one kernel, everything between the projections and out_proj.

The kernel of round 26 also decodes the 4-bit projections. This one does not touch weights: it takes what the four
projections of mlx-lm give, so it works for any quantization and for any batch. In it: the 4-tap convolution and silu,
the new convolution state, the norms of q and k, beta and g, the state update, the gated output norm. Same bits.
"""

import mlx.core as mx
import r26_delta as gd
from mlx_lm.kernels.common import scalar

SRC = gd._STEP_SOURCE


def _sub(old, new):
    global SRC
    assert SRC.count(old) == 1, old
    SRC = SRC.replace(old, new)


_sub("""    const device T* q = p + hk * 128;
    const device T* k = p + KD + hk * 128;
    const device T* v = p + 2 * KD + hv * 128;
    const device T* z = p + 2 * KD + VD + hv * 128;
    T b = p[2 * KD + 2 * VD + hv];
    T a = p[2 * KD + 2 * VD + HV + hv];
    threadgroup T yt[128];
""", """    uint batch = threadgroup_position_in_grid.z;
    constexpr int C = 2 * KD + VD;
    const device T* z = z_in + (batch * HV + hv) * 128;
    T b = b_in[batch * HV + hv];
    T a = a_in[batch * HV + hv];
    threadgroup T q[128];
    threadgroup T k[128];
    threadgroup T v[128];
    threadgroup T yt[128];

    // The convolution and silu: one thread per value of q, k and v.
    uint tid = thread_index_in_threadgroup;
    if (tid < 384) {
        uint i = tid & 127;
        uint c = tid < 128 ? hk * 128 + i : tid < 256 ? KD + hk * 128 + i : 2 * KD + hv * 128 + i;
        const device T* cs = conv_state + size_t(batch) * 3 * C + c;
        T taps[4] = {cs[0], cs[C], cs[2 * C], qkv[size_t(batch) * C + c]};
        float acc = 0;
        for (int j = 0; j < 4; j++) {
            acc += static_cast<float>(taps[j]) * conv_w[c * 4 + j];
        }
        T m = static_cast<T>(acc);
        (tid < 128 ? q : tid < 256 ? k : v)[i] = m * gdn_sigmoid<T>(m);
        if (tid >= 256 || hv % (HV / HK) == 0) {
            device T* co = conv_out + size_t(batch) * 3 * C + c;
            co[0] = taps[1];
            co[C] = taps[2];
            co[2 * C] = taps[3];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""")
_sub("const device T* q_ = q", "const threadgroup T* q_ = q")
_sub("const device T* k_ = k", "const threadgroup T* k_ = k")
_sub("size_t so = (size_t(hv) * 128 + dv)", "size_t so = (size_t(batch * HV + hv) * 128 + dv)")
_sub("y[hv * 128 + i]", "y[(batch * HV + hv) * 128 + i]")
_gate = "float gate = gdn_sigmoid<float>(static_cast<float>(z[i]));"
_sub(_gate, "float zf = static_cast<float>(z[i]);\n        float gate = SILU ? zf * gdn_sigmoid<float>(zf) : gdn_sigmoid<float>(zf);")
IN, OUT = ["qkv", "z_in", "b_in", "a_in", "conv_state", "conv_w", "state_in", "A_log", "dt_bias", "norm_w", "eps_qk", "eps_y", "inv_q", "inv_k"], ["y", "conv_out", "state_out"]
KERNEL = mx.fast.metal_kernel(name="r37_gdn_token", input_names=IN, output_names=OUT, header=gd._HEADER, source=SRC)


def token(net, x, conv, state, silu, hk, hv, kernel=None):
    B, t, inv, C = x.shape[0], x.dtype, 128**-0.5, (2 * hk + hv) * 128
    return (kernel or KERNEL)(
        inputs=[net.in_proj_qkv(x), net.in_proj_z(x), net.in_proj_b(x), net.in_proj_a(x), conv, net.conv1d.weight, state, net.A_log, net.dt_bias,
                net.norm.weight, scalar(1e-6 * inv**2), scalar(net.norm.eps), scalar(inv**2, t), scalar(inv, t)],
        template=[("T", t), ("HK", hk), ("HV", hv), ("SILU", silu)], grid=(512, hv, B), threadgroup=(512, 1, 1),
        output_shapes=[(B, 1, hv * 128), (B, 3, C), (B, hv, 128, 128)], output_dtypes=[t, t, mx.float32])


def delta(net, x, conv, state):
    y, conv, state = token(net, x, conv, state, True, net.num_k_heads, net.num_v_heads)
    return net.out_proj(y), conv, state
