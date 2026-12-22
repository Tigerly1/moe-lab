"""Round 31: the bit-exact kernels carried over to Qwen3.5 / Qwen3.6 MoE (model type qwen3_5_moe), one token, one chat.

What differs from Qwen4 (r26): no hyper-connections, silu instead of sigmoid in the gated norm, an 8-bit router and
shared gate, the softmax before the top 8, expert weights in bf16 divided by their sum, sums of experts in bf16.
A block's output is not added at once: (h, r) goes on and the next add_norm adds it. Per linear layer 9 dispatches.
Stock code runs for everything that supported() or fits() refuses. Written for MLX 0.33.0.
"""

import mlx.core as mx
import r26_delta as gd
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.kernels.common import scalar
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models.qwen3_5 import model as qwen35
from r26_hyper import HEADER

stock_model = qwen35.Qwen3_5TextModel.__call__


def _kernel(name, inputs, outputs, source, header=HEADER):
    return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source, header=header)


# h + x and the RMS norm of the sum: rms_single_row of MLX, 4 values per thread, D / 4 threads.
ADD_NORM_SRC = """
    threadgroup float inv[1];
    threadgroup float sums[32];
    uint i0 = thread_position_in_threadgroup.x * 4;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    float v[4];
    float acc = 0;
    for (int i = 0; i < 4; i++) {
        T n = h[i0 + i] + x[i0 + i];
        h2[i0 + i] = n;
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
        normed[i0 + i] = n * w[i0 + i];
    }
"""

# Softmax of 256 logits (two simdgroups of 4 values per lane in MLX: two partial sums), rounded to T; the K largest in
# the order of a stable ascending sort (of equal values the larger index comes last); divided by their sum.
ROUTE_SRC = """
    uint lane = thread_index_in_simdgroup;
    constexpr int R = E / 32;
    float v[R], top = -INFINITY, part[R / 4];
    for (int i = 0; i < R; i++) {
        v[i] = float(logits[(i / 4) * 128 + lane * 4 + i % 4]);
        top = max(top, v[i]);
    }
    top = simd_max(top);
    float z = 0;
    for (int s = 0; s < R / 4; s++) {
        part[s] = 0;
        for (int i = 0; i < 4; i++) {
            v[s * 4 + i] = metal::fast::exp(v[s * 4 + i] - top);
            part[s] += v[s * 4 + i];
        }
        z += simd_sum(part[s]);
    }
    z = 1 / z;
    T g[R], s[K];
    for (int i = 0; i < R; i++) g[i] = T(v[i] * z);
    for (int k = K - 1; k >= 0; k--) {
        T best = T(-1);
        int at = -1;
        for (int i = 0; i < R; i++) if (g[i] >= best) { best = g[i]; at = (i / 4) * 128 + lane * 4 + i % 4; }
        T m = simd_max(best);
        int win = simd_max(best == m ? at : -1);
        if ((win % 128) / 4 == int(lane)) g[(win / 128) * 4 + win % 4] = T(-1);
        s[k] = m;
        if (lane == 0) inds[k] = win;
    }
    T sum = 0;
    for (int k = 0; k < K; k++) sum = s[k] + sum;
    if (int(lane) < K) w[lane] = s[lane] / sum;
"""

# Slot K is the shared expert; the group after it is the 8-bit row of the shared gate (8 values per lane, 256 a step).
GATE_UP_SRC = """
    constexpr int TPE = (N + SPT - 1) / SPT, NG = D / 64, NW = D / 4;
    uint lane = thread_index_in_simdgroup;
    int slot = threadgroup_position_in_grid.x / TPE;
    int row = (threadgroup_position_in_grid.x % TPE) * SPT + simdgroup_index_in_threadgroup;
    if (slot > K) {
        if (row > 0) return;
        float acc = 0;
        for (int k = lane * 8; k < D; k += 256) {
            float sum = 0, a = 0;
            for (int i = 0; i < 8; i++) sum += x[k + i];
            for (int i = 0; i < 8; i++) a += float(x[k + i]) * ((const device uint8_t*)kw)[k + i];
            acc += ks[k / 64] * a + sum * kb[k / 64];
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
    float xs[16], ga = 0, ua = 0;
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
"""

DOWN_SRC = """
    constexpr int NG = N / 64, NW = N / 4;
    uint lane = thread_index_in_simdgroup;
    int row = threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup;
    float xs[16];
    T total = 0;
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
        T v = static_cast<T>(simd_sum(acc));
        T p = v * (shared ? sg[0] : w[slot]);
        total = total + p;
    }
    if (lane == 0) y[row] = total;
"""

_old = "float gate = gdn_sigmoid<float>(static_cast<float>(z[i]));"
assert gd._STEP_SOURCE.count(_old) == 1
STEP_SRC = gd._STEP_SOURCE.replace(_old, "float zf = static_cast<float>(z[i]);\n        float gate = zf * gdn_sigmoid<float>(zf);")

ADD_NORM = _kernel("r31_add_norm", ["h", "x", "w", "eps"], ["h2", "normed"], ADD_NORM_SRC)
ROUTE = _kernel("r31_route", ["logits"], ["inds", "w"], ROUTE_SRC)
GATE_UP = _kernel("r31_gate_up", ["x", "inds", "gw", "gs", "gb", "uw", "us", "ub", "hgw", "hgs", "hgb", "huw", "hus", "hub", "kw", "ks", "kb"], ["h", "sg"], GATE_UP_SRC)
DOWN = _kernel("r31_down", ["h", "inds", "w", "sg", "dw", "ds", "db", "hdw", "hds", "hdb"], ["y"], DOWN_SRC)
STEP = _kernel("r31_gdn_step", ["p", "state_in", "A_log", "dt_bias", "norm_w", "eps_qk", "eps_y", "inv_q", "inv_k"], ["y", "state_out"], STEP_SRC, gd._HEADER)


def add_norm(h, x, norm):
    d, t = h.shape[-1], h.dtype
    return ADD_NORM(inputs=[h, x, norm.weight, norm.eps], template=[("T", t), ("D", d)], grid=(d // 4, 1, 1), threadgroup=(d // 4, 1, 1),
                    output_shapes=[h.shape, h.shape], output_dtypes=[t, t])


def route(logits, k):
    t = logits.dtype
    return ROUTE(inputs=[logits], template=[("T", t), ("E", logits.shape[-1]), ("K", k)], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                 output_shapes=[(k,), (k,)], output_dtypes=[mx.uint32, t])


def gate_up(block, x, inds, spt=2):
    """The hidden values of the K experts and of the shared expert, and the shared expert's gate."""
    glu, sh, t, D, K = block.switch_mlp, block.shared_expert, x.dtype, x.shape[-1], block.top_k
    N, q = glu.gate_proj.weight.shape[1], lambda l: [l.weight, l.scales, l.biases]
    return GATE_UP(inputs=[x, inds, *q(glu.gate_proj), *q(glu.up_proj), *q(sh.gate_proj), *q(sh.up_proj), *q(block.shared_expert_gate)],
                   template=[("T", t), ("D", D), ("N", N), ("K", K), ("SPT", spt)],
                   grid=(((K + 1) * (N // spt) + 1) * 32 * spt, 1, 1), threadgroup=(32 * spt, 1, 1),
                   output_shapes=[((K + 1) * N,), (1,)], output_dtypes=[t, t])


def moe(block, x, spt=(2, 4)):
    d, sd, t, D = block.switch_mlp.down_proj, block.shared_expert.down_proj, x.dtype, x.shape[-1]
    inds, w = route(block.gate(x), block.top_k)
    h, sg = gate_up(block, x, inds, spt[0])
    return DOWN(inputs=[h, inds, w, sg, d.weight, d.scales, d.biases, sd.weight, sd.scales, sd.biases],
                template=[("T", t), ("D", D), ("N", h.size // (block.top_k + 1)), ("K", block.top_k), ("SPT", spt[1])],
                grid=(D * 32, 1, 1), threadgroup=(32 * spt[1], 1, 1), output_shapes=[x.shape], output_dtypes=[t])[0]


def delta(net, x, conv, state):
    """GatedDeltaNet for one token: the output and both states."""
    hk, hv, t, inv = net.num_k_heads, net.num_v_heads, x.dtype, 128**-0.5
    kd, vd = hk * 128, hv * 128
    c, rows = 2 * kd + vd, 2 * kd + 2 * vd + 2 * hv
    ws = [a for l in (net.in_proj_qkv, net.in_proj_z, net.in_proj_b, net.in_proj_a) for a in (l.weight, l.scales, l.biases)]
    p, conv = gd._in_kernel(inputs=[x, conv, net.conv1d.weight, *ws], template=[("T", t), ("D", x.shape[-1]), ("C", c), ("V", vd), ("HV", hv)],
                            grid=(rows // 8 * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(rows,), (1, 3, c)], output_dtypes=[t, t])
    y, state = STEP(inputs=[p, state, net.A_log, net.dt_bias, net.norm.weight, scalar(1e-6 * inv**2), scalar(net.norm.eps), scalar(inv**2, t), scalar(inv, t)],
                    template=[("T", t), ("HK", hk), ("HV", hv)], grid=(512, hv, 1), threadgroup=(512, 1, 1),
                    output_shapes=[(1, 1, vd), (1, hv, 128, 128)], output_dtypes=[t, mx.float32])
    return net.out_proj(y), conv, state


def _linear(l, h, r, conv, state, moe=moe):
    h, x = add_norm(h, r, l.input_layernorm)
    r, conv, state = delta(l.linear_attn, x, conv, state)
    h, x = add_norm(h, r, l.post_attention_layernorm)
    return h, moe(l.mlp, x), conv, state


def _pre(l, h, r, offset):
    a = l.self_attn
    h, x = add_norm(h, r, l.input_layernorm)
    q, gate = mx.split(a.q_proj(x).reshape(1, 1, a.num_attention_heads, -1), 2, axis=-1)
    q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=offset)
    k = a.rope(a.k_norm(a.k_proj(x).reshape(1, 1, a.num_key_value_heads, -1)).transpose(0, 2, 1, 3), offset=offset)
    return h, q, k, a.v_proj(x).reshape(1, 1, a.num_key_value_heads, -1).transpose(0, 2, 1, 3), gate


def _post(l, h, out, gate, moe=moe):
    r = l.self_attn.o_proj(out.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate.reshape(1, 1, -1)))
    h, x = add_norm(h, r, l.post_attention_layernorm)
    return h, moe(l.mlp, x)


def supported(model):
    def q(l, bits=4):
        return getattr(l, "mode", None) == "affine" and (l.bits, l.group_size) == (bits, 64) and "bias" not in l and l.scales.dtype == mx.bfloat16

    for l in {id(l): l for l in model.layers}.values():
        m = l.mlp
        if not hasattr(m, "switch_mlp") or not (q(m.gate, 8) and q(m.shared_expert_gate, 8)) or not m.norm_topk_prob or m.num_experts != 256:
            return False
        qs = [m.switch_mlp.gate_proj, m.switch_mlp.up_proj, m.switch_mlp.down_proj, m.shared_expert.gate_proj, m.shared_expert.up_proj, m.shared_expert.down_proj]
        if l.is_linear:
            n = l.linear_attn
            qs += [n.in_proj_qkv, n.in_proj_z, n.in_proj_b, n.in_proj_a]
            if (n.head_k_dim, n.head_v_dim, n.conv_kernel_size) != (128, 128, 4):
                return False
        ex = m.switch_mlp.gate_proj.weight.shape
        if not all(map(q, qs)) or ex[1] % 512 or ex[1] != m.shared_expert.gate_proj.weight.shape[0] or m.gate.scales.shape[1] % 8:
            return False
    return True


class Step:
    """One trace per kind of layer; the parameters are inputs. Make a new Step after changing weights."""

    parts = (_linear, _pre, _post)

    def __init__(self):
        self.fns, self.params, self.ok = {}, {}, {}

    def fits(self, model, ids, cache):
        if id(model) not in self.ok:
            self.ok[id(model)] = supported(model)
        return self.ok[id(model)] and ids.shape == (1, 1) and cache is not None and all(
            not l.is_linear or (c[0] is not None and c[1] is not None and c.lengths is None and getattr(c, "left_padding", None) is None)
            for l, c in zip(model.layers, cache))

    def call(self, fn, l, *args):
        if fn not in self.fns:
            names = [k for k, _ in tree_flatten(l.parameters())]

            def traced(params, *args):
                old = l.parameters()
                l.update(tree_unflatten(list(zip(names, params))))
                out = fn(l, *args)
                l.update(old)
                return out

            self.fns[fn] = mx.compile(traced)
        if id(l) not in self.params:
            self.params[id(l)] = [v for _, v in tree_flatten(l.parameters())]
        return self.fns[fn](self.params[id(l)], *args)

    def __call__(self, model, ids, cache=None, input_embeddings=None):
        if input_embeddings is not None or model.pipeline_size > 1 or not self.fits(model, ids, cache):
            return stock_model(model, ids, cache, input_embeddings)
        h = model.embed_tokens(ids)
        r = -mx.zeros_like(h)  # h + (-0) has the bits of h
        for l, c in zip(model.layers, cache, strict=True):
            if l.is_linear:
                h, r, c[0], c[1] = self.call(self.parts[0], l, h, r, c[0], c[1])
                c.advance(1)
            else:
                h, q, k, v, gate = self.call(self.parts[1], l, h, r, mx.array(c.offset))
                k, v = c.update_and_fetch(k, v)
                h, r = self.call(self.parts[2], l, h, scaled_dot_product_attention(q, k, v, cache=c, scale=l.self_attn.scale, mask=None), gate)
        return model.norm(h + r)
