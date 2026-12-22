"""Round 32: the Qwen3.6 kernels of round 31 with a 4-bit code instead of the 16-bit scale of each group of 64 weights.

mx.quantize stores scale = bf16(bias / q) with a small whole q (r31_scales.py), so the kernels read bias and a 4-bit
code and take the scale from a table of 15 reciprocals. add_codes() finds the codes with the arithmetic of the kernels
and compares the raw bits; a group that does not fit gets code 0 and the kernel reads its stored scale. The weights are
therefore the same for any checkpoint. The codes are parameters of the layers; stock code does not look at them.
"""

import mlx.core as mx
import r26_delta as gd
import r31_qwen36 as k
from mlx_lm.kernels.common import scalar
from r31_addressing import CODED as QMV, REC, codes

SCALE = REC.replace(k.HEADER, "") + """
// word: the codes of 8 groups; shift: 4 * the group
template <typename T>
inline T scale_or(uint word, uint shift, T bias, const device T* stored) {
    uint q = (word >> shift) & 15;
    return q ? scale_of<T>(bias, q) : *stored;
}
"""


def _swap(src, *pairs):
    for a, b in pairs:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return src


IN_SRC = _swap(
    gd._IN_SOURCE,
    ("    int r0 = row0;\n", "    int r0 = row0;\n    const device uint* cd = qc;\n"),
    ("w = aw; sc = as_; bi = ab;", "w = aw; sc = as_; bi = ab; cd = ac;"),
    ("w = bw; sc = bs; bi = bb;", "w = bw; sc = bs; bi = bb; cd = bc;"),
    ("w = zw; sc = zs; bi = zb;", "w = zw; sc = zs; bi = zb; cd = zc;"),
    ("    const device T* xp = x + lane * 16;\n", "    const device T* xp = x + lane * 16;\n    cd += r0 * (D / 512);\n"),
    ("            float s = sc[i * (D / 64)];\n            float b = bi[i * (D / 64)];\n",
     "            float b = bi[i * (D / 64)];\n            float s = scale_or<T>(cd[i * (D / 512)], lane & 28, bi[i * (D / 64)], sc + i * (D / 64));\n"),
    ("        xp += 512;\n", "        xp += 512;\n        cd += 1;\n"),
)
GATE_UP_SRC = _swap(
    k.GATE_UP_SRC,
    ("    float xs[16], ga = 0, ua = 0;\n", "    const device uint* gcd = (shared ? hgc : gc) + r * (D / 512);\n    const device uint* ucd = (shared ? huc : uc) + r * (D / 512);\n    float xs[16], ga = 0, ua = 0;\n"),
    ("gsc[g], gbi[g], sum", "scale_or<T>(gcd[k / 512], lane & 28, gbi[g], gsc + g), gbi[g], sum"),
    ("usc[g], ubi[g], sum", "scale_or<T>(ucd[k / 512], lane & 28, ubi[g], usc + g), ubi[g], sum"),
)
DOWN_SRC = _swap(
    k.DOWN_SRC,
    ("        float acc = 0;\n", "        const device uint* cd = (shared ? hdc : dc) + r * (N / 512);\n        float acc = 0;\n"),
    ("sc[k / 64], bi[k / 64], sum", "scale_or<T>(cd[k / 512], lane & 28, bi[k / 64], sc + k / 64), bi[k / 64], sum"),
)
IN = k._kernel("r32_in", ["x", "conv_state", "conv_w", "qw", "qs", "qb", "zw", "zs", "zb", "bw", "bs", "bb", "aw", "as_", "ab", "qc", "zc", "bc", "ac"], ["p", "conv_out"], IN_SRC, gd._HEADER + SCALE)
GATE_UP = k._kernel("r32_gate_up", ["x", "inds", "gw", "gs", "gb", "uw", "us", "ub", "hgw", "hgs", "hgb", "huw", "hus", "hub", "kw", "ks", "kb", "gc", "uc", "hgc", "huc"], ["h", "sg"], GATE_UP_SRC, k.HEADER + SCALE)
DOWN = k._kernel("r32_down", ["h", "inds", "w", "sg", "dw", "ds", "db", "hdw", "hds", "hdb", "dc", "hdc"], ["y"], DOWN_SRC, k.HEADER + SCALE)

_q = lambda l: [l.weight, l.scales, l.biases]


def add_codes(model):
    """model: the whole Model (lm_head too). Returns the share of groups that keep their stored scale."""
    kept = total = 0
    for _, l in model.named_modules():
        if getattr(l, "bits", None) == 4 and getattr(l, "mode", "affine") == "affine" and l.group_size == 64 and "scales" in l and l.scales.shape[-1] % 8 == 0 and l is not model.model.language_model.embed_tokens:
            if "codes" not in l:
                l.codes = codes(l)
            kept += sum(((l.codes >> (4 * j)) & 15 == 0).sum().item() for j in range(8))
            total += l.scales.size
    return kept / total


def qmv(l, x):
    m, n = l.weight.shape[0], x.shape[-1]
    return QMV(inputs=[x, *_q(l), l.codes], template=[("T", x.dtype), ("K", n)], grid=(m // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
               output_shapes=[(*x.shape[:-1], m)], output_dtypes=[x.dtype])[0]


def moe(block, x):
    glu, sh, t, D, K = block.switch_mlp, block.shared_expert, x.dtype, x.shape[-1], block.top_k
    N, d, sd = glu.gate_proj.weight.shape[1], glu.down_proj, sh.down_proj
    inds, w = k.route(block.gate(x), K)
    h, sg = GATE_UP(inputs=[x, inds, *_q(glu.gate_proj), *_q(glu.up_proj), *_q(sh.gate_proj), *_q(sh.up_proj), *_q(block.shared_expert_gate),
                            glu.gate_proj.codes, glu.up_proj.codes, sh.gate_proj.codes, sh.up_proj.codes],
                    template=[("T", t), ("D", D), ("N", N), ("K", K), ("SPT", 2)], grid=(((K + 1) * (N // 2) + 1) * 64, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[((K + 1) * N,), (1,)], output_dtypes=[t, t])
    return DOWN(inputs=[h, inds, w, sg, *_q(d), *_q(sd), d.codes, sd.codes], template=[("T", t), ("D", D), ("N", N), ("K", K), ("SPT", 4)],
                grid=(D * 32, 1, 1), threadgroup=(128, 1, 1), output_shapes=[x.shape], output_dtypes=[t])[0]


def delta(net, x, conv, state):
    hk, hv, t, inv = net.num_k_heads, net.num_v_heads, x.dtype, 128**-0.5
    kd, vd = hk * 128, hv * 128
    c, rows, ps = 2 * kd + vd, 2 * kd + 2 * vd + 2 * hv, (net.in_proj_qkv, net.in_proj_z, net.in_proj_b, net.in_proj_a)
    p, conv = IN(inputs=[x, conv, net.conv1d.weight, *(a for l in ps for a in _q(l)), *(l.codes for l in ps)],
                 template=[("T", t), ("D", x.shape[-1]), ("C", c), ("V", vd), ("HV", hv)],
                 grid=(rows // 8 * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(rows,), (1, 3, c)], output_dtypes=[t, t])
    y, state = k.STEP(inputs=[p, state, net.A_log, net.dt_bias, net.norm.weight, scalar(1e-6 * inv**2), scalar(net.norm.eps), scalar(inv**2, t), scalar(inv, t)],
                      template=[("T", t), ("HK", hk), ("HV", hv)], grid=(512, hv, 1), threadgroup=(512, 1, 1),
                      output_shapes=[(1, 1, vd), (1, hv, 128, 128)], output_dtypes=[t, mx.float32])
    return qmv(net.out_proj, y), conv, state


def _linear(l, h, r, conv, state):
    h, x = k.add_norm(h, r, l.input_layernorm)
    r, conv, state = delta(l.linear_attn, x, conv, state)
    h, x = k.add_norm(h, r, l.post_attention_layernorm)
    return h, moe(l.mlp, x), conv, state


def _pre(l, h, r, offset):
    a = l.self_attn
    h, x = k.add_norm(h, r, l.input_layernorm)
    q, gate = mx.split(qmv(a.q_proj, x).reshape(1, 1, a.num_attention_heads, -1), 2, axis=-1)
    q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=offset)
    key = a.rope(a.k_norm(qmv(a.k_proj, x).reshape(1, 1, a.num_key_value_heads, -1)).transpose(0, 2, 1, 3), offset=offset)
    return h, q, key, qmv(a.v_proj, x).reshape(1, 1, a.num_key_value_heads, -1).transpose(0, 2, 1, 3), gate


def _post(l, h, out, gate):
    r = qmv(l.self_attn.o_proj, out.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate.reshape(1, 1, -1)))
    h, x = k.add_norm(h, r, l.post_attention_layernorm)
    return h, moe(l.mlp, x)


class Step(k.Step):
    parts = (_linear, _pre, _post)
