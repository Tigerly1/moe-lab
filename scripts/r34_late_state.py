"""Round 34: the linear attention writes its 2 MB state every EVERY-th token instead of every token. Same bits.

A token changes the state of a head by state = state * g + k * delta. The step kernel gives out k, delta and g (20 KB)
instead of the new state; the next tokens read the old state and repeat the missing updates in registers, in the same
order and rounding. The layers write in turns. Between writes cache[1] is old and c.late holds the missing updates;
flush() brings a cache up to date, and must run before other code reads it. Built on the Qwen3.6 kernels of r31 and r33.
"""

import os
from functools import partial

import mlx.core as mx
import r26_delta as gd
import r31_qwen36 as k
import r33_overlap
from mlx_lm.kernels.common import scalar

EVERY = int(os.environ.get("EVERY", 4))  # at most 6: a Metal kernel takes 31 buffers
_load = "    for (int i = 0; i < 32; i++) {\n        state[i] = state_in[so + i];\n    }\n"
_store = "    for (int i = 0; i < 32; i++) {\n        state_out[so + i] = state[i];\n    }\n"
_delta = "    float delta = (static_cast<float>(v[dv]) - kv_mem) * beta;\n"
assert all(k.STEP_SRC.count(s) == 1 for s in (_load, _store, _delta))


def _replay(n):
    return _load + "".join(f"""
    {{
        float dj = d{j}[hv * 128 + dv], gj = g{j}[hv];
        const device T* kj = k{j} + hk * 128 + lr * 32;
        for (int i = 0; i < 32; i++) state[i] = fma(static_cast<float>(kj[i]), dj, state[i] * gj);
    }}
""" for j in range(n))


_give = _delta + """
    if (lr == 0) d_out[hv * 128 + dv] = delta;
    if (sg == 0 && lane == 0) g_out[hv] = gt;
    if (sg == 0 && lane < 4 && hv % (HV / HK) == 0) {
        for (int i = 0; i < 32; i++) k_out[hk * 128 + lr * 32 + i] = inv_k * static_cast<T>(static_cast<float>(k_[i]) * kr);
    }
"""
_in = ["p", "state_in", "A_log", "dt_bias", "norm_w", "eps_qk", "eps_y", "inv_q", "inv_k"]
_late = lambda n: [f"{a}{j}" for j in range(n) for a in "kdg"]


def kernels(src, tag=""):
    """For 0 to EVERY - 1 missing updates: the step that gives out its update, and the step that writes the state."""
    return ([k._kernel(f"r34{tag}_stay_{n}", _in + _late(n), ["y", "k_out", "d_out", "g_out"], src.replace(_load, _replay(n)).replace(_store, "").replace(_delta, _give), gd._HEADER) for n in range(EVERY)],
            [k._kernel(f"r34{tag}_write_{n}", _in + _late(n), ["y", "state_out"], src.replace(_load, _replay(n)), gd._HEADER) for n in range(EVERY)])


STAY, WRITE = kernels(k.STEP_SRC)
FLUSH = [k._kernel(f"r34_flush_{n}", ["state_in"] + _late(n), ["state_out"], """
    uint hv = threadgroup_position_in_grid.y, hk = hv / (HV / HK);
    uint lane = thread_index_in_simdgroup, lr = lane & 3, dv = simdgroup_index_in_threadgroup * 8 + lane / 4;
    size_t so = (size_t(hv) * 128 + dv) * 128 + lr * 32;
    float state[32];
""" + _replay(n) + _store, gd._HEADER) for n in range(EVERY)]


def delta(net, x, conv, state, late, write, stay=None, wrt=None):
    hk = net.in_proj_qkv.weight.shape[0] // 128
    hv = net.in_proj_a.weight.shape[0]
    hk, t, inv, n = (hk - hv) // 2, x.dtype, 128**-0.5, len(late) // 3
    kd, vd = hk * 128, hv * 128
    c, rows = 2 * kd + vd, 2 * kd + 2 * vd + 2 * hv
    ws = [a for l in (net.in_proj_qkv, net.in_proj_z, net.in_proj_b, net.in_proj_a) for a in (l.weight, l.scales, l.biases)]
    p, conv = gd._in_kernel(inputs=[x, conv, net.conv1d.weight, *ws], template=[("T", t), ("D", x.shape[-1]), ("C", c), ("V", vd), ("HV", hv)],
                            grid=(rows // 8 * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(rows,), (1, 3, c)], output_dtypes=[t, t])
    y, *new = ((wrt or WRITE) if write else (stay or STAY))[n](
        inputs=[p, state, net.A_log, net.dt_bias, net.norm.weight, scalar(1e-6 * inv**2), scalar(net.norm.eps), scalar(inv**2, t), scalar(inv, t), *late],
        template=[("T", t), ("HK", hk), ("HV", hv)], grid=(512, hv, 1), threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, vd)] + ([(1, hv, 128, 128)] if write else [(kd,), (vd,), (hv,)]), output_dtypes=[t] + ([mx.float32] if write else [t, mx.float32, mx.float32]))
    return net.out_proj(y), conv, new


def _linear(l, h, r, conv, state, *late, write):
    h, x = k.add_norm(h, r, l.input_layernorm)
    r, conv, new = delta(l.linear_attn, x, conv, state, late, write)
    h, x = k.add_norm(h, r, l.post_attention_layernorm)
    return h, r33_overlap.moe(l.mlp, x), conv, *new


def flush(cache):
    for c in cache:
        late = getattr(c, "late", None)
        if late:
            hv, t = c[1].shape[1], late[0].dtype
            c[1] = FLUSH[len(late) // 3](inputs=[c[1], *late], template=[("T", t), ("HK", late[0].size // 128), ("HV", hv)], grid=(512, hv, 1),
                                         threadgroup=(512, 1, 1), output_shapes=[c[1].shape], output_dtypes=[mx.float32])[0]
            c.late = []


class Step(r33_overlap.Step):
    def __init__(self):
        super().__init__()
        self.linear = {w: partial(_linear, write=w) for w in (False, True)}
        self.turn = 0

    def __call__(self, model, ids, cache=None, input_embeddings=None):
        if input_embeddings is not None or model.pipeline_size > 1 or not self.fits(model, ids, cache):
            flush(cache or [])
            return k.stock_model(model, ids, cache, input_embeddings)
        h = model.embed_tokens(ids)
        r = -mx.zeros_like(h)
        self.turn += 1
        for i, (l, c) in enumerate(zip(model.layers, cache, strict=True)):
            if l.is_linear:
                late = getattr(c, "late", [])
                write = (self.turn + i) % EVERY == 0 or len(late) == 3 * (EVERY - 1)
                h, r, c[0], *new = self.call(self.linear[write], l, h, r, c[0], c[1], *late)
                if write:
                    c[1], c.late = new[0], []
                else:
                    c.late = late + new
                c.advance(1)
            else:
                h, q, key, v, gate = self.call(self.parts[1], l, h, r, mx.array(c.offset))
                key, v = c.update_and_fetch(key, v)
                h, r = self.call(self.parts[2], l, h, k.scaled_dot_product_attention(q, key, v, cache=c, scale=l.self_attn.scale, mask=None), gate)
        return model.norm(h + r)
