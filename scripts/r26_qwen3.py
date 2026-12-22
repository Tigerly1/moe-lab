"""Round 26: do the bit-exact expert kernels and compiled layers carry over to Qwen3-MoE?

Stand-in for Qwen3-30B-A3B-4bit: its first 4 layers used 12 times (48 layers), real embedding, norm and lm_head.
  compiled   each layer in two traces around the KV cache and attention; weights are inputs, one trace per kind
  experts    compiled + gate/up/SwiGLU and down/weights/sum of the 8 experts in two dispatches, stock router
  router     experts + softmax, top 8 and their normalisation in one kernel
  no trace   the kernels of router without compiled layers
Stock Qwen3 weighs and sums the experts in bf16, so the kernel does too. down has 768 inputs, which is not a multiple of
512, so MLX uses its 8-values-per-lane kernel; the fused one keeps that order.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> out.json
"""

import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3_moe import layers

sys.path.insert(0, str(Path(__file__).parent))
from r26_hyper import HEADER

ROUNDS, N, CTX = int(os.environ.get("ROUNDS", 5)), 96, int(os.environ.get("CTX", 64))

GATE_UP = mx.fast.metal_kernel(
    name="r26_q3_gate_up", input_names=["x", "inds", "gw", "gs", "gb", "uw", "us", "ub"], output_names=["h"], header=HEADER,
    source="""
    uint lane = thread_index_in_simdgroup;
    int id = threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup;
    size_t r = size_t(inds[id / N]) * N + id % N;
    float xs[16], ga = 0, ua = 0;
    for (int k = lane * 16; k < D; k += 512) {
        float sum = load4<16>(x + k, xs);
        size_t g = r * (D / 64) + k / 64;
        ga += dot4<16>((const device uint16_t*)gw + r * (D / 4) + k / 4, xs, gs[g], gb[g], sum);
        ua += dot4<16>((const device uint16_t*)uw + r * (D / 4) + k / 4, xs, us[g], ub[g], sum);
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lane == 0) {
        T g = static_cast<T>(ga), u = static_cast<T>(ua);
        T a = g * sigm(g);
        h[id] = a * u;
    }
""")
DOWN = mx.fast.metal_kernel(
    name="r26_q3_down", input_names=["h", "inds", "w", "dw", "ds", "db"], output_names=["y"], header=HEADER,
    source="""
    uint lane = thread_index_in_simdgroup;
    int row = threadgroup_position_in_grid.x * SPT + simdgroup_index_in_threadgroup;
    float xs[V];
    T total = 0;
    for (int slot = 0; slot < K; slot++) {
        size_t r = size_t(inds[slot]) * D + row;
        float acc = 0;
        for (int k = lane * V; k < N; k += 32 * V) {
            float sum = load4<V>(h + slot * N + k, xs);
            size_t g = r * (N / 64) + k / 64;
            acc += dot4<V>((const device uint16_t*)dw + r * (N / 4) + k / 4, xs, ds[g], db[g], sum);
        }
        T v = static_cast<T>(simd_sum(acc));
        T p = v * w[slot];
        total = total + p;
    }
    if (lane == 0) y[row] = total;
""")

ROUTE = mx.fast.metal_kernel(
    name="r26_q3_route", input_names=["logits"], output_names=["inds", "w"], header=HEADER,
    source="""
    // softmax_single_row in float32, rounded to T; one simdgroup, 4 values per lane, so E = 128
    uint lane = thread_index_in_simdgroup;
    float v[4], top = -INFINITY, z = 0;
    for (int i = 0; i < 4; i++) {
        v[i] = float(logits[lane * 4 + i]);
        top = max(top, v[i]);
    }
    top = simd_max(top);
    for (int i = 0; i < 4; i++) {
        v[i] = metal::fast::exp(v[i] - top);
        z += v[i];
    }
    z = 1 / simd_sum(z);
    T g[4], s[K];
    for (int i = 0; i < 4; i++) g[i] = T(v[i] * z);
    // the K largest in the order of a stable ascending sort: of equal values the larger index comes last
    for (int k = K - 1; k >= 0; k--) {
        T best = T(-1);
        int at = -1;
        for (int i = 0; i < 4; i++) if (g[i] >= best) { best = g[i]; at = lane * 4 + i; }
        T m = simd_max(best);
        int win = simd_max(best == m ? at : -1);
        if (win / 4 == int(lane)) g[win % 4] = T(-1);
        s[k] = m;
        if (lane == 0) inds[k] = win;
    }
    // MLX reduces a (1, 1, K) array in one thread, in order (a (K,) array would go four by four)
    T sum = 0;
    for (int k = 0; k < K; k++) sum = s[k] + sum;
    if (int(lane) < K) w[lane] = s[lane] / sum;
""")


def route(logits, k):
    return ROUTE(inputs=[logits], template=[("T", logits.dtype), ("K", k)], grid=(32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(k,), (k,)], output_dtypes=[mx.uint32, logits.dtype])


def experts(glu, x, inds, w, spt=(2, 4)):
    N_, D, K, t = glu.gate_proj.weight.shape[1], x.shape[-1], inds.size, x.dtype
    q = lambda l: [l.weight, l.scales, l.biases]
    h = GATE_UP(inputs=[x, inds, *q(glu.gate_proj), *q(glu.up_proj)], template=[("T", t), ("D", D), ("N", N_), ("SPT", spt[0])],
                grid=(K * N_ * 32, 1, 1), threadgroup=(32 * spt[0], 1, 1), output_shapes=[(K * N_,)], output_dtypes=[t])[0]
    return DOWN(inputs=[h, inds, w, *q(glu.down_proj)], template=[("T", t), ("D", D), ("N", N_), ("K", K), ("V", 8 if N_ % 512 else 16), ("SPT", spt[1])],
                grid=(D * 32, 1, 1), threadgroup=(32 * spt[1], 1, 1), output_shapes=[x.shape], output_dtypes=[t])[0]


stock_moe, stock_layer = layers.Qwen3MoeSparseMoeBlock.__call__, layers.Qwen3MoeDecoderLayer.__call__


def fused_moe(self, x):
    g = mx.softmax(self.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(g, kth=-self.top_k, axis=-1)[..., -self.top_k :]
    s = mx.take_along_axis(g, inds, axis=-1)
    if self.norm_topk_prob:
        s /= mx.sum(s, axis=-1, keepdims=True)
    return experts(self.switch_mlp, x, inds.flatten(), s.flatten())


def routed_moe(self, x):
    assert self.norm_topk_prob and self.num_experts == 128
    return experts(self.switch_mlp, x, *route(self.gate(x), self.top_k))


def check_route(m):
    """Real and random logits, many of them equal, against softmax, argpartition, take and divide."""
    bad = [0, 0]
    for s in range(200):
        key = mx.random.key(s)
        x = mx.random.normal((1, 1, 2048), key=key).astype(mx.bfloat16)
        for l in (m.layers[s % 4].mlp.gate(x), 3 * mx.random.normal((1, 1, 128), key=key), mx.random.randint(0, 3, (1, 1, 128), key=key), mx.zeros((1, 1, 128))):
            l = l.astype(mx.bfloat16)
            g = mx.softmax(l, axis=-1, precise=True)
            i = mx.argpartition(g, kth=-8, axis=-1)[..., -8:]
            w = mx.take_along_axis(g, i, axis=-1)
            w /= mx.sum(w, axis=-1, keepdims=True)
            a, b = route(l, 8)
            assert b.dtype == w.dtype
            bad = [bad[0] + (a != i.flatten()).sum().item(), bad[1] + (b != w.flatten()).sum().item()]
    print(f"router, 800 cases x 8: experts that differ {bad[0]}, weights that differ {bad[1]}")


def pre(l, x, offset):
    a, h = l.self_attn, l.input_layernorm(x)
    q = a.q_norm(a.q_proj(h).reshape(1, 1, a.n_heads, -1)).transpose(0, 2, 1, 3)
    k = a.k_norm(a.k_proj(h).reshape(1, 1, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    return a.rope(q, offset=offset), a.rope(k, offset=offset), a.v_proj(h).reshape(1, 1, a.n_kv_heads, -1).transpose(0, 2, 1, 3)


def post(l, x, out, moe):
    h = x + l.self_attn.o_proj(out.transpose(0, 2, 1, 3).reshape(1, 1, -1))
    return h + moe(l.mlp, l.post_attention_layernorm(h))


class Compiled:
    def __init__(self, moe):
        self.moe, self.fns, self.params = moe, {}, {}

    def call(self, fn, l, *a):
        if fn not in self.fns:
            names = [k for k, _ in tree_flatten(l.parameters())]

            def traced(params, *a):
                old = l.parameters()
                l.update(tree_unflatten(list(zip(names, params))))
                out = fn(l, *a) if fn is pre else fn(l, *a, self.moe)
                l.update(old)
                return out

            self.fns[fn] = mx.compile(traced)
        if id(l) not in self.params:
            self.params[id(l)] = [v for _, v in tree_flatten(l.parameters())]
        return self.fns[fn](self.params[id(l)], *a)

    def layer(self):
        def call(l, x, mask=None, cache=None):
            if x.shape[:2] != (1, 1) or cache is None:
                return stock_layer(l, x, mask, cache)
            q, k, v = self.call(pre, l, x, mx.array(cache.offset))
            k, v = cache.update_and_fetch(k, v)
            return self.call(post, l, x, scaled_dot_product_attention(q, k, v, cache=cache, scale=l.self_attn.scale, mask=mask))

        return call


def plain(moe):
    """The fused MoE block in the stock layer, without compiled layers."""
    def call(l, x, mask=None, cache=None):
        if x.shape[:2] != (1, 1) or cache is None:
            return stock_layer(l, x, mask, cache)
        h = x + l.self_attn(l.input_layernorm(x), mask, cache)
        return h + moe(l.mlp, l.post_attention_layernorm(h))

    return call


def main():
    mx.set_cache_limit(256 << 20)
    path = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots/*"))[0]
    m, tok = mlx_lm.load(path, lazy=True)
    m.model.layers = m.model.layers[:4] * 12
    mx.eval(m.parameters())
    ids = mx.array((tok.encode(Path(__file__).read_text()) * 9)[:CTX])
    arms = {"stock": stock_layer, "compiled": Compiled(stock_moe).layer(), "experts": Compiled(fused_moe).layer(), "router": Compiled(routed_moe).layer(), "no trace": plain(routed_moe)}
    check_route(m)

    bad = {}
    for l in m.layers[:4]:
        for s in range(8):
            x = ((0.1, 1.0, 1.0, 3.0)[s % 4] * mx.random.normal((1, 1, 2048), key=mx.random.key(s))).astype(mx.bfloat16)
            a, b = stock_moe(l.mlp, x), fused_moe(l.mlp, x)
            assert a.dtype == b.dtype and not mx.isnan(b).any().item()
            bad["block"] = bad.get("block", 0) + (a != b).sum().item()
    print(f"MoE block, values that differ in 32 cases x 2048: {bad['block']}")
    ref = None
    for name, call in arms.items():
        layers.Qwen3MoeDecoderLayer.__call__ = call
        cache = make_prompt_cache(m)
        mx.eval(m(ids[None, :-24], cache=cache))
        out = mx.concatenate([m(ids[None, i : i + 1], cache=cache)[0] for i in range(CTX - 24, CTX)]).astype(mx.float32)
        mx.eval(out)
        ref = out if ref is None else ref
        print(f"logits of 24 single-token steps, {name}: bit-identical {mx.array_equal(out, ref).item()}")

    def run(call):
        layers.Qwen3MoeDecoderLayer.__call__ = call
        c0 = k = 0
        for _ in generate_step(ids, m, max_tokens=N):
            if k == 0:
                t0, c0 = time.perf_counter(), time.thread_time()
            k += 1
        return (time.perf_counter() - t0) / (k - 1) * 1e3, (time.thread_time() - c0) / (k - 1) * 1e3

    ms = {a: [] for a in arms}
    with wired_limit(m, [generation_stream]):
        for r in range(ROUNDS + 1):
            for a in list(arms)[:: 1 if r % 2 else -1]:
                t = run(arms[a])
                if r:
                    ms[a].append(t)
    for a, v in ms.items():
        t = [x[0] for x in v]
        print(f"{a:10s}{statistics.median(t):7.2f} ms ({min(t):.2f} to {max(t):.2f})  same-round {statistics.median(s[0] / x for s, x in zip(ms['stock'], t)):.3f}x  main-thread CPU {statistics.median(x[1] for x in v):.2f} ms")
    json.dump({"mlx": mx.__version__, "context": CTX, "ms_cpu": ms}, open(sys.argv[1], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
