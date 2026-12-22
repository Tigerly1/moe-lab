"""Round 33 on Qwen4: the shared expert overlaps the router, and the router reads its bf16 weights as they are stored.

mlx-lm casts the router weights to float32, for every layer and token. Round 26 cast them once and then read 2 MB per
layer. Here the kernel reads the 1 MB of bf16 and widens each value itself, which is exact, and then adds in the order of
MLX's gemv for 256 x 2048 (4 rows per simdgroup, 4 values per lane, halving sum over the lanes). Four launches as in
r33_overlap.py; the sums of the experts stay in float32 as in r26_moe.py.
"""

import mlx.core as mx
import r26_moe
import r33_overlap as o
from r31_qwen36 import HEADER, _kernel

FIRST_SRC = """
    uint lane = thread_index_in_simdgroup;
    int id = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    if (id < E / 4) {
        float res[4] = {0};
        for (int k = lane * 4; k < D; k += 128) {
            float v[4];
            for (int i = 0; i < 4; i++) v[i] = float(x[k + i]);
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 4; i++) res[j] += float(rw[(id * 4 + j) * D + k + i]) * v[i];
            }
        }
        for (int j = 0; j < 4; j++) {
            for (ushort n = 16; n >= 1; n >>= 1) res[j] += simd_shuffle_down(res[j], n);
            if (lane == 0) logits[id * 4 + j] = res[j];
        }
        return;
    }
    id -= E / 4;
    if (id > N) return;
    if (id == N) {
        float xs[16], acc = 0;
        for (int k = lane * 16; k < D; k += 512) {
            float sum = load4<16>(x + k, xs);
            acc += dot4<16>((const device uint16_t*)kw + k / 4, xs, ks[k / 64], kb[k / 64], sum);
        }
        acc = simd_sum(acc);
        if (lane == 0) sg[0] = sigm(static_cast<T>(acc));
        return;
    }
    size_t r = id;
""" + o.ROWS4
SECOND_SRC = o.SECOND_SRC.replace(o.k.ROUTE_SRC, r26_moe.ROUTE_SRC)
assert SECOND_SRC != o.SECOND_SRC
LAST_SRC = """
    uint lane = thread_index_in_simdgroup;
    int row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    float xs[16], p[K];
    for (int slot = 0; slot < K; slot++) {
        size_t r = size_t(inds[slot]) * D + row;
        float acc = 0;
        for (int k = lane * 16; k < N; k += 512) {
            float sum = load4<16>(h + slot * N + k, xs);
            acc += dot4<16>((const device uint16_t*)dw + r * (N / 4) + k / 4, xs, ds[r * (N / 64) + k / 64], db[r * (N / 64) + k / 64], sum);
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
        T s = sg[0] * shared[row];
        y[row] = static_cast<T>(total) + s;
    }
"""
FIRST = _kernel("r33_q4_first", ["x", "rw", "gw", "gs", "gb", "uw", "us", "ub", "kw", "ks", "kb"], ["logits", "h", "sg"], FIRST_SRC)
SECOND = _kernel("r33_q4_second", ["logits", "h", "dw", "ds", "db"], ["inds", "weights", "shared"], SECOND_SRC)
LAST = _kernel("r33_q4_last", ["h", "inds", "weights", "shared", "sg", "dw", "ds", "db"], ["y"], LAST_SRC)
_q = o._q


def block(b, x):
    """SparseMoeBlock.__call__ of qwen4_exp for one token; the router weights stay in bf16."""
    glu, sh, t, D, K = b.switch_mlp, b.shared_expert, x.dtype, x.shape[-1], b.top_k
    N, E = glu.gate_proj.weight.shape[1], b.gate.weight.shape[0]
    base = [("T", t), ("D", D), ("N", N), ("K", K), ("E", E)]
    logits, hs, sg = FIRST(inputs=[x, b.gate.weight, *_q(sh.gate_proj), *_q(sh.up_proj), *_q(b.shared_expert_gate)], template=base,
                           grid=(-(-(E // 4 + N + 1) // 2) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(E,), (N,), (1,)], output_dtypes=[mx.float32, t, t])
    inds, w, shared = SECOND(inputs=[logits, hs, *_q(sh.down_proj)], template=base, grid=((D // 4 + 1) * 128, 1, 1), threadgroup=(128, 1, 1),
                             output_shapes=[(K,), (K,), (D,)], output_dtypes=[mx.uint32, mx.float32, t])
    h = o.EXPERTS(inputs=[x, inds, *_q(glu.gate_proj), *_q(glu.up_proj)], template=base, grid=(K * N * 32, 1, 1), threadgroup=(64, 1, 1),
                  output_shapes=[(K * N,)], output_dtypes=[t])[0]
    return LAST(inputs=[h, inds, w, shared, sg, *_q(glu.down_proj)], template=base, grid=(D * 32, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[x.shape], output_dtypes=[t])[0]


def main():
    import statistics
    import sys
    import time

    from r26_full_check import stand_in

    m, t = stand_in(sys.argv[3]), mx.bfloat16
    unit = [l.mlp for l in {id(l): l for l in m.layers}.values()]
    thin = [b.gate.weight for b in unit]
    wide = [w.astype(mx.float32) for w in thin]
    mx.eval(thin, wide)
    arms = {"stock": (lambda b, x: b(x), thin), "r26": (r26_moe.block, thin), "r26, cast once": (r26_moe.block, wide), "overlap, bf16 router": (block, thin)}

    def call(a, i, x):
        f, g = arms[a]
        unit[i].gate.weight = g[i]
        return f(unit[i], x)

    bad = {a: 0 for a in arms}
    for s in range(80):
        x = (mx.random.normal((1, 1, 2048), key=mx.random.key(s)) * (0.05, 0.3, 1.0, 5.0)[s % 4]).astype(t)
        want = call("stock", s % len(unit), x).view(mx.uint16)
        for a in arms:
            bad[a] += (call(a, s % len(unit), x).view(mx.uint16) != want).sum().item()
    x = mx.random.normal((1, 1, 2048), key=mx.random.key(0)).astype(t)

    def chain(a, r=48):
        z = x
        for i in range(r):
            z = x + call(a, i % len(unit), z).reshape(-1)[:1] * 0
        s = time.perf_counter()
        mx.eval(z)
        return (time.perf_counter() - s) / r * 1e6

    ms = {a: [] for a in arms}
    for i in range(13):
        for a in list(arms)[:: 1 if i % 2 else -1]:
            ms[a].append(chain(a))
    print(f"{len(unit)} layers in turn")
    for a, v in ms.items():
        print(f"{a:24s}{statistics.median(v[1:]):7.1f} us, {bad[a]} of {80 * 2048} values differ")


if __name__ == "__main__":
    main()
