"""Round 33: the shared expert works while the router works. Qwen3.6 expert block for one token, same bits.

r31 runs the shared expert beside the 8 experts, in the two launches that already keep the memory busy. It does not
need the router, though, and the two router launches read almost nothing. Here:
  FIRST   256 router rows; gate and up rows of the shared expert; its own gate
  SECOND  softmax and top 8 (one threadgroup); down rows of the shared expert
  EXPERTS gate and up rows of the 8 experts
  LAST    down rows of the 8 experts, weighted sum, plus the shared expert
Nothing in the arithmetic changes, only which launch does it.
"""

from functools import partial

import mlx.core as mx
import r31_qwen36 as k

BITS8 = """
template <typename T>
inline float row8(const device uint8_t* w, const device T* s, const device T* b, const device T* x, int D, uint lane) {
    float acc = 0;
    for (int k = lane * 8; k < D; k += 256) {
        float sum = 0, a = 0;
        for (int i = 0; i < 8; i++) sum += x[k + i];
        for (int i = 0; i < 8; i++) a += float(x[k + i]) * w[k + i];
        acc += s[k / 64] * a + sum * b[k / 64];
    }
    return simd_sum(acc);
}
"""
ROWS4 = """
    float xs[16], ga = 0, ua = 0;
    for (int k = lane * 16; k < D; k += 512) {
        float sum = load4<16>(x + k, xs);
        int g = k / 64;
        ga += dot4<16>((const device uint16_t*)gw + r * (D / 4) + k / 4, xs, gs[r * (D / 64) + g], gb[r * (D / 64) + g], sum);
        ua += dot4<16>((const device uint16_t*)uw + r * (D / 4) + k / 4, xs, us[r * (D / 64) + g], ub[r * (D / 64) + g], sum);
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lane == 0) {
        T g = static_cast<T>(ga), u = static_cast<T>(ua);
        T a = g * sigm(g);
        h[id] = a * u;
    }
"""
FIRST_SRC = """
    uint lane = thread_index_in_simdgroup;
    int id = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    if (id < E / RPS) {
        for (int i = 0; i < RPS; i++) {
            int row = id * RPS + i;
            float v = row8((const device uint8_t*)rw + row * D, rs + row * (D / 64), rb + row * (D / 64), x, D, lane);
            if (lane == 0) logits[row] = static_cast<T>(v);
        }
        return;
    }
    id -= E / RPS;
    if (id > N) return;
    if (id == N) {
        float v = row8((const device uint8_t*)kw, ks, kb, x, D, lane);
        if (lane == 0) sg[0] = sigm(static_cast<T>(v));
        return;
    }
    size_t r = id;
""" + ROWS4
SECOND_SRC = """
    if (threadgroup_position_in_grid.x > 0) {
        uint lane = thread_index_in_simdgroup;
        int row = (threadgroup_position_in_grid.x - 1) * 4 + simdgroup_index_in_threadgroup;
        float xs[16], acc = 0;
        for (int k = lane * 16; k < N; k += 512) {
            float sum = load4<16>(h + k, xs);
            acc += dot4<16>((const device uint16_t*)dw + row * (N / 4) + k / 4, xs, ds[row * (N / 64) + k / 64], db[row * (N / 64) + k / 64], sum);
        }
        acc = simd_sum(acc);
        if (lane == 0) shared[row] = static_cast<T>(acc);
        return;
    }
    if (simdgroup_index_in_threadgroup > 0) return;
""" + k.ROUTE_SRC
EXPERTS_SRC = """
    uint lane = thread_index_in_simdgroup;
    int id = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    size_t r = size_t(inds[id / N]) * N + id % N;
""" + ROWS4
LAST_SRC = """
    uint lane = thread_index_in_simdgroup;
    int row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    float xs[16];
    T total = 0;
    for (int slot = 0; slot < K; slot++) {
        size_t r = size_t(inds[slot]) * D + row;
        float acc = 0;
        for (int k = lane * 16; k < N; k += 512) {
            float sum = load4<16>(h + slot * N + k, xs);
            acc += dot4<16>((const device uint16_t*)dw + r * (N / 4) + k / 4, xs, ds[r * (N / 64) + k / 64], db[r * (N / 64) + k / 64], sum);
        }
        T v = static_cast<T>(simd_sum(acc));
        T p = v * w[slot];
        total = total + p;
    }
    if (lane == 0) {
        T p = shared[row] * sg[0];
        y[row] = total + p;
    }
"""
FIRST = k._kernel("r33_first", ["x", "rw", "rs", "rb", "gw", "gs", "gb", "uw", "us", "ub", "kw", "ks", "kb"], ["logits", "h", "sg"], FIRST_SRC, k.HEADER + BITS8)
SECOND = k._kernel("r33_second", ["logits", "h", "dw", "ds", "db"], ["inds", "w", "shared"], SECOND_SRC)
EXPERTS = k._kernel("r33_experts", ["x", "inds", "gw", "gs", "gb", "uw", "us", "ub"], ["h"], EXPERTS_SRC)
LAST = k._kernel("r33_last", ["h", "inds", "w", "shared", "sg", "dw", "ds", "db"], ["y"], LAST_SRC)
_q = lambda l: [l.weight, l.scales, l.biases]


def moe(b, x, rps=1):
    glu, sh, t, D, K, E = b.switch_mlp, b.shared_expert, x.dtype, x.shape[-1], b.top_k, b.num_experts
    N = glu.gate_proj.weight.shape[1]
    base = [("T", t), ("D", D), ("N", N), ("K", K), ("E", E)]
    logits, hs, sg = FIRST(inputs=[x, *_q(b.gate), *_q(sh.gate_proj), *_q(sh.up_proj), *_q(b.shared_expert_gate)], template=base + [("RPS", rps)],
                           grid=(-(-(E // rps + N + 1) // 2) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(E,), (N,), (1,)], output_dtypes=[t] * 3)
    inds, w, shared = SECOND(inputs=[logits, hs, *_q(sh.down_proj)], template=base, grid=((D // 4 + 1) * 128, 1, 1), threadgroup=(128, 1, 1),
                             output_shapes=[(K,), (K,), (D,)], output_dtypes=[mx.uint32, t, t])
    h = EXPERTS(inputs=[x, inds, *_q(glu.gate_proj), *_q(glu.up_proj)], template=base, grid=(K * N * 32, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(K * N,)], output_dtypes=[t])[0]
    return LAST(inputs=[h, inds, w, shared, sg, *_q(glu.down_proj)], template=base, grid=(D * 32, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[x.shape], output_dtypes=[t])[0]


class Step(k.Step):
    parts = (partial(k._linear, moe=moe), k._pre, partial(k._post, moe=moe))


def main():
    import statistics
    import sys
    import time
    from pathlib import Path

    from r31_time import load

    m, _ = load(Path(sys.argv[1]))
    unit, t = m.layers[:8], mx.bfloat16
    arms = {"stock": lambda b, x: b(x), "r31": k.moe} | {f"overlap, {r} router rows": (lambda b, x, r=r: moe(b, x, r)) for r in (1, 2, 4)}
    bad = {a: 0 for a in arms}
    for s in range(48):
        x = (mx.random.normal((1, 1, 2048), key=mx.random.key(s)) * (0.1, 1.0, 5.0)[s % 3]).astype(t)
        want = unit[s % 8].mlp(x).view(mx.uint16)
        for a, f in arms.items():
            bad[a] += (f(unit[s % 8].mlp, x).view(mx.uint16) != want).sum().item()
    x = mx.random.normal((1, 1, 2048), key=mx.random.key(0)).astype(t)

    def chain(f, r=48):
        z = x
        for i in range(r):  # a new layer each time: weights that are not in a cache
            z = x + f(unit[i % 8].mlp, z).reshape(-1)[:1] * 0
        s = time.perf_counter()
        mx.eval(z)
        return (time.perf_counter() - s) / r * 1e6

    ms = {a: [] for a in arms}
    for i in range(13):
        for a in list(arms)[:: 1 if i % 2 else -1]:
            ms[a].append(chain(arms[a]))
    for a, v in ms.items():
        print(f"{a:26s}{statistics.median(v[1:]):7.1f} us, {bad[a]} of 98304 values differ")


if __name__ == "__main__":
    main()
