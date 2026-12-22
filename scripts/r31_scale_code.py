"""Round 31: 4-bit weights with a 4-bit code instead of the 16-bit scale, same output bits.

mx.quantize stores bias = the edge of a group and scale = bf16(edge / q) with a whole q, mostly -8 to -15. So the scale
says nothing that bias and q do not say. codes() finds q for every group on the GPU, with the same arithmetic as the
kernel; where no q from 1 to 15 gives the exact bits the code is 0 and the kernel reads the stored scale. The rule can
therefore never change a weight. Bytes read per 64 weights: 32 + 2 + 0.5 instead of 32 + 2 + 2, 4.2% less.
Arguments of r31_time.py."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
from r31_qwen36 import _kernel
from r26_hyper import HEADER

DECODE = HEADER + """
template <typename T>
inline T scale_of(T bias, uint q) { return static_cast<T>(float(bias) / -float(q)); }
"""
CODES = _kernel("r31_codes", ["s", "b"], ["c"], """
    uint i = thread_position_in_grid.x;
    uint v = 0;
    for (uint j = 0; j < 8; j++) {
        T sc = s[i * 8 + j], bi = b[i * 8 + j];
        for (uint q = 1; q < 16; q++) {
            if (as_type<ushort>(scale_of<T>(bi, q)) == as_type<ushort>(sc)) { v |= q << (4 * j); break; }
        }
    }
    c[i] = v;
""", DECODE)
SRC = """
    constexpr int NW = K / 4, NG = K / 64;
    int row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    uint lane = thread_index_in_simdgroup;
    float acc[4] = {0};
    float xs[16];
    for (int k = lane * 16; k < K; k += 512) {
        float sum = load4<16>(x + k, xs);
        for (int i = 0; i < 4; i++) {
            size_t g = size_t(row0 + i) * NG + k / 64;
            T bi = b[g];
            SCALE
            acc[i] += dot4<16>((const device uint16_t*)w + size_t(row0 + i) * NW + k / 4, xs, sc, bi, sum);
        }
    }
    for (int i = 0; i < 4; i++) {
        float v = simd_sum(acc[i]);
        if (lane == 0) y[row0 + i] = static_cast<T>(v);
    }
"""
PLAIN = _kernel("r31_qmv", ["x", "w", "s", "b"], ["y"], SRC.replace("SCALE", "T sc = s[g];"), DECODE)
CODED = _kernel("r31_qmv_coded", ["x", "w", "s", "b", "c"], ["y"], SRC.replace("SCALE", """uint q = (c[g / 8] >> (4 * (g % 8))) & 15;
            T sc = q ? scale_of<T>(bi, q) : s[g];"""), DECODE)


def codes(l):
    return CODES(inputs=[l.scales, l.biases], template=[("T", l.scales.dtype)], grid=(l.scales.size // 8, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[(l.scales.size // 8,)], output_dtypes=[mx.uint32])[0]


def qmv(kern, l, x, *extra):
    m, k = l.weight.shape[0], x.shape[-1]
    return kern(inputs=[x, l.weight, l.scales, l.biases, *extra], template=[("T", x.dtype), ("K", k)], grid=(m // 8 * 64, 1, 1),
                threadgroup=(64, 1, 1), output_shapes=[(1, 1, m)], output_dtypes=[x.dtype])[0]


def main():
    from r31_time import load

    m, _ = load(Path(sys.argv[1]))
    n = m.layers[0].linear_attn
    for name, l, r in (("lm_head", m.lm_head, 20), ("in_proj_qkv", n.in_proj_qkv, 80), ("out_proj", n.out_proj, 80)):
        c, k = codes(l), l.scales.shape[1] * 64
        mx.eval(c)
        zero = sum(((c >> (4 * j)) & 15 == 0).sum().item() for j in range(8)) / l.scales.size
        bad = 0
        for s in range(20):
            x = (mx.random.normal((1, 1, k), key=mx.random.key(s)) * 10 ** (s % 5 - 2)).astype(mx.bfloat16)
            bad += (l(x).view(mx.uint16) != qmv(CODED, l, x, c).view(mx.uint16)).sum().item()
        x = mx.random.normal((1, 1, k), key=mx.random.key(0)).astype(mx.bfloat16)

        def chain(f):
            z = x
            for _ in range(r):
                z = x + f(z).reshape(-1)[:1] * 0
            s = time.perf_counter()
            mx.eval(z)
            return (time.perf_counter() - s) / r * 1e6

        arms = {"MLX": l, "copy of it": lambda z: qmv(PLAIN, l, z), "coded scales": lambda z: qmv(CODED, l, z, c)}
        ms = {a: [] for a in arms}
        for i in range(9):
            for a in list(arms)[:: 1 if i % 2 else -1]:
                ms[a].append(chain(arms[a]))
        print(f"{name:12s}{bad} values differ in 20 cases; groups that need the stored scale {zero:.3%};  us: " + "  ".join(f"{a} {statistics.median(v[1:]):.1f}" for a, v in ms.items()), flush=True)


if __name__ == "__main__":
    main()
