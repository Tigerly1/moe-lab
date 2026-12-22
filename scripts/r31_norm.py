"""Round 31: h + x and its RMS norm with fewer threads and no threadgroup barriers, same bits? Microseconds of each."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
from r31_qwen36 import ADD_NORM, _kernel

# One simdgroup walks through the 16 partial sums that MLX makes in 16 simdgroups.
ONE = _kernel("r31_add_norm_one", ["h", "x", "w", "eps"], ["h2", "normed"], """
    uint lane = thread_index_in_simdgroup;
    constexpr int G = D / 128;
    float v[G][4], a[G];
    for (int s = 0; s < G; s++) {
        float acc = 0;
        for (int i = 0; i < 4; i++) {
            int o = s * 128 + lane * 4 + i;
            T n = h[o] + x[o];
            h2[o] = n;
            v[s][i] = n;
            acc += v[s][i] * v[s][i];
        }
        a[s] = simd_sum(acc);
    }
    float inv = metal::precise::rsqrt(simd_sum(lane < uint(G) ? a[lane] : 0.0f) / uint(D) + eps);
    for (int s = 0; s < G; s++) {
        for (int i = 0; i < 4; i++) {
            int o = s * 128 + lane * 4 + i;
            normed[o] = static_cast<T>(v[s][i] * inv) * w[o];
        }
    }
""")
D, t = 2048, mx.bfloat16
w = mx.random.uniform(0.2, 2, (D,), key=mx.random.key(5)).astype(t)


def run(k, h, x, threads):
    return k(inputs=[h, x, w, 1e-6], template=[("T", t), ("D", D)], grid=(threads, 1, 1), threadgroup=(threads, 1, 1), output_shapes=[(1, 1, D)] * 2, output_dtypes=[t, t])


bad = [0, 0]
for s in range(300):
    a, b = mx.random.split(mx.random.key(s))
    h, x = (mx.random.normal((1, 1, D), key=a) * 10 ** (s % 5 - 2)).astype(t), (mx.random.normal((1, 1, D), key=b) * 10 ** (s % 3 - 1)).astype(t)
    n = h + x
    ref = mx.fast.rms_norm(n, w, 1e-6)
    for i, (k, c) in enumerate(((ADD_NORM, 512), (ONE, 32))):
        o = run(k, h, x, c)
        bad[i] += ((o[0].view(mx.uint16) != n.view(mx.uint16)).sum() + (o[1].view(mx.uint16) != ref.view(mx.uint16)).sum()).item()
print(f"300 cases x 4096 values against MLX, values that differ: 512 threads {bad[0]}, 32 threads {bad[1]}")

h = mx.random.normal((1, 1, D), key=mx.random.key(0)).astype(t)
mx.eval(h, w)


def chain(f, r=100):
    z = h
    for _ in range(r):
        z = f(z)
    s = time.perf_counter()
    mx.eval(z)
    return (time.perf_counter() - s) / r * 1e6


for name, f in {"MLX: add, rms_norm": lambda z: mx.fast.rms_norm(h + z, w, 1e-6), "512 threads": lambda z: run(ADD_NORM, h, z, 512)[1], "32 threads": lambda z: run(ONE, h, z, 32)[1]}.items():
    print(f"{name:22s}{statistics.median(chain(f) for _ in range(9)):6.2f} us")
