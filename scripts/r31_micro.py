"""Round 31: microseconds of each step of a Qwen3.6 layer, alone, in a chain of 60. Real weights of layers 0 and 3.
Arguments of r31_time.py; the second one is not used."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r26_delta as gd
import r31_qwen36 as k
from r31_time import load

m, _ = load(Path(sys.argv[1]))
a, f, t = m.layers[0], m.layers[3], mx.bfloat16
x = mx.random.normal((1, 1, 2048), key=mx.random.key(0)).astype(t)
n, mlp = a.linear_attn, a.mlp
conv, state = mx.zeros((1, 3, 8192), t), mx.zeros((1, 32, 128, 128))
inds, w = k.route(mlp.gate(x), 8)
y4 = mx.random.normal((1, 1, 4096), key=mx.random.key(1)).astype(t)
g = mlp.gate(x)
mx.eval(x, conv, state, inds, w, y4, g)
bytes_of = lambda *l: sum(p.nbytes for q in l for p in (q.weight, q.scales, q.biases))
glu, sh = mlp.switch_mlp, mlp.shared_expert
ex = bytes_of(glu.gate_proj, glu.up_proj, glu.down_proj) / 32 + bytes_of(sh.gate_proj, sh.up_proj, sh.down_proj)
steps = {
    "add_norm": (lambda z: k.add_norm(x, x + z, a.input_layernorm)[1], 0),
    "delta (in, step, out_proj)": (lambda z: k.delta(n, x + z, conv, state)[0], bytes_of(n.in_proj_qkv, n.in_proj_z, n.in_proj_a, n.in_proj_b, n.out_proj) + 2 * state.nbytes),
    "out_proj": (lambda z: n.out_proj(y4 + z), bytes_of(n.out_proj)),
    "router matmul": (lambda z: mlp.gate(x + z), bytes_of(mlp.gate)),
    "route": (lambda z: k.route(g + z, 8)[1], 0),
    "moe (all four)": (lambda z: k.moe(mlp, x + z), ex + bytes_of(mlp.gate)),
    "stock moe": (lambda z: mlp(x + z), ex + bytes_of(mlp.gate)),
    "stock delta": (lambda z: n(x + z, None, S()), 0),
    "lm_head": (lambda z: m.lm_head(x + z), bytes_of(m.lm_head)),
}


class S(list):
    lengths = None

    def __init__(self):
        super().__init__([conv, state])

    def advance(self, n):
        pass


def chain(fn, reps):
    z = mx.zeros((1, 1, 1), t)
    for _ in range(reps):
        z = fn(z).reshape(-1)[:1].reshape(1, 1, 1) * 0
    s = time.perf_counter()
    mx.eval(z)
    return (time.perf_counter() - s) / reps * 1e6


for name, (fn, size) in steps.items():
    r = 60 if name != "lm_head" else 20
    base = statistics.median(chain(lambda z: x + z, r) for _ in range(7))
    v = statistics.median(chain(fn, r) for _ in range(7))
    print(f"{name:28s}{v - base:7.1f} us   reading its bytes at 228 GB/s: {size / 228e3:6.1f} us")
