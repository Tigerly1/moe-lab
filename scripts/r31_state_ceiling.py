"""Round 31: what does writing the state of the linear attention cost? The step kernel with and without the write, and
with one more replayed rank-one update per element (the price of a write that is put off). Arguments of r31_time.py."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r26_delta as gd
import r31_qwen36 as k
from mlx_lm.kernels.common import scalar
from r31_time import load

m, _ = load(Path(sys.argv[1]))
nets = [l.linear_attn for l in m.layers[:8] if l.is_linear]
t, inv = mx.bfloat16, 128**-0.5
store = "        state_out[so + i] = state[i];\n"
loop = "    for (int i = 0; i < 32; i++) {\n        state[i] = state_in[so + i];\n    }\n"
assert k.STEP_SRC.count(store) == 1 and k.STEP_SRC.count(loop) == 1
no_write = k.STEP_SRC.replace(store, "")
# J older updates: state = state * g_j + k_j[e] * delta_j[row], as the step kernel does it
replay = no_write.replace(loop, loop + """
    for (int j = 0; j < J; j++) {
        float dj = old_d[(j * HV + hv) * 128 + dv];
        float gj = old_g[j * HV + hv];
        for (int i = 0; i < 32; i++) {
            state[i] = state[i] * gj;
            state[i] = state[i] + static_cast<float>(old_k[(j * HK + hk) * 128 + lr * 32 + i]) * dj;
        }
    }
""")
names = ["p", "state_in", "A_log", "dt_bias", "norm_w", "eps_qk", "eps_y", "inv_q", "inv_k"]
quiet = k._kernel("r31_step_quiet", names, ["y"], no_write, gd._HEADER)
later = k._kernel("r31_step_later", names + ["old_k", "old_d", "old_g"], ["y"], replay, gd._HEADER)
p = mx.random.normal((1, 2 * 2048 + 2 * 4096 + 64), key=mx.random.key(0)).astype(t).reshape(-1)
states = [mx.random.normal((1, 32, 128, 128), key=mx.random.key(i)) * 0.1 for i in range(12)]  # more than the cache holds
old = [mx.zeros((8, 16, 128), t), mx.zeros((8, 32, 128)), mx.ones((8, 32))]
mx.eval(p, states, old)


def call(kern, z, i, J=None):
    n = nets[i % len(nets)]
    extra = [] if J is None else old
    return kern(inputs=[p + z, states[i % 12], n.A_log, n.dt_bias, n.norm.weight, scalar(1e-6 * inv**2), scalar(n.norm.eps), scalar(inv**2, t), scalar(inv, t), *extra],
                template=[("T", t), ("HK", 16), ("HV", 32)] + ([] if J is None else [("J", J)]), grid=(512, 32, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, 1, 4096)] + ([(1, 32, 128, 128)] if kern is k.STEP else []), output_dtypes=[t] + ([mx.float32] if kern is k.STEP else []))


def chain(f, r=60):
    z, keep = mx.zeros((1,), t), []
    for i in range(r):
        o = f(z, i)
        z = o[0].reshape(-1)[:1] * 0
        keep += o[1:]
    s = time.perf_counter()
    mx.eval(z, keep)
    return (time.perf_counter() - s) / r * 1e6


arms = {"read and write (now)": lambda z, i: call(k.STEP, z, i), "read only": lambda z, i: call(quiet, z, i)} | {
    f"read, replay {J}": (lambda z, i, J=J: call(later, z, i, J)) for J in (1, 3, 7)}
arms["chain alone"] = lambda z, i: [p + z]
ms = {a: [] for a in arms}
for r in range(9):
    for a in list(arms)[:: 1 if r % 2 else -1]:
        ms[a].append(chain(arms[a]))
for a, v in ms.items():
    print(f"{a:22s}{statistics.median(v[1:]) - statistics.median(ms['chain alone'][1:]):7.1f} us")
