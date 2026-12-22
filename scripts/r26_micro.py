"""Round 26: microseconds of each fused kernel of Qwen4 in a dependent chain, and the best tile shapes.

The time of mx.eval only. An empty chain of links is subtracted. Differences below the middle half mean nothing.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model part>
"""

import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen4_exp import layers

sys.path.insert(0, str(Path(__file__).parent))
import r26_hyper as H
import r26_moe as M

args = NS(num_experts_per_tok=8, hidden_size=2048, num_experts=256, moe_intermediate_size=512, shared_expert_intermediate_size=512,
          hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6)
W = mx.load(sys.argv[1])


def load(m, prefix):
    nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, l: hasattr(l, "to_quantized") and p != "gate")
    m.load_weights([(k[len(prefix) :], v) for k, v in W.items() if k.startswith(prefix)])
    mx.eval(m.parameters())
    return m


ress = [load(layers.GatedResidual(args), f"model.layers.{i}.{p}_hyper_connection.") for i in range(8, 18) for p in ("attn", "mlp")]
moes = [load(layers.SparseMoeBlock(args), f"model.layers.{i}.mlp.") for i in range(8, 18)]
for m in moes:
    m.gate.weight = m.gate.weight.astype(mx.float32)
h0, x0 = mx.random.normal((1, 1, 8192)).astype(mx.bfloat16), mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)
i0, w0 = mx.ones((4,), mx.bfloat16), mx.random.normal((256,)).astype(mx.bfloat16)


def link(x, y):
    """x again, but only after y is ready: a real data dependency."""
    return x + 0 * y.reshape(-1)[:1]


def chain(step, mods, start, n=160):
    x = link(start, mx.zeros((1,), start.dtype))
    for i in range(n):
        x = link(start, step(mods[i % len(mods)], x))
    a = time.perf_counter()
    mx.eval(x)
    return (time.perf_counter() - a) / n * 1e6


tests = {"add_norm": (lambda m, x: H.add_norm(m, x, x0, i0)[1], ress, h0)}
tests |= {"stock hyper-connection": (lambda m, x: m(x)[0], ress, h0),
         "fused hyper-connection": (lambda m, x: H.residual(m, x, x0, i0)[1], ress, h0)}
tests |= {f"down r={r} spt={s}": (lambda m, x, r=r, s=s: H.down(m, x, r, s)[0], ress, h0) for r, s in ((1, 1), (1, 2), (1, 4), (2, 2), (4, 2))}
tests |= {f"up_mix spt={s}": (lambda m, x, s=s: H.up_mix(m, x, h0, s), ress, w0) for s in (1, 2, 4, 8)}
tests |= {"stock MoE block": (lambda m, x: m(x), moes, x0)} | {f"MoE block spt={s}": (lambda m, x, s=s: M.block(m, x, s), moes, x0) for s in ((1, 2), (2, 2), (2, 4), (4, 4), (4, 8))}
tests |= {"router matmul + route": (lambda m, x: M.route(m.gate(x.astype(mx.float32)), 8)[1], moes, x0)}
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else [""]
tests = {k: v for k, v in tests.items() if any(o in k for o in ONLY)}
ROUNDS, us = 25, {k: [] for k in tests}
for r in range(ROUNDS + 1):  # in turns, each right after its own empty chain: the clock of the GPU drifts
    for k, (f, mods, s) in list(tests.items())[:: 1 if r % 2 else -1]:
        d = -chain(lambda m, x: x, mods, s) + chain(f, mods, s)
        if r:
            us[k].append(d)
for k, v in us.items():
    q = statistics.quantiles(v, n=4)
    print(f"{k:28s}{q[1]:7.1f} us  (middle half {q[0]:.1f} to {q[2]:.1f})")
