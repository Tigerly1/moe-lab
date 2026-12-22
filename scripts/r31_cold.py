"""Round 31: the arms of r31_addressing.py on weights that are not in a cache. There one matrix is read again and again;
here each step takes the matrix (or the experts) of the next layer, 8 layers in turn, as in the model.
Arguments of r31_time.py."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r31_qwen36 as k
from r31_addressing import CODED, GATE_UP_MOVE, MOVED, codes, moe_with
from r31_scale_code import PLAIN, qmv
from r31_time import load

m, _ = load(Path(sys.argv[1]))
unit = m.layers[:8]
lin = [l.linear_attn for l in unit if l.is_linear]


def compare(name, arms, size, n, r=48):
    x = mx.random.normal((1, 1, size), key=mx.random.key(0)).astype(mx.bfloat16)

    def chain(f):
        z = x
        for i in range(r):
            z = x + f(z, i % n).reshape(-1)[:1] * 0
        s = time.perf_counter()
        mx.eval(z)
        return (time.perf_counter() - s) / r * 1e6

    ms = {a: [] for a in arms}
    for i in range(13):
        for a in list(arms)[:: 1 if i % 2 else -1]:
            ms[a].append(chain(arms[a]))
    print(f"{name:12s}" + "  ".join(f"{a} {statistics.median(v[1:]):.1f}" for a, v in ms.items()), flush=True)


for name, ls in (("in_proj_qkv", [n.in_proj_qkv for n in lin]), ("out_proj", [n.out_proj for n in lin])):
    cs = [codes(l) for l in ls]
    mx.eval(cs)
    compare(name, {"MLX": lambda z, i: ls[i](z), "index": lambda z, i: qmv(PLAIN, ls[i], z), "moving pointer": lambda z, i: qmv(MOVED, ls[i], z),
                   "coded, table": lambda z, i: qmv(CODED, ls[i], z, cs[i])}, ls[0].scales.shape[1] * 64, len(ls))
compare("experts", {"stock": lambda z, i: unit[i].mlp(z)} | {f"{n} {s}": (lambda z, i, f=moe_with(g, s): f(unit[i].mlp, z)) for n, g in (("index", k.GATE_UP), ("moving", GATE_UP_MOVE)) for s in ((2, 4), (4, 4))}, 2048, 8)
