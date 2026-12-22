"""Round 33: raw bits of the overlapped expert block and of its inner results, and broken copies that must fail.
Real weights of layers 0 to 7. Arguments of r31_time.py."""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r31_qwen36 as k
import r33_overlap as o
from r31_time import load

m, _ = load(Path(sys.argv[1]))
unit, t, q = [l.mlp for l in m.layers[:8]], mx.bfloat16, lambda l: [l.weight, l.scales, l.biases]
rnd = lambda s, seed, a=1.0: (mx.random.normal(s, key=mx.random.key(seed)) * a).astype(t)
base = [("T", t), ("D", 2048), ("N", 512), ("K", 8), ("E", 256)]


def differ(a, b):
    assert a.dtype == b.dtype and a.size == b.size
    v = {2: mx.uint16, 4: mx.uint32}[a.itemsize]
    return (a.reshape(-1).view(v) != b.reshape(-1).view(v)).sum().item()


def first(b, x):
    s = b.shared_expert
    return o.FIRST(inputs=[x, *q(b.gate), *q(s.gate_proj), *q(s.up_proj), *q(b.shared_expert_gate)], template=base + [("RPS", 1)], grid=(385 * 64, 1, 1),
                   threadgroup=(64, 1, 1), output_shapes=[(256,), (512,), (1,)], output_dtypes=[t] * 3)


def second(b, l, h):
    return o.SECOND(inputs=[l, h, *q(b.shared_expert.down_proj)], template=base, grid=(513 * 128, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(8,), (8,), (2048,)], output_dtypes=[mx.uint32, t, t])


def pick(l):
    g = mx.softmax(l, axis=-1, precise=True)
    i = mx.argpartition(g, kth=-8, axis=-1)[..., -8:]
    w = mx.take_along_axis(g, i, axis=-1)
    return i.astype(mx.uint32), w / w.sum(axis=-1, keepdims=True)


xs = [(unit[s % 8], rnd((1, 1, 2048), s, (0.3, 1.0, 3.0)[s % 3])) for s in range(2000)]
gates = mx.concatenate([mx.sigmoid(b.shared_expert_gate(x)).reshape(1) for b, x in xs])
logits = [b.gate(x) for b, x in xs[:100]]
hidden = [mx.sigmoid(s.gate_proj(x)) * s.gate_proj(x) * s.up_proj(x) for s, x in ((b.shared_expert, x) for b, x in xs[:100])]
ties = [mx.random.randint(0, 3, (1, 1, 256), key=mx.random.key(s)).astype(t) if s % 2 else logits[s] for s in range(100)]
picks, downs, blocks = [pick(l) for l in ties], [b.shared_expert.down_proj(h) for (b, _), h in zip(xs, hidden)], [b(x) for b, x in xs[:48]]
mx.eval(gates, logits, hidden, picks, downs, blocks)


def test():
    f = [first(b, x) for b, x in xs]
    s = [second(b, l, h) for (b, _), l, h in zip(xs, ties, hidden)]
    return {"shared gate": differ(mx.concatenate([r[2] for r in f]), gates), "router": sum(differ(r[0], l) for r, l in zip(f, logits)),
            "shared hidden": sum(differ(r[1], h) for r, h in zip(f, hidden)), "picks and weights": sum(differ(a, b) for r, p in zip(s, picks) for a, b in zip(r, p)),
            "shared down": sum(differ(r[2], d) for r, d in zip(s, downs)), "block": sum(differ(o.moe(b, x), y) for (b, x), y in zip(xs, blocks))}


r = test()
print("values that differ:", r, flush=True)
assert not any(r.values())
IO = {"FIRST": (["x", "rw", "rs", "rb", "gw", "gs", "gb", "uw", "us", "ub", "kw", "ks", "kb"], ["logits", "h", "sg"], k.HEADER + o.BITS8), "SECOND": (["logits", "h", "dw", "ds", "db"], ["inds", "w", "shared"], k.HEADER),
      "EXPERTS": (["x", "inds", "gw", "gs", "gb", "uw", "us", "ub"], ["h"], k.HEADER), "LAST": (["h", "inds", "w", "shared", "sg", "dw", "ds", "db"], ["y"], k.HEADER)}
MUTANTS = [
    ("FIRST", "shared gate: sigmoid of an unrounded sum", "sg[0] = sigm(static_cast<T>(v));", "sg[0] = static_cast<T>(sigm(v));"),
    ("FIRST", "router row 0 left out", "for (int i = 0; i < RPS; i++) {", "for (int i = id == 0; i < RPS; i++) {"),
    ("SECOND", "ties take the smaller index first", "g[i] >= best", "g[i] > best"),
    ("SECOND", "shared down: bias of the wrong group", "db[row * (N / 64) + k / 64]", "db[row * (N / 64)]"),
    ("EXPERTS", "gate * sigmoid not rounded", "T a = g * sigm(g);\n        h[id] = a * u;", "h[id] = static_cast<T>(float(g) * float(sigm(g)) * float(u));"),
    ("LAST", "shared expert added first", "T total = 0;", "T total = shared[row] * sg[0];"),
    ("LAST", "shared expert not rounded before the sum", "T p = shared[row] * sg[0];\n        y[row] = total + p;", "y[row] = static_cast<T>(float(total) + float(shared[row]) * float(sg[0]));"),
]
missed = 0
for i, (name, what, old, new) in enumerate(MUTANTS):
    src, good = getattr(o, name + "_SRC"), getattr(o, name)
    assert src.count(old) == 1, (what, src.count(old))
    src = src.replace(old, new)
    if what == "shared expert added first":
        src = src.replace("T p = shared[row] * sg[0];\n        y[row] = total + p;", "y[row] = total;")
    setattr(o, name, k._kernel(f"r33_mutant_{i}", IO[name][0], IO[name][1], src, IO[name][2]))
    r = test()
    setattr(o, name, good)
    missed += not any(r.values())
    print(f"broken: {name:8s}{what:44s}{ {a: b for a, b in r.items() if b} or 'NOT CAUGHT'}", flush=True)
print(f"not caught: {missed} of {len(MUTANTS)}")
