"""Round 33: raw bits of the Qwen4 overlap kernels (router logits in float32, shared gate, block) and broken copies that
must fail. Arguments of r25_qwen4.py."""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r33_qwen4 as o
from r26_full_check import stand_in

m, t, q = stand_in(sys.argv[3]), mx.bfloat16, o._q
unit = [l.mlp for l in {id(l): l for l in m.layers}.values()]
xs = [(unit[s % len(unit)], (mx.random.normal((1, 1, 2048), key=mx.random.key(s)) * (0.05, 0.3, 1.0, 5.0)[s % 4]).astype(t)) for s in range(1000)]
logits = [b.gate(x.astype(mx.float32)) for b, x in xs]
gates = mx.concatenate([mx.sigmoid(b.shared_expert_gate(x)).reshape(1) for b, x in xs])
blocks = [b(x) for b, x in xs[:60]]
pick = lambda l: mx.argpartition(-l, 7, axis=-1)[..., :8]
hidden = mx.zeros((512,), t)
weights = [mx.softmax(mx.take_along_axis(l, pick(l), axis=-1), axis=-1) for l in logits]
mx.eval(logits, gates, blocks, weights)


def differ(a, b):
    assert a.dtype == b.dtype and a.size == b.size
    v = {2: mx.uint16, 4: mx.uint32}[a.itemsize]
    return (a.reshape(-1).view(v) != b.reshape(-1).view(v)).sum().item()


def test():
    f = []
    for b, x in xs:
        s = b.shared_expert
        f.append(o.FIRST(inputs=[x, b.gate.weight, *q(s.gate_proj), *q(s.up_proj), *q(b.shared_expert_gate)], template=[("T", t), ("D", 2048), ("N", 512), ("K", 8), ("E", 256)],
                         grid=(289 * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(256,), (512,), (1,)], output_dtypes=[mx.float32, t, t]))
    w = [o.SECOND(inputs=[l, hidden, *q(b.shared_expert.down_proj)], template=[("T", t), ("D", 2048), ("N", 512), ("K", 8), ("E", 256)], grid=(513 * 128, 1, 1),
                  threadgroup=(128, 1, 1), output_shapes=[(8,), (8,), (2048,)], output_dtypes=[mx.uint32, mx.float32, t])[1] for (b, _), l in zip(xs, logits)]
    return {"weights": sum(differ(a, b) for a, b in zip(w, weights)), "router": sum(differ(r[0], l) for r, l in zip(f, logits)), "shared gate": differ(mx.concatenate([r[2] for r in f]), gates),
            "block": sum(differ(o.block(b, x), y) for (b, x), y in zip(xs, blocks))}


r = test()
print("values that differ:", r, flush=True)
assert not any(r.values())
IO = {"FIRST": (["x", "rw", "gw", "gs", "gb", "uw", "us", "ub", "kw", "ks", "kb"], ["logits", "h", "sg"]), "SECOND": (["logits", "h", "dw", "ds", "db"], ["inds", "weights", "shared"]),
      "LAST": (["h", "inds", "weights", "shared", "sg", "dw", "ds", "db"], ["y"])}
missed, mutants = 0, [
    ("FIRST", "router: values of a lane added backwards", "for (int i = 0; i < 4; i++) res[j] +=", "for (int i = 3; i >= 0; i--) res[j] +="),
    ("FIRST", "router: product rounded to bf16", "res[j] += float(rw[(id * 4 + j) * D + k + i]) * v[i];", "res[j] += float(T(rw[(id * 4 + j) * D + k + i] * T(v[i])));"),
    ("FIRST", "shared gate: sigmoid of an unrounded sum", "sigm(static_cast<T>(acc))", "static_cast<T>(sigm(acc))"),
    ("SECOND", "softmax weights: precise exp", "metal::fast::exp(top[k] - top[0])", "metal::precise::exp(top[k] - top[0])"),
    ("LAST", "experts summed in bf16", "float total = 0;", "T total = 0;"),
    ("LAST", "expert output not rounded", "p[slot] = static_cast<T>(simd_sum(acc));", "p[slot] = simd_sum(acc);")]
for i, (name, what, old, new) in enumerate(mutants):
    src, good = getattr(o, name + "_SRC"), getattr(o, name)
    assert src.count(old) == 1, (what, src.count(old))
    src = src.replace(old, new)
    if what == "experts summed in bf16":
        src = src.replace("total = total + q;", "total = static_cast<T>(total + q);")
    setattr(o, name, o._kernel(f"r33_q4_mutant_{i}", *IO[name], src))
    r = test()
    setattr(o, name, good)
    missed += not any(r.values())
    print(f"broken: {name:8s}{what:44s}{ {a: b for a, b in r.items() if b} or 'NOT CAUGHT'}", flush=True)
print(f"not caught: {missed} of {len(mutants)}")
