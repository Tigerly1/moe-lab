"""Round 31: raw bits of every Qwen3.6 kernel against mlx-lm, and proof that the test sees errors: broken copies of the
kernels (mutants) must fail. Real weights of layers 0 to 7. Arguments of r31_time.py."""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r26_delta as gd
import r31_qwen36 as k
from r31_time import load

m, _ = load(Path(sys.argv[1]))
unit, t = m.layers[:8], mx.bfloat16
rnd = lambda s, seed, a=1.0, d=t: (mx.random.normal(s, key=mx.random.key(seed)) * a).astype(d)


def differ(a, b):
    assert a.dtype == b.dtype and a.size == b.size, (a.dtype, b.dtype, a.shape, b.shape)
    v = {2: mx.uint16, 4: mx.uint32}[a.itemsize]
    return (a.reshape(-1).view(v) != b.reshape(-1).view(v)).sum().item()


def stock_route(l):
    g = mx.softmax(l, axis=-1, precise=True)
    i = mx.argpartition(g, kth=-8, axis=-1)[..., -8:]
    w = mx.take_along_axis(g, i, axis=-1)
    return i.astype(mx.uint32), w / w.sum(axis=-1, keepdims=True)


logits = []
for s in range(100):
    logits += [unit[s % 8].mlp.gate(rnd((1, 1, 2048), s, (0.3, 1.0, 3.0)[s % 3])), rnd((1, 1, 256), s, 3), mx.random.randint(0, 3, (1, 1, 256), key=mx.random.key(s)).astype(t)]
logits.append(mx.zeros((1, 1, 256), t))
want_route = [stock_route(l) for l in logits]
xs = [(unit[s % 8].mlp, rnd((1, 1, 2048), 1000 + s, (0.1, 1.0, 5.0)[s % 3])) for s in range(48)]
want_moe = [b(x) for b, x in xs]
inds = mx.arange(8, dtype=mx.uint32)
gates = [(unit[s % 8].mlp, rnd((1, 1, 2048), 7000 + s, (0.3, 1.0, 3.0)[s % 3])) for s in range(3000)]  # one value each
want_gate = mx.concatenate([mx.sigmoid(b.shared_expert_gate(x)).reshape(1) for b, x in gates])
norms = [(l, rnd((1, 1, 2048), 2000 + s, 10.0 ** (s % 6 - 4)), rnd((1, 1, 2048), 3000 + s, 10.0 ** (s % 5 - 4))) for s in range(6) for l in unit]
want_norm = [(h + x, l.input_layernorm(h + x)) for l, h, x in norms]


class Cache(list):
    lengths = None

    def advance(self, n):
        pass


lin = [(l.linear_attn, rnd((1, 1, 2048), 4000 + s, (0.3, 1.0, 4.0)[s % 3]), rnd((1, 3, 8192), 5000 + s), rnd((1, 32, 128, 128), 6000 + s, 0.1, mx.float32)) for s in range(5) for l in unit if l.is_linear]
want_lin = []
for n, x, c, st in lin:
    cache = Cache([c, st])
    want_lin.append((n(x, None, cache), cache[0], cache[1]))
mx.eval(want_gate, want_route, want_moe, want_norm, want_lin)


def test():
    r = [k.route(l, 8) for l in logits]
    a = sum(differ(p, q) for x, y in zip(r, want_route) for p, q in zip(x, y))
    b = sum(differ(k.moe(l, x), y) for (l, x), y in zip(xs, want_moe))
    c = sum(differ(p, q) for (l, h, x), y in zip(norms, want_norm) for p, q in zip(k.add_norm(h, x, l.input_layernorm), y))
    d = sum(differ(p, q) for (n, x, cv, st), y in zip(lin, want_lin) for p, q in zip(k.delta(n, x, cv, st), y))
    e = differ(mx.concatenate([k.gate_up(l, x, inds)[1] for l, x in gates]), want_gate)
    return {"router": a, "experts": b, "shared gate": e, "add_norm": c, "linear attention": d}


print(f"values that differ from mlx-lm: {test()}   ({len(logits)} routings, {len(xs)} expert blocks, {len(gates)} shared gates, {len(norms)} norms, {len(lin)} linear attentions)", flush=True)
assert not any(test().values())
MUTANTS = [
    ("ROUTE", "ties take the smaller index first", ("g[i] >= best", "g[i] > best")),
    ("ROUTE", "weights summed from the largest down", ("for (int k = 0; k < K; k++) sum = s[k] + sum;", "for (int k = K - 1; k >= 0; k--) sum = s[k] + sum;")),
    ("ROUTE", "times 1 / sum instead of a division", ("s[lane] / sum", "s[lane] * (T(1) / sum)")),
    ("GATE_UP", "shared gate: sigmoid of an unrounded sum", ("sg[0] = sigm(static_cast<T>(acc));", "sg[0] = static_cast<T>(sigm(acc));")),
    ("GATE_UP", "gate * sigmoid not rounded", ("T a = g * sigm(g);", ""), ("= a * u;", "= static_cast<T>(float(g) * float(sigm(g)) * float(u));")),
    ("DOWN", "sum of the experts in float32", ("T total = 0;", "float total = 0;"), ("y[row] = total;", "y[row] = static_cast<T>(total);")),
    ("DOWN", "product not rounded", ("T p = v * (shared ? sg[0] : w[slot]);", "float p = float(v) * float(shared ? sg[0] : w[slot]);"), ("total = total + p;", "total = static_cast<T>(float(total) + p);")),
    ("ADD_NORM", "the sum h + x not rounded for the norm", ("v[i] = n;", "v[i] = float(h[i0 + i]) + float(x[i0 + i]);")),
    ("ADD_NORM", "no eps", ("acc / uint(D) + eps", "acc / uint(D)")),
    ("STEP", "sigmoid instead of silu", ("float gate = zf * gdn_sigmoid<float>(zf);", "float gate = gdn_sigmoid<float>(zf);")),
    ("STEP", "norm not rounded before the gate", ("T n = norm_w[i] * static_cast<T>(static_cast<float>(yt[i]) * yr);", "float n = norm_w[i] * (static_cast<float>(yt[i]) * yr);")),
]
names = {"ROUTE": (["logits"], ["inds", "w"]), "ADD_NORM": (["h", "x", "w", "eps"], ["h2", "normed"]), "DOWN": (["h", "inds", "w", "sg", "dw", "ds", "db", "hdw", "hds", "hdb"], ["y"]),
         "GATE_UP": (["x", "inds", "gw", "gs", "gb", "uw", "us", "ub", "hgw", "hgs", "hgb", "huw", "hus", "hub", "kw", "ks", "kb"], ["h", "sg"]),
         "STEP": (["p", "state_in", "A_log", "dt_bias", "norm_w", "eps_qk", "eps_y", "inv_q", "inv_k"], ["y", "state_out"])}
missed = 0
for i, (kern, what, *changes) in enumerate(MUTANTS):
    src, good = getattr(k, kern + "_SRC"), getattr(k, kern)
    for old, new in changes:
        assert src.count(old) == 1, (kern, what, src.count(old))
        src = src.replace(old, new)
    setattr(k, kern, k._kernel(f"r31_mutant_{i}", *names[kern], src, gd._HEADER if kern == "STEP" else k.HEADER))
    bad = sum(test().values())
    setattr(k, kern, good)
    missed += bad == 0
    print(f"broken: {kern:9s}{what:40s}{bad:8d} values differ{'' if bad else '   NOT CAUGHT'}", flush=True)
print(f"mutants not caught: {missed} of {len(MUTANTS)}")
