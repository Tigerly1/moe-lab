"""Round 30: bits of the R-token kernels against R one-token calls (r26, r29), then microseconds of both. Real weights
of one layer. Arguments of r25_qwen4.py; run in the mlx-lm main checkout."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r26_delta
import r26_hyper
import r26_moe
import r30_rows as rows
from r25_qwen4 import build


def differ(a, b):
    v = {2: mx.uint16, 4: mx.uint32}[a.itemsize]
    assert a.size == b.size and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    return (a.reshape(-1).view(v) != b.reshape(-1).view(v)).sum().item()


def main():
    m = build(sys.argv[3])
    lin = next(l for l in m.layers if l.layer_type == "linear_attention")
    full = next(l for l in m.layers if l.layer_type != "linear_attention")
    net, res, T = lin.linear_attn, lin.mlp_hyper_connection, mx.bfloat16
    rand = lambda s, k, a=1.0, t=T: (mx.random.normal(s, key=mx.random.key(k)) * a).astype(t)

    def delta_one(x, conv, state):
        cache, out = [conv, state], []
        for r in range(x.shape[0]):
            out.append(net.out_proj(r26_delta.gated_delta_token(net, x[r][None, None], cache))[0])
        return mx.concatenate(out), cache[0], cache[1]

    def delta_rows(x, conv, state):
        y, conv, state, _ = rows.delta(net, x, conv, state)
        return y, mx.contiguous(conv[:, -3:]), state

    def res_one(h, x, inj):
        out = [r26_hyper.residual(res, h[r], x[r], inj[r]) for r in range(x.shape[0])]
        return tuple(mx.stack([o[i].reshape(-1) for o in out]) for i in range(3))

    lin_one = lambda l: lambda x: mx.concatenate([l(x[r : r + 1]) for r in range(x.shape[0])])
    tests = {
        "out_proj 4096": (lin_one(net.out_proj), lambda x: rows.qmv(net.out_proj, x), lambda r, s, a: [rand((r, 4096), s, a)]),
        "q_proj 2048": (lin_one(full.self_attn.q_proj), lambda x: rows.qmv(full.self_attn.q_proj, x), lambda r, s, a: [rand((r, 2048), s, a)]),
        "lm_head": (lin_one(m.lm_head), lambda x: rows.qmv(m.lm_head, x), lambda r, s, a: [rand((r, 2048), s, a)]),
        "hyper-connection": (res_one, lambda *a: rows.residual(res, *a), lambda r, s, a: [rand((r, 8192), s, a), rand((r, 2048), s + 1, a), rand((r, 4), s + 2)]),
        "linear attention": (delta_one, delta_rows, lambda r, s, a: [rand((r, 2048), s, a), rand((1, 3, 8192), s + 1, a), rand((1, 32, 128, 128), s + 2, 0.1, mx.float32)]),
        "experts": (lambda x: mx.concatenate([r26_moe.block(lin.mlp, x[r][None, None])[0] for r in range(x.shape[0])]), lambda x: rows.moe(lin.mlp, x), lambda r, s, a: [rand((r, 2048), s, a)]),
    }
    tup = lambda y: y if isinstance(y, tuple) else (y,)
    for name, (one, many, make) in tests.items():
        bad = 0
        for r in (1, 2, 3, 4, 8):
            for i, a in enumerate((0.1, 1.0, 8.0)):
                args = make(r, 100 * r + i, a)
                bad += sum(differ(p, q) for p, q in zip(tup(one(*args)), tup(many(*args))))
        line = f"{name:18s}{bad} values differ;  us:"
        for r in (1, 2, 4, 8):
            args = make(r, 7, 1.0)
            mx.eval(args)

            def chain(f, n=40):
                x, rest = args[0], args[1:]
                for _ in range(n):
                    x = x + tup(f(x, *rest))[0].reshape(-1)[:1].astype(x.dtype) * 0
                t = time.perf_counter()
                mx.eval(x)
                return (time.perf_counter() - t) / n * 1e6

            d = [(chain(one) - chain(lambda x, *a: x), chain(many) - chain(lambda x, *a: x)) for _ in range(6)][1:]
            line += f"  {r}: {statistics.median(p for p, _ in d):.0f} -> {statistics.median(q for _, q in d):.0f}"
        print(line, flush=True)


main()
