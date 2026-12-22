"""Round 23: time that the batch kernels of mlx-lm#2044 lose outside the matrix work, for 2 to 8 tokens of one chat.

Same math in every arm (checked against the PR output). One expert layer, random 4-bit weights, T tokens, 8 experts
each, every expert shared by m tokens. us per call including the weighted sum over the experts:
  pr        switch_glu_by_expert as in the PR, then (y * scores).sum(-2) as the models do
  bf16      the down kernel writes bf16; no separate cast
  nocopy    + the gate/up kernel indexes x by token; no copy of x per slot
  noones    + no array of ones as weights
  sum       + the down kernel multiplies by the scores and adds the experts of a token (atomics); no (T, k, D) output

    cd <checkout of mlx-lm#2044> && PYTHONPATH=. python <this file> out.json
"""

import json
import re
import statistics
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.kernels.switch_glu_batch as sb
import numpy as np
from mlx_lm.layers.moe import SwitchGLU

D, E, k, CHAIN = 2048, 96, 8, 24
mk = partial(mx.fast.metal_kernel, header=sb.HEADER)
names = dict(input_names=["h", "dq", "ds", "db", "idx", "wts", "tl"], output_names=["y"])
STORE = re.compile(r"y\[(\w+) \* D \+ ([^\]]+)\] = ([^;]+);")
assert len(STORE.findall(sb.TILE_DOWN)) >= 3, STORE.findall(sb.TILE_DOWN)
DOWN = {
    "bf16": mk(name="r23_down_bf16", source=STORE.sub(r"y[\1 * D + \2] = T(\3);", sb.TILE_DOWN), **names),
    "noones": mk(name="r23_down_noones", source=re.sub(r"wts\[\w+\]", "1.0f", STORE.sub(r"y[\1 * D + \2] = T(\3);", sb.TILE_DOWN)), **{**names, "input_names": [n for n in names["input_names"] if n != "wts"]}),
    "sum": mk(name="r23_down_sum", source=STORE.sub(r"atomic_fetch_add_explicit(&y[(\1 / KT) * D + \2], \3, memory_order_relaxed);", sb.TILE_DOWN), atomic_outputs=True, **names),
}


def forward(kind, x, indices, scores, w9):
    gq, gs, gb, uq, us, ub, dq, ds, db = w9
    T, F, n = x.shape[0], gq.shape[1], indices.size
    nocopy = kind != "bf16"
    idx = indices.reshape(n)
    xs = x if nocopy else mx.broadcast_to(x[:, None], (T, k, D)).reshape(n, D)
    tm = [("T", x.dtype), ("S", gs.dtype), ("D", D), ("F", F), ("GS", 64), ("ACT", 0), ("VT", sb.VT), ("TK", n), ("MT", mx.bfloat16), ("OFF", 128)]
    tl = sb._kernels["map"](inputs=[idx], template=[("VT", sb.VT), ("TK", n)], grid=(n, 1, 1), threadgroup=(min(n, 256), 1, 1), output_shapes=[(n * (sb.VT + 1),)], output_dtypes=[mx.uint32])[0]
    h = sb._kernels["tile_gate_up"](
        inputs=[xs, gq, gs, gb, uq, us, ub, idx, tl], template=tm + [("K", k if nocopy else 1), ("NR", F), ("NK", D), ("SGK", 8), ("NSMALL", 2), ("RS", 1)],
        grid=(32 * F, n, 1), threadgroup=(256, 1, 1), output_shapes=[(n, F)], output_dtypes=[x.dtype],
    )[0]
    lpr = sb._lanes_per_row(F // 32)
    sgk = max(1, lpr // (4 * sb.R_DOWN))
    lpr = max(lpr, 4 * sgk)
    which = "bf16" if kind == "nocopy" else kind
    ins = [h, dq, ds, db, idx] + ([] if which == "noones" else [scores.reshape(n).astype(mx.float32) if which == "sum" else mx.ones((n,), mx.float32)]) + [tl]
    y = DOWN[which](
        inputs=ins, template=tm + [("K", 1), ("KT", k), ("NR", D), ("NK", F), ("SGK", sgk), ("NSMALL", 2), ("RS", 8 // sgk), ("LPR", lpr)],
        grid=(32 * sgk * D // 8, n, 1), threadgroup=(32 * sgk, 1, 1), output_shapes=[(T, D) if which == "sum" else (n, D)],
        output_dtypes=[mx.float32 if which == "sum" else x.dtype], init_value=0 if which == "sum" else None,
    )[0]
    if which == "sum":
        return y.astype(x.dtype)
    return (y.reshape(T, k, D) * scores[..., None]).sum(-2).astype(x.dtype)


def link(x, y):
    """x, but the GPU has to finish y first. mx.depends alone puts no barrier between the kernels of two calls."""
    return x + 0 * y.reshape(-1)[: x.size].reshape(x.shape).astype(x.dtype)


def main():
    mx.set_cache_limit(256 << 20)
    rng, out = np.random.default_rng(0), []
    for shape, F in (("qwen3", 768), ("qwen4", 512)):
        glu = SwitchGLU(D, F, E)
        nn.quantize(glu, group_size=64, bits=4)
        glu.set_dtype(mx.bfloat16)
        glu.eval()
        mx.eval(glu.parameters())
        w9 = [glu[p][n] for p in ("gate_proj", "up_proj", "down_proj") for n in ("weight", "scales", "biases")]
        arms = {"pr": lambda x, i, s: (glu(x[None], i[None])[0] * s[..., None]).sum(-2).astype(x.dtype)}
        arms |= {a: (lambda x, i, s, a=a: forward(a, x, i, s, w9)) for a in ("bf16", "nocopy", "noones", "sum")}
        for T, m in ((2, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4)):
            ids = []
            for _ in range(CHAIN):
                ex = rng.choice(E, T * k // m, replace=False)
                ids.append(mx.array(np.concatenate([np.repeat(ex[g * k : g * k + k][None], m, 0) for g in range(T // m)]).astype(np.uint32)))
            x, s = mx.random.normal((T, D)).astype(mx.bfloat16), mx.softmax(mx.random.normal((T, k)), -1).astype(mx.bfloat16)
            mx.eval(x, s, ids)
            ref = arms["pr"](x, ids[0], s).astype(mx.float32)
            err = {a: (mx.linalg.norm(arms[a](x, ids[0], s).astype(mx.float32) - ref) / mx.linalg.norm(ref)).item() for a in arms}
            assert max(err.values()) < 6e-3, err
            us = {a: [] for a in arms}
            for r in range(8):
                for a in list(arms)[:: 1 if r % 2 else -1]:
                    y = x
                    for i in ids:
                        y = arms[a](link(x, y), i, s)
                    t = time.perf_counter()
                    mx.eval(y)
                    if r:
                        us[a].append((time.perf_counter() - t) / CHAIN * 1e6)
            med = {a: round(statistics.median(v), 1) for a, v in us.items()}
            out.append({"shape": shape, "T": T, "shared_by": m, **med, "gain": round(med["pr"] / min(med.values()), 3), "max_err": max(err.values())})
            print(out[-1])
    json.dump(out, open(sys.argv[1], "w"), indent=1)


main()
